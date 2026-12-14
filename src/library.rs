use anyhow::{Context, Result};
use serde::Serialize;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;
use tiny_http::{Header, Method, Response, StatusCode};

use crate::autocrop;
use crate::boundaries;
use crate::bundle::{Bundle, ModelInfo};
use crate::cache::CacheMeta;
use crate::review;
use crate::style;

#[derive(Clone, Debug, Serialize)]
pub struct Entry {
    pub id: usize,
    pub name: String,
    pub rel: String,
    pub video: String,
    pub script: Option<String>,
    pub has_script: bool,
    pub bytes: u64,
    pub modified_unix: u64,
}

pub fn scan(root: &Path) -> Result<Vec<Entry>> {
    let root = root
        .canonicalize()
        .with_context(|| format!("could not open library folder {}", root.display()))?;
    if !root.is_dir() {
        anyhow::bail!("library path is not a folder: {}", root.display());
    }
    let mut videos = Vec::new();
    walk_videos(&root, &root, &mut videos)?;
    videos.sort_by(|a, b| cmp_natural_path(&a.0, &b.0));
    let mut out = Vec::with_capacity(videos.len());
    for (id, (video, rel)) in videos.into_iter().enumerate() {
        let script = script_for(&video);
        let meta = std::fs::metadata(&video).ok();
        let bytes = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        let modified_unix = meta
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        out.push(Entry {
            id,
            name: video
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string(),
            rel: rel.to_string_lossy().replace('/', "\\"),
            script: script.as_ref().map(|p| p.display().to_string()),
            has_script: script.is_some(),
            video: video.display().to_string(),
            bytes,
            modified_unix,
        });
    }
    Ok(out)
}

fn walk_videos(root: &Path, dir: &Path, out: &mut Vec<(PathBuf, PathBuf)>) -> Result<()> {
    // Library mode: scan only the selected folder (no subfolders), per user request.
    let mut names: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("could not read {}", dir.display()))?
        .collect::<std::result::Result<Vec<_>, _>>()
        .with_context(|| format!("could not read {}", dir.display()))?;
    names.sort_by_key(|e| e.file_name().to_string_lossy().to_lowercase());
    for e in names {
        let name = e.file_name();
        let name = name.to_string_lossy();
        if name.starts_with('.') {
            continue;
        }
        let path = e.path();
        let ft = match e.file_type() {
            Ok(ft) => ft,
            Err(_) => continue,
        };
        if ft.is_file() && crate::is_video(&path) {
            let rel = path.strip_prefix(root).unwrap_or(&path).to_path_buf();
            out.push((path, rel));
        }
        // subfolders intentionally ignored
    }
    Ok(())
}

fn script_for(video: &Path) -> Option<PathBuf> {
    let stem = video.file_stem()?.to_string_lossy().to_string();
    let parent = video.parent()?;
    let direct = video.with_extension("funscript");
    if direct.is_file() {
        return Some(direct);
    }
    // Tolerate same-stem scripts with extra tags (e.g. clip.model.funscript)
    let mut matches: Vec<PathBuf> = std::fs::read_dir(parent)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .filter(|p| {
            p.extension()
                .and_then(|x| x.to_str())
                .map(|x| x.eq_ignore_ascii_case("funscript"))
                .unwrap_or(false)
        })
        .filter(|p| {
            let n = p.file_name().unwrap_or_default().to_string_lossy();
            let nlow = n.to_ascii_lowercase();
            nlow == format!("{}.funscript", stem.to_ascii_lowercase())
                || nlow.starts_with(&format!("{}.", stem.to_ascii_lowercase()))
        })
        .collect();
    matches.sort_by(|a, b| {
        let al = a.file_name().unwrap_or_default().to_string_lossy().len();
        let bl = b.file_name().unwrap_or_default().to_string_lossy().len();
        al.cmp(&bl)
    });
    matches.into_iter().next()
}

fn cmp_natural_path(a: &Path, b: &Path) -> Ordering {
    let ka = a.to_string_lossy().to_lowercase();
    let kb = b.to_string_lossy().to_lowercase();
    ka.cmp(&kb)
}

pub fn run(root: &Path, _open_browser: bool, bundle: Option<PathBuf>, cache_root: PathBuf) -> Result<()> {
    let root = root
        .canonicalize()
        .with_context(|| format!("could not open library folder {}", root.display()))?;
    let entries = scan(&root)?;
    let server = tiny_http::Server::http("127.0.0.1:0")
        .map_err(|e| anyhow::anyhow!("could not start library server: {e}"))?;
    let port = server
        .server_addr()
        .to_ip()
        .context("library server has no address")?
        .port();
    let url = format!("http://127.0.0.1:{port}/");
    println!("  [LIB ] {}", root.display());
    println!("  [LIB ] {} videos ({} with scripts)", entries.len(), entries.iter().filter(|e| e.has_script).count());
    println!("  [LIB ] {url}");
    println!("  [LIB ] Library mode: browse/open existing files only. No generation, no inference, no transcoding.");
    println!("  [LIB ] Cached-session restyle is opt-in per video (head pass over existing latents).");

    let state = std::sync::Arc::new(std::sync::Mutex::new(LibState {
        root: root.display().to_string(),
        entries,
        bundle_path: bundle,
        bundle: None,
        sessions: HashMap::new(),
        cache_root: Some(cache_root),
    }));
    serve(server, state);
    Ok(())
}

/// What the terminal UI needs from a library server it started itself.
pub struct Handle {
    pub url: String,
    /// The same state the server answers from, for the terminal's batch.
    pub(crate) state: Arc<std::sync::Mutex<LibState>>,
}

/// `run`'s server on a thread, with no console output: the terminal UI owns
/// the screen, and a line printed here would be drawn over it.
pub fn spawn(root: &Path, bundle: Option<PathBuf>, cache_root: Option<PathBuf>) -> Result<Handle> {
    let root = root
        .canonicalize()
        .with_context(|| format!("could not open library folder {}", root.display()))?;
    let entries = scan(&root)?;
    let server = tiny_http::Server::http("127.0.0.1:0")
        .map_err(|e| anyhow::anyhow!("could not start library server: {e}"))?;
    let port = server
        .server_addr()
        .to_ip()
        .context("library server has no address")?
        .port();
    let state = std::sync::Arc::new(std::sync::Mutex::new(LibState {
        root: root.display().to_string(),
        entries,
        bundle_path: bundle,
        bundle: None,
        sessions: HashMap::new(),
        cache_root,
    }));
    let shared = Arc::clone(&state);
    std::thread::spawn(move || serve(server, state));
    Ok(Handle {
        url: format!("http://127.0.0.1:{port}/"),
        state: shared,
    })
}

fn serve(server: tiny_http::Server, state: Arc<std::sync::Mutex<LibState>>) {
    for mut req in server.incoming_requests() {
        let url_full = req.url().to_string();
        let path = url_full.split('?').next().unwrap_or("/").to_string();
        match (req.method(), path.as_str()) {
            (&Method::Get, "/") => {
                let body = page_html();
                let mut r = Response::from_string(body);
                r.add_header(Header::from_bytes(&b"Content-Type"[..], &b"text/html; charset=utf-8"[..]).unwrap());
                let _ = req.respond(r);
            }
            (&Method::Get, "/edit") => {
                let id = query_usize(&url_full, "id");
                let st = state.lock().unwrap();
                let ok = id.map(|id| id < st.entries.len()).unwrap_or(false);
                drop(st);
                if ok {
                    let mut r = Response::from_string(crate::review::page_html());
                    r.add_header(Header::from_bytes(&b"Content-Type"[..], &b"text/html; charset=utf-8"[..]).unwrap());
                    let _ = req.respond(r);
                } else {
                    let _ = req.respond(Response::from_string("not found").with_status_code(StatusCode(404)));
                }
            }
            // The page polls this to notice a new run. A library server has one
            // identity, and the page's own state names it the same way.
            (&Method::Get, "/ping") => {
                let _ = req.respond(Response::from_string("library"));
            }
            // `/state` is what the review page polls while a re-style is
            // settling. In library mode it is the same per-entry state as
            // `/api/state`; the id rides in `?id=`.
            (&Method::Get, "/state") => {
                let id = query_usize(&url_full, "id");
                let mut st = state.lock().unwrap();
                if let Some(i) = id {
                    ensure_entry(&mut st, i);
                }
                let id = id.or_else(|| {
                    if st.sessions.len() == 1 {
                        st.sessions.keys().next().copied()
                    } else {
                        None
                    }
                });
                let body = id.and_then(|id| library_state_json(&st, id).ok());
                drop(st);
                match body {
                    Some(body) => respond_json(req, &body),
                    None => { let _ = req.respond(Response::from_string("not found").with_status_code(StatusCode(404))); }
                }
            }
            (&Method::Get, "/api/list") => {
                let st = state.lock().unwrap();
                let body = serde_json::json!({
                    "root": st.root,
                    "entries": st.entries,
                });
                drop(st);
                respond_json(req, &body);
            }
            (&Method::Post, "/api/cache") => {
                let body = read_body(&mut req);
                let v: serde_json::Value = serde_json::from_str(&body).unwrap_or(serde_json::Value::Null);
                let id = v.get("id").and_then(|x| x.as_u64()).map(|x| x as usize);
                let path = v.get("path").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let restyle = v.get("restyle").and_then(|x| x.as_bool()).unwrap_or(false);
                let res = (|| -> Result<serde_json::Value> {
                    let id = id.context("missing id")?;
                    let mut st = state.lock().unwrap();
                    attach_cache(&mut st, id, &path, restyle)?;
                    library_state_json(&st, id)
                })();
                match res {
                    Ok(body) => respond_json(req, &body),
                    Err(e) => { let _ = req.respond(Response::from_string(format!("{e:#}")).with_status_code(StatusCode(400))); }
                }
            }
            (&Method::Post, "/api/restyle") => {
                let body = read_body(&mut req);
                let v: serde_json::Value = serde_json::from_str(&body).unwrap_or(serde_json::Value::Null);
                let id = v.get("id").and_then(|x| x.as_u64()).map(|x| x as usize);
                let enabled = v.get("enabled").and_then(|x| x.as_bool()).unwrap_or(false);
                let res = (|| -> Result<serde_json::Value> {
                    let id = id.context("missing id")?;
                    let mut st = state.lock().unwrap();
                    set_restyle(&mut st, id, enabled)?;
                    library_state_json(&st, id)
                })();
                match res {
                    Ok(body) => respond_json(req, &body),
                    Err(e) => { let _ = req.respond(Response::from_string(format!("{e:#}")).with_status_code(StatusCode(400))); }
                }
            }
            (&Method::Post, "/api/revert") => {
                let body = read_body(&mut req);
                let v: serde_json::Value = serde_json::from_str(&body).unwrap_or(serde_json::Value::Null);
                let id = v.get("id").and_then(|x| x.as_u64()).map(|x| x as usize);
                let res = (|| -> Result<serde_json::Value> {
                    let id = id.context("missing id")?;
                    let mut st = state.lock().unwrap();
                    if let Some(s) = st.sessions.get_mut(&id) {
                        s.styled = None;
                        s.compare_actions = None;
                    }
                    library_state_json(&st, id)
                })();
                match res {
                    Ok(body) => respond_json(req, &body),
                    Err(e) => { let _ = req.respond(Response::from_string(format!("{e:#}")).with_status_code(StatusCode(400))); }
                }
            }
            (&Method::Get, "/api/exists") => {
                let p = query_string(&url_full, "path").unwrap_or_default();
                let exists = !p.trim().is_empty() && Path::new(&p).is_file();
                respond_json(req, &serde_json::json!({ "exists": exists }));
            }
            (&Method::Get, "/api/cache_video") => {
                let id = query_usize(&url_full, "id");
                let st = state.lock().unwrap();
                let p = id
                    .and_then(|id| st.sessions.get(&id))
                    .and_then(|s| s.norm.clone());
                drop(st);
                if let Some(p) = p { serve_file(req, &p); }
                else { let _ = req.respond(Response::from_string("no cached picture").with_status_code(StatusCode(404))); }
            }
            (&Method::Get, "/api/state") => {
                let id = query_usize(&url_full, "id");
                let mut st = state.lock().unwrap();
                if let Some(i) = id {
                    ensure_entry(&mut st, i);
                }
                let body = id.and_then(|id| library_state_json(&st, id).ok());
                drop(st);
                match body {
                    Some(body) => respond_json(req, &body),
                    None => { let _ = req.respond(Response::from_string("not found").with_status_code(StatusCode(404))); }
                }
            }
            (&Method::Post, "/api/draft") => {
                let body = read_body(&mut req);
                let v: serde_json::Value = serde_json::from_str(&body).unwrap_or(serde_json::Value::Null);
                let id = v.get("id").and_then(|x| x.as_u64()).map(|x| x as usize);
                let mut st = state.lock().unwrap();
                let res = match id {
                    Some(id) => start_draft(&mut st, id),
                    None => Err(anyhow::anyhow!("missing video id")),
                };
                drop(st);
                match res {
                    Ok(()) => respond_json(req, &serde_json::json!({ "started": true })),
                    Err(e) => { let _ = req.respond(Response::from_string(format!("{e:#}")).with_status_code(StatusCode(400))); }
                }
            }
            (&Method::Post, "/api/pick_save") => {
                let body = read_body(&mut req);
                let v: serde_json::Value = serde_json::from_str(&body).unwrap_or(serde_json::Value::Null);
                let suggest = v.get("suggest").and_then(|x| x.as_str()).map(PathBuf::from).unwrap_or_default();
                let picked = save_dialog(&suggest).map(|p| p.display().to_string());
                respond_json(req, &serde_json::json!({ "path": picked }));
            }
            (&Method::Get, "/api/draft_status") => {
                let id = query_usize(&url_full, "id").unwrap_or(0);
                respond_json(req, &draft_status(id));
            }
            (&Method::Get, "/api/drafts") => {
                let id = query_usize(&url_full, "id");
                let st = state.lock().unwrap();
                let body = id.and_then(|id| st.entries.get(id)).map(|e| draft_list(&PathBuf::from(&e.video)));
                drop(st);
                match body {
                    Some(list) => respond_json(req, &serde_json::json!({ "drafts": list })),
                    None => { let _ = req.respond(Response::from_string("not found").with_status_code(StatusCode(404))); }
                }
            }
            (&Method::Get, "/api/video") => {
                let id = query_usize(&url_full, "id");
                let st = state.lock().unwrap();
                if let Some(e) = id.and_then(|id| st.entries.get(id)) {
                    let p = PathBuf::from(&e.video);
                    drop(st);
                    serve_file(req, &p);
                } else {
                    let _ = req.respond(Response::from_string("not found").with_status_code(StatusCode(404)));
                }
            }
            (&Method::Get, "/api/script") => {
                let id = query_usize(&url_full, "id");
                let st = state.lock().unwrap();
                let p = id
                    .and_then(|id| st.entries.get(id))
                    .and_then(|e| e.script.as_ref())
                    .map(PathBuf::from);
                drop(st);
                if let Some(p) = p {
                    serve_file(req, &p);
                } else {
                    let _ = req.respond(Response::from_string("no script").with_status_code(StatusCode(404)));
                }
            }
            (&Method::Get, "/api/script_file") => {
                let p = query_string(&url_full, "path").map(PathBuf::from);
                if let Some(p) = p {
                    if p.extension().and_then(|x| x.to_str()).map(|x| x.eq_ignore_ascii_case("funscript")).unwrap_or(false) && p.is_file() {
                        serve_file(req, &p);
                    } else { let _ = req.respond(Response::from_string("not found").with_status_code(StatusCode(404))); }
                } else { let _ = req.respond(Response::from_string("missing path").with_status_code(StatusCode(400))); }
            }
            (&Method::Post, "/api/save") => {
                let body = read_body(&mut req);
                let v: serde_json::Value = serde_json::from_str(&body).unwrap_or(serde_json::Value::Null);
                let pathv = v.get("path").and_then(|x| x.as_str()).map(PathBuf::from);
                let actions = v.get("actions").cloned().unwrap_or(serde_json::Value::Null);
                // A save is hand work only when its points are neither what the
                // program restyled nor what the file already holds: saving a
                // restyle, or an unchanged file, is not. A hand save is marked, so
                // the batch and review treat the script as hand work.
                let body_pairs: Vec<(i64, i64)> = actions
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| Some((x.get("at")?.as_f64()?.round() as i64, x.get("pos")?.as_f64()?.round() as i64)))
                            .collect()
                    })
                    .unwrap_or_default();
                let hand = {
                    let st = state.lock().unwrap();
                    let styled = v
                        .get("id")
                        .and_then(|x| x.as_u64())
                        .and_then(|id| st.sessions.get(&(id as usize)))
                        .and_then(|s| s.styled.as_ref())
                        .map(|s| s.actions.iter().map(|a| (a.at, a.pos)).collect::<Vec<_>>());
                    // a file not yet on disk holds no points, so saving none is no change
                    let on_disk = pathv.as_ref().map(|p| {
                        funscript_actions(p)
                            .unwrap_or_default()
                            .iter()
                            .map(|a| (a.at, a.pos))
                            .collect::<Vec<_>>()
                    });
                    styled.as_deref() != Some(body_pairs.as_slice()) && on_disk.as_deref() != Some(body_pairs.as_slice())
                };
                let meta = {
                    let mut m = v.get("metadata").cloned().unwrap_or(serde_json::json!({}));
                    if !m.is_object() {
                        m = serde_json::json!({});
                    }
                    if let Some(o) = m.as_object_mut() {
                        if hand {
                            o.insert("hand_edited".into(), serde_json::json!(true));
                        } else {
                            o.remove("hand_edited");
                        }
                    }
                    Some(m)
                };
                let entry = v.get("id").and_then(|x| x.as_u64()).map(|x| x as usize);
                let res = pathv.ok_or_else(|| anyhow::anyhow!("missing path")).and_then(|p| save_script(&p, &actions, meta.as_ref()));
                match res {
                    Ok(()) => {
                        // The file is now the truth: drop any in-memory restyle
                        // so a reload serves what was actually saved.
                        if let Some(id) = entry {
                            let mut st = state.lock().unwrap();
                            if let Some(s) = st.sessions.get_mut(&id) {
                                s.styled = None;
                                s.compare_actions = None;
                            }
                        }
                        let _ = req.respond(Response::from_string("ok"));
                    }
                    Err(e) => { let _ = req.respond(Response::from_string(format!("{e:#}")).with_status_code(StatusCode(500))); }
                }
            }
            // A funscript on disk, as the file list shows it: its actions.
            (&Method::Get, "/api/compare") => {
                let actions = query_string(&url_full, "path")
                    .map(PathBuf::from)
                    .and_then(|p| funscript_actions(&p))
                    .unwrap_or_default();
                respond_json(req, &serde_json::json!({ "actions": actions }));
            }
            (&Method::Get, pth) if pth.starts_with("/video/") => {
                let id = query_usize(&url_full, "id");
                let st = state.lock().unwrap();
                let p = id.and_then(|id| st.entries.get(id)).map(|e| PathBuf::from(&e.video));
                let root = st.cache_root.clone();
                drop(st);
                match p {
                    Some(p) => serve_file(req, &browser_video(&p, root.as_deref())),
                    None => { let _ = req.respond(Response::from_string("not found").with_status_code(StatusCode(404))); }
                }
            }
            // A restyle lives in memory only; serve it before the file.
            (&Method::Get, pth) if pth.starts_with("/script/") => {
                let entry_id = query_usize(&url_full, "id");
                let draft = query_string(&url_full, "path").map(PathBuf::from);
                let st = state.lock().unwrap();
                let in_memory = entry_id
                    .and_then(|id| st.sessions.get(&id))
                    .and_then(restyled_script_json);
                let p = draft.or_else(|| {
                    entry_id
                        .and_then(|id| st.entries.get(id))
                        .and_then(|e| e.script.clone())
                        .map(PathBuf::from)
                });
                drop(st);
                if let Some(body) = in_memory {
                    respond_json(req, &body);
                } else if let Some(p) = p {
                    serve_file(req, &p);
                } else if entry_id.is_some_and(|id| id < state.lock().unwrap().entries.len()) {
                    // a video with no script opens empty: a restyle or a draft fills it
                    respond_json(req, &serde_json::json!({ "actions": [] }));
                } else {
                    let _ = req.respond(Response::from_string("no script").with_status_code(StatusCode(404)));
                }
            }
            (&Method::Get, pth) if pth.starts_with("/conf/") => {
                let id = query_usize(&url_full, "id");
                let st = state.lock().unwrap();
                let entry = id.or_else(|| {
                    // The page asks `/conf/<clip>`; in library mode clip 0 is
                    // the open entry. Fall back to it so an id-less request works.
                    st.sessions.keys().next().copied()
                });
                let body = match entry.and_then(|id| st.sessions.get(&id)) {
                    Some(s) if !s.conf.is_empty() => {
                        let (hz, row0) = match &st.bundle {
                            Some(b) => (b.manifest.row_hz(), b.manifest.row_ms(0)),
                            None => {
                                let span = s.meta.span_ms.max(1) as f64;
                                (s.meta.rows as f64 * 1000.0 / span, 0.0)
                            }
                        };
                        let conf: Vec<serde_json::Value> = s
                            .conf
                            .iter()
                            .map(|&v| {
                                if v.is_finite() {
                                    serde_json::json!((v * 1000.0).round() / 1000.0)
                                } else {
                                    serde_json::Value::Null
                                }
                            })
                            .collect();
                        serde_json::json!({"fps": hz, "row0": row0, "conf": conf})
                    }
                    _ => serde_json::json!({"fps":30.0,"row0":0.0,"conf":null}),
                };
                drop(st);
                respond_json(req, &body);
            }
            // The compared model's line, as the last restyle made it. It lives
            // in memory only, like the restyled script it sits beside.
            (&Method::Get, pth) if pth.starts_with("/compare/") => {
                let id = query_usize(&url_full, "id");
                let st = state.lock().unwrap();
                let actions = id
                    .and_then(|id| st.sessions.get(&id))
                    .and_then(|s| s.compare_actions.clone())
                    .unwrap_or_default();
                drop(st);
                respond_json(req, &serde_json::json!({ "actions": actions }));
            }
            (&Method::Get, "/lang") => {
                let mut r = Response::from_string(crate::lang::catalog_json().to_string());
                r.add_header(Header::from_bytes(&b"Content-Type"[..], &b"application/json; charset=utf-8"[..]).unwrap());
                let _ = req.respond(r);
            }
            (&Method::Get, "/waves") => {
                let mut r = Response::from_string(crate::wave::value().to_string());
                r.add_header(Header::from_bytes(&b"Content-Type"[..], &b"application/json; charset=utf-8"[..]).unwrap());
                let _ = req.respond(r);
            }
            (&Method::Post, "/params") => {
                let body = read_body(&mut req);
                let v: serde_json::Value =
                    serde_json::from_str(&body).unwrap_or(serde_json::Value::Null);
                // The page sends the library entry id; fall back to the query
                // and then to the one attached session.
                let id = v
                    .get("id")
                    .and_then(|x| x.as_u64())
                    .map(|x| x as usize)
                    .or_else(|| query_usize(&url_full, "id"));
                let res = (|| -> Result<serde_json::Value> {
                    let mut st = state.lock().unwrap();
                    let id = match id {
                        Some(id) => id,
                        None if st.sessions.len() == 1 => *st.sessions.keys().next().unwrap(),
                        None => anyhow::bail!("attach a cached session (or pass id) first"),
                    };
                    // Restyle is opt-in: without it this is still the no-write
                    // library editor, and generation stays disabled.
                    let enabled = st.sessions.get(&id).map(|s| s.restyle).unwrap_or(false);
                    anyhow::ensure!(
                        enabled,
                        "Library mode: enable cached-session restyle first (no inference/transcode/crop)"
                    );
                    run_restyle(&mut st, id, &body)?;
                    library_state_json(&st, id)
                })();
                match res {
                    Ok(body) => respond_json(req, &body),
                    Err(e) => {
                        let _ = req.respond(
                            Response::from_string(format!("{e:#}")).with_status_code(StatusCode(409)),
                        );
                    }
                }
            }
            (&Method::Post, _) => {
                let _ = read_body(&mut req);
                let _ = req.respond(Response::from_string("unsupported in library mode").with_status_code(StatusCode(400)));
            }
            _ => {
                let _ = req.respond(Response::from_string("not found").with_status_code(StatusCode(404)));
            }
        }
    }
}

/// The actions of a funscript on disk, or `None` if it is not one.
pub(crate) fn funscript_actions(p: &Path) -> Option<Vec<style::Action>> {
    // a copy kept as `<name>.funscript.hand.bak` is still a funscript
    let is_funscript = p
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase().contains(".funscript"))
        .unwrap_or(false);
    if !is_funscript || !p.is_file() {
        return None;
    }
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(p).ok()?).ok()?;
    Some(
        v.get("actions")
            .and_then(|a| a.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| {
                        Some(style::Action {
                            at: x.get("at")?.as_f64()?.round() as i64,
                            pos: x.get("pos")?.as_f64()?.round() as i64,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default(),
    )
}
/// `--diagnose`: read-only. For each video in `dir`, print the fingerprint the
/// program looks its cache up by, whether that cache is under `cache_root`, and
/// the model its script records. Nothing is written and no model is loaded.
pub fn diagnose(dir: &Path, cache_root: &Path) -> Result<()> {
    let entries = scan(dir)?;
    let (mut with_script, mut with_cache) = (0usize, 0usize);
    println!("  {:<60} {:<18} {:<6} model", "video", "fingerprint", "cache");
    for e in &entries {
        let video = PathBuf::from(&e.video);
        let fp = crate::cache::fingerprint(&video).unwrap_or_else(|x| format!("error: {x}"));
        let cached = cache_root.join(&fp).join("meta.json").is_file();
        let (_, meta) = script_actions(e);
        let model = meta.get("model").and_then(|m| m.as_str()).unwrap_or("-");
        if e.has_script {
            with_script += 1;
        }
        if cached {
            with_cache += 1;
        }
        println!(
            "  {:<60} {:<18} {:<6} {}",
            e.name,
            fp,
            if cached { "yes" } else { "no" },
            model
        );
    }
    println!(
        "  {} videos, {} with scripts, {} with a cache under {}",
        entries.len(),
        with_script,
        with_cache,
        cache_root.display()
    );
    Ok(())
}

/// What the terminal's batch asks for: the videos (positions in this folder's
/// scan), the model to convert them to, and whether each funscript is replaced
/// or a new one is written beside the video.
pub struct BatchJob {
    pub ids: Vec<usize>,
    pub model: String,
    pub overwrite: bool,
    /// With `overwrite`: keep the old funscript as `.bak` first. Off, the
    /// original is removed for good.
    pub backup: bool,
}

/// What a dry run found: one line per video, and the summary with its estimate.
pub struct DryRun {
    pub lines: Vec<String>,
    pub summary: String,
}

/// `m:ss` or `h:mm:ss` as seconds.
fn parse_clock(s: &str) -> Option<f64> {
    s.split(':').try_fold(0.0, |acc, part| part.parse::<f64>().ok().map(|x| acc * 60.0 + x))
}

/// Head-pass seconds per second of video, from the batch log's own timings: the
/// `cache+head` stage over the length of every converted video it recorded.
fn timing_ratio(log: &Path) -> Option<(f64, usize)> {
    let txt = std::fs::read_to_string(log).ok()?;
    let (mut head, mut len, mut n) = (0.0f64, 0.0f64, 0usize);
    for line in txt.lines() {
        let (Some(v), Some(c)) = (line.find(", video "), line.find("cache+head ")) else {
            continue;
        };
        let Some(video) = line[v + 8..].split_whitespace().next().and_then(parse_clock) else {
            continue;
        };
        let Some(h) = line[c + 11..].split('s').next().and_then(|x| x.parse::<f64>().ok()) else {
            continue;
        };
        head += h;
        len += video;
        n += 1;
    }
    (n > 0 && len > 0.0).then(|| (head / len, n))
}

/// Estimate a batch without doing it: nothing is written and no model is loaded.
/// Each video is classified the way the run would classify it, and a video that
/// would convert is costed from its cache's length and the batch log's own
/// timings. With no timing history yet, the estimate says it is a rough guess.
pub fn dry_run(
    state: &Arc<std::sync::Mutex<LibState>>,
    job: &BatchJob,
    log: &Path,
) -> DryRun {
    let st = state.lock().unwrap();
    let root = st.cache_root.clone();
    let ratio = timing_ratio(log);
    let (mut would, mut skipped, mut secs_total) = (0usize, 0usize, 0.0f64);
    let mut lines = Vec::new();
    for &id in &job.ids {
        let Some(e) = st.entries.get(id) else {
            continue;
        };
        let name = e.name.clone();
        let video = PathBuf::from(&e.video);
        // a video with no script is rebuilt from its cache as `<video>.funscript`
        let had_script = e.script.is_some();
        let script = e.script.as_ref().map(PathBuf::from).unwrap_or_else(|| video.with_extension("funscript"));
        let (_, meta) = script_actions(e);
        let from = meta
            .get("model")
            .and_then(|m| m.as_str())
            .unwrap_or(if had_script { "unknown" } else { "no script" })
            .to_string();
        if from == job.model {
            skipped += 1;
            lines.push(format!("{name}  {from} ---> no changes made"));
            continue;
        }
        if had_script && job.overwrite && crate::hand_protected(&script) {
            skipped += 1;
            lines.push(format!("{name}  {from} ---> hand-made or hand-edited, kept"));
            continue;
        }
        let dest = if job.overwrite || !had_script {
            script.clone()
        } else {
            video.with_file_name(format!(
                "{}.{}.funscript",
                video.file_stem().unwrap_or_default().to_string_lossy(),
                job.model
            ))
        };
        if !job.overwrite && dest.exists() {
            skipped += 1;
            lines.push(format!("{name}  {from} ---> {} already exists, nothing written", job.model));
            continue;
        }
        let cache = root.as_deref().and_then(|r| video_cache_dir(r, &video));
        let Some(dir) = cache else {
            skipped += 1;
            lines.push(format!("{name}  {from} ---> no cache for this video, nothing changed"));
            continue;
        };
        let span_secs = read_cache_meta(&dir).map(|m| m.span_ms as f64 / 1000.0).unwrap_or(0.0);
        let est = ratio.map(|(r, _)| span_secs * r);
        would += 1;
        secs_total += est.unwrap_or(0.0);
        let when = est.map(|s| format!(", about {}", mss(s))).unwrap_or_default();
        lines.push(format!("{name}  {from} ---> {}  (would convert{when})", job.model));
    }
    let basis = match ratio {
        Some((_, n)) => format!("from the {n} videos timed in your batch log"),
        None => "a rough guess: there is no timing history in the batch log yet".to_string(),
    };
    let summary = format!(
        "{would} would convert, {skipped} skipped -- estimated {} ({basis})",
        mss(secs_total)
    );
    DryRun { lines, summary }
}

/// The models the cache can be read with, for the batch's choice.
pub fn batch_models(state: &Arc<std::sync::Mutex<LibState>>) -> Result<Vec<String>> {
    let mut st = state.lock().unwrap();
    let bundle = ensure_bundle(&mut st)?;
    Ok(bundle.pack_names())
}

/// How one video ended in a batch, for the summary at the end of the run.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Converted,
    Unchanged,
    Skipped,
    Failed,
}

/// The wall time of each stage of one video, in the order they ran. The log
/// keeps these so a run can be read for where its time went.
#[derive(Default)]
struct Stages {
    times: Vec<(&'static str, f64)>,
    /// The video's length in seconds, when it could be read.
    len: Option<f64>,
    name: String,
    from: String,
    /// What a converted video left on disk, for the manifest.
    written: Option<Written>,
}

/// One converted video's files: the funscript that was written (a new file
/// beside the video, or the replaced original), and the backup kept for it.
#[derive(Clone)]
struct Written {
    video: PathBuf,
    script: PathBuf,
    created: bool,
    backup: Option<PathBuf>,
}

/// One video's row in the batch's CSV.
struct Row {
    name: String,
    from: String,
    outcome: Outcome,
    secs: f64,
    len: Option<f64>,
    detail: String,
}

impl Stages {
    fn time<T>(&mut self, name: &'static str, f: impl FnOnce() -> T) -> T {
        let at = std::time::Instant::now();
        let out = f();
        self.times.push((name, at.elapsed().as_secs_f64()));
        out
    }

    fn total(&self) -> f64 {
        self.times.iter().map(|(_, s)| s).sum()
    }

    fn tag(&self) -> String {
        if self.times.is_empty() {
            return String::new();
        }
        let parts: Vec<String> = self.times.iter().map(|(n, s)| format!("{n} {s:.1}s")).collect();
        format!("  [{}, total {:.1}s]", parts.join(", "), self.total())
    }
}

/// `m:ss`, or `h:mm:ss` past an hour, for the batch's lines.
fn mss(secs: f64) -> String {
    let s = secs.round() as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}

/// Convert each video's funscript to `job.model`, one video at a time. Each
/// video is reported as one line with its stage times, and the run ends with a
/// summary. Nothing already on disk is replaced unless the job says so, and then
/// the old file is kept beside it as `.bak`.
pub fn run_batch(
    state: &Arc<std::sync::Mutex<LibState>>,
    job: &BatchJob,
    stop: &std::sync::atomic::AtomicBool,
    report: &mut dyn FnMut(String, String),
) {
    let started = std::time::Instant::now();
    let (mut converted, mut unchanged, mut skipped, mut failed) = (0usize, 0usize, 0usize, 0usize);
    let mut stage_sums: Vec<(&'static str, f64)> = Vec::new();
    let mut converted_secs = 0.0;
    let mut done = 0usize;
    let stamp = std::time::SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let mut rows: Vec<Row> = Vec::new();
    let mut written: Vec<Written> = Vec::new();
    for &id in &job.ids {
        // a stop finishes nothing new: the video in hand was the last one
        if stop.load(std::sync::atomic::Ordering::Relaxed) {
            let line = format!(
                "stopped at your request -- {done} of {} done, the rest were not started",
                job.ids.len()
            );
            report(line.clone(), line);
            break;
        }
        done += 1;
        let mut stages = Stages::default();
        let (outcome, line) = convert_one(state, id, job, stamp, &mut stages);
        // the panel gets the outcome, the time and the length; the stage times
        // go to the log, which is where anyone reading a run's cost will look
        let len = stages
            .len
            .map(mss)
            .unwrap_or_else(|| "?".to_string());
        let shown = format!("{line}  took {}, video {len}", mss(stages.total()));
        report(shown.clone(), format!("{shown}{}", stages.tag()));
        rows.push(Row {
            name: stages.name.clone(),
            from: stages.from.clone(),
            outcome,
            secs: stages.total(),
            len: stages.len,
            detail: line.clone(),
        });
        if let Some(w) = stages.written.clone() {
            written.push(w);
        }
        match outcome {
            Outcome::Converted => converted += 1,
            Outcome::Unchanged => unchanged += 1,
            Outcome::Skipped => skipped += 1,
            Outcome::Failed => failed += 1,
        }
        if outcome == Outcome::Converted {
            converted_secs += stages.total();
            for (name, secs) in &stages.times {
                match stage_sums.iter_mut().find(|(n, _)| *n == *name) {
                    Some((_, sum)) => *sum += secs,
                    None => stage_sums.push((*name, *secs)),
                }
            }
        }
    }
    let summary = format!(
        "summary: {converted} converted, {unchanged} already on {}, {skipped} skipped, {failed} failed, of {} videos, in {}",
        job.model,
        job.ids.len(),
        mss(started.elapsed().as_secs_f64())
    );
    report(summary.clone(), summary);
    if converted > 0 {
        let avg: Vec<String> = stage_sums
            .iter()
            .map(|(n, s)| format!("{n} {:.1}s", s / converted as f64))
            .collect();
        let average = format!(
            "average per converted video: {} (total {:.1}s)",
            avg.join(", "),
            converted_secs / converted as f64
        );
        report(average.clone(), average);
    }
    // the panel names the files once; the log gets their paths and the undo command
    let files = write_batch_files(job, &rows, &written, stamp);
    if !files.is_empty() {
        report(
            "summary and undo manifest written to goblinscript-reports (paths in the log)".to_string(),
            files.join("\n"),
        );
    }
    let removed = prune_reports(&reports_dir(), REPORTS_KEPT);
    if removed > 0 {
        let note = format!(
            "removed {removed} older batch report(s): only the newest {REPORTS_KEPT} batches are kept"
        );
        report(note.clone(), note);
    }
}

/// How many batches keep their reports (CSV, manifest). Older ones are removed
/// when a new batch finishes.
pub const REPORTS_KEPT: usize = 20;

/// The folder the batch's reports and log go in: `goblinscript-reports` beside
/// the exe.
pub fn reports_dir() -> PathBuf {
    #[cfg(test)]
    return std::env::temp_dir().join("gs_batch_files_test");
    #[cfg(not(test))]
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("goblinscript-reports")))
        .unwrap_or_else(|| PathBuf::from("goblinscript-reports"))
}

/// Remove the reports of every batch past the newest `keep`, by the time in
/// their names. Returns how many batches were removed.
fn prune_reports(dir: &Path, keep: usize) -> usize {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut by_stamp: std::collections::BTreeMap<u64, Vec<PathBuf>> = Default::default();
    for e in rd.flatten() {
        let p = e.path();
        let name = p.file_name().unwrap_or_default().to_string_lossy().to_string();
        let Some(rest) = name.strip_prefix("goblinscript-batch-") else {
            continue;
        };
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(stamp) = digits.parse::<u64>() {
            by_stamp.entry(stamp).or_default().push(p);
        }
    }
    let extra = by_stamp.len().saturating_sub(keep);
    for files in by_stamp.values().take(extra) {
        for p in files {
            let _ = std::fs::remove_file(p);
        }
    }
    extra
}

fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn outcome_word(o: Outcome) -> &'static str {
    match o {
        Outcome::Converted => "converted",
        Outcome::Unchanged => "unchanged",
        Outcome::Skipped => "skipped",
        Outcome::Failed => "failed",
    }
}

/// Write the batch's two files beside the exe, stamped with the time they were
/// written: the CSV summary (one row per video) and the manifest that
/// `--undo-batch` reads. Returns the lines to show, naming both.
fn write_batch_files(job: &BatchJob, rows: &[Row], written: &[Written], stamp: u64) -> Vec<String> {
    let dir = reports_dir();
    let _ = std::fs::create_dir_all(&dir);
    let csv_path = dir.join(format!("goblinscript-batch-{stamp}.csv"));
    let manifest_path = dir.join(format!("goblinscript-batch-{stamp}.manifest.json"));
    let mut out = String::from("video,model_before,model_after,outcome,seconds,video_seconds,detail\n");
    for r in rows {
        out.push_str(&format!(
            "{},{},{},{},{:.1},{},{}\n",
            csv_field(&r.name),
            csv_field(&r.from),
            csv_field(&job.model),
            outcome_word(r.outcome),
            r.secs,
            r.len.map(|s| format!("{s:.1}")).unwrap_or_default(),
            csv_field(&r.detail),
        ));
    }
    let mut msgs = Vec::new();
    match std::fs::write(&csv_path, out) {
        Ok(()) => msgs.push(format!("summary written to {}", csv_path.display())),
        Err(e) => msgs.push(format!("could not write the summary CSV: {e}")),
    }
    let entries: Vec<serde_json::Value> = written
        .iter()
        .map(|w| {
            serde_json::json!({
                "video": w.video.display().to_string(),
                "script": w.script.display().to_string(),
                "created": w.created,
                "backup": w.backup.as_ref().map(|b| b.display().to_string()),
            })
        })
        .collect();
    let manifest = serde_json::json!({
        "created_at": stamp,
        "model": job.model,
        "entries": entries,
    });
    match std::fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest).unwrap_or_default()) {
        Ok(()) if !written.is_empty() => msgs.push(format!(
            "to undo this batch: goblinscript --undo-batch \"{}\"",
            manifest_path.display()
        )),
        Ok(()) => {}
        Err(e) => msgs.push(format!("could not write the undo manifest: {e}")),
    }
    msgs
}

/// `--undo-batch`: put back what a batch did, from its manifest. A new file is
/// removed; a replaced funscript is restored from its backup. A replace made
/// with no backup cannot be undone, and says so. Once applied, the manifest is
/// renamed so the same batch cannot be undone twice. Returns the lines to show.
pub fn undo_batch(manifest: &Path) -> Result<Vec<String>> {
    let v: serde_json::Value = serde_json::from_slice(
        &std::fs::read(manifest).with_context(|| format!("could not read {}", manifest.display()))?,
    )
    .with_context(|| format!("{} is not a batch manifest", manifest.display()))?;
    let entries = v
        .get("entries")
        .and_then(|e| e.as_array())
        .context("the manifest has no entries")?;
    let mut out = Vec::new();
    for e in entries {
        let script = PathBuf::from(e.get("script").and_then(|s| s.as_str()).unwrap_or_default());
        let created = e.get("created").and_then(|c| c.as_bool()).unwrap_or(false);
        let backup = e.get("backup").and_then(|b| b.as_str()).map(PathBuf::from);
        if created {
            if script.exists() {
                std::fs::remove_file(&script)?;
                out.push(format!("removed {}", script.display()));
            } else {
                out.push(format!("already gone: {}", script.display()));
            }
            continue;
        }
        match backup {
            Some(bak) if bak.exists() => {
                // a copy, not a move: the file gets a fresh modified time, and the
                // backup stays in its folder, listed by the manifest
                std::fs::copy(&bak, &script)?;
                out.push(format!("restored {} from {}", script.display(), bak.display()));
            }
            Some(bak) => out.push(format!(
                "cannot restore {}: its backup {} is gone",
                script.display(),
                bak.display()
            )),
            None => out.push(format!("cannot undo {}: it was replaced with no backup", script.display())),
        }
    }
    let _ = std::fs::rename(manifest, manifest.with_extension("undone.json"));
    Ok(out)
}

/// What undoing a manifest would do, without doing it.
pub fn undo_preview(manifest: &Path) -> Vec<String> {
    let Ok(bytes) = std::fs::read(manifest) else {
        return vec![format!("could not read {}", manifest.display())];
    };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return vec![format!("{} is not a batch manifest", manifest.display())];
    };
    v.get("entries")
        .and_then(|e| e.as_array())
        .map(|entries| {
            entries
                .iter()
                .map(|e| {
                    let script = e.get("script").and_then(|s| s.as_str()).unwrap_or_default();
                    let created = e.get("created").and_then(|c| c.as_bool()).unwrap_or(false);
                    let backup = e.get("backup").and_then(|b| b.as_str());
                    if created {
                        format!("remove {script}")
                    } else {
                        match backup {
                            Some(b) if Path::new(b).exists() => format!("restore {script} from its backup"),
                            Some(_) => format!("cannot restore {script}: its backup is gone"),
                            None => format!("cannot undo {script}: it was replaced with no backup"),
                        }
                    }
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The newest batch manifest beside the exe that has not been undone yet.
pub fn latest_manifest() -> Option<PathBuf> {
    std::fs::read_dir(reports_dir())
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().unwrap_or_default().to_string_lossy().to_string();
            name.starts_with("goblinscript-batch-") && name.ends_with(".manifest.json")
        })
        .max()
}

/// Where a replaced funscript's backup goes: a `goblinscript-backups` folder
/// beside the video, one file per batch (named with the batch's time), so the
/// backups of several batches stay apart. The batch's manifest lists each one.
/// The one copy kept of a hand-made script before the review opens it:
/// `goblinscript-backups/<name>.hand.bak` beside the video. Made once; later
/// opens reuse it, so the review's comparison is always against the original.
pub(crate) fn hand_backup_path(script: &Path) -> PathBuf {
    let dir = script.parent().unwrap_or(Path::new(".")).join("goblinscript-backups");
    let name = script.file_name().unwrap_or_default().to_string_lossy().to_string();
    dir.join(format!("{name}.hand.bak"))
}

/// A backup of `script` that already holds exactly its bytes, from any earlier
/// backup in the folder beside it. Nothing new is written when one exists, so
/// the same script never piles up as copies under different times.
pub(crate) fn existing_backup_of(script: &Path) -> Option<PathBuf> {
    let dir = script.parent()?.join("goblinscript-backups");
    let name = script.file_name()?.to_string_lossy().to_string();
    let want = std::fs::read(script).ok()?;
    let prefix = format!("{name}.");
    for e in std::fs::read_dir(&dir).ok()?.flatten() {
        let p = e.path();
        let n = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        if !(n.starts_with(&prefix) && n.ends_with(".bak")) {
            continue;
        }
        if std::fs::metadata(&p).map(|m| m.len() as usize).ok() != Some(want.len()) {
            continue;
        }
        if std::fs::read(&p).ok().as_deref() == Some(want.as_slice()) {
            return Some(p);
        }
    }
    None
}

/// Keep `script` as a backup: an identical backup already in the folder is
/// reused, otherwise a new one is written under this time. With `move_original`
/// the script itself leaves its place (the create run's hand-made backup).
pub(crate) fn keep_backup(script: &Path, stamp: u64, move_original: bool) -> std::io::Result<PathBuf> {
    if let Some(existing) = existing_backup_of(script) {
        if move_original {
            std::fs::remove_file(script)?;
        }
        return Ok(existing);
    }
    let bak = backup_path(script, stamp);
    if let Some(dir) = bak.parent() {
        std::fs::create_dir_all(dir)?;
    }
    if move_original {
        std::fs::rename(script, &bak)?;
    } else {
        std::fs::copy(script, &bak)?;
    }
    Ok(bak)
}

pub(crate) fn backup_path(script: &Path, stamp: u64) -> PathBuf {
    let dir = script.parent().unwrap_or(Path::new(".")).join("goblinscript-backups");
    let _ = std::fs::create_dir_all(&dir);
    let name = script.file_name().unwrap_or_default().to_string_lossy().to_string();
    let mut n = 1usize;
    loop {
        let file = if n == 1 {
            format!("{name}.{stamp}.bak")
        } else {
            format!("{name}.{stamp}-{n}.bak")
        };
        let p = dir.join(file);
        if !p.exists() {
            return p;
        }
        n += 1;
    }
}
fn convert_one(
    state: &Arc<std::sync::Mutex<LibState>>,
    id: usize,
    job: &BatchJob,
    stamp: u64,
    stages: &mut Stages,
) -> (Outcome, String) {
    let mut st = state.lock().unwrap();
    let Some(e) = st.entries.get(id) else {
        return (Outcome::Skipped, format!("#{id}  not in this folder, skipped"));
    };
    stages.name = e.name.clone();
    let name = e.name.clone();
    let video = PathBuf::from(&e.video);
    // a video with no script is rebuilt from its cache as `<video>.funscript`
    let had_script = e.script.is_some();
    let script = e.script.as_ref().map(PathBuf::from).unwrap_or_else(|| video.with_extension("funscript"));
    stages.len = ffprobe_duration_ms(&video).map(|ms| ms / 1000.0);
    let (_, meta) = script_actions(e);
    let from = meta
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or(if had_script { "unknown" } else { "no script" })
        .to_string();
    stages.from = from.clone();
    if from == job.model {
        return (Outcome::Unchanged, format!("{name}  {from} ---> no changes made"));
    }
    // checked here, where the write happens, so no caller can skip it
    if had_script && job.overwrite && crate::hand_protected(&script) {
        return (
            Outcome::Skipped,
            format!("{name}  {from} ---> hand-made or hand-edited, kept"),
        );
    }
    let stem = video
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let dest = if job.overwrite || !had_script {
        script.clone()
    } else {
        video.with_file_name(format!("{stem}.{}.funscript", job.model))
    };
    if !job.overwrite && dest.exists() {
        return (
            Outcome::Skipped,
            format!("{name}  {from} ---> {} already exists, nothing written", job.model),
        );
    }
    stages.time("lookup", || ensure_auto_session(&mut st, id));
    if !st.sessions.contains_key(&id) {
        return (
            Outcome::Skipped,
            format!("{name}  {from} ---> no cache for this video, nothing changed"),
        );
    }
    if let Err(e) = stages.time("model", || ensure_bundle(&mut st)) {
        return (Outcome::Failed, format!("{name}  {from} ---> failed: {e:#}"));
    }
    if let Err(e) = stages.time("cache+head", || set_restyle(&mut st, id, true)) {
        return (Outcome::Failed, format!("{name}  {from} ---> failed: {e:#}"));
    }
    let mut body = review::params_json(&st.sessions[&id].params);
    body["model"] = serde_json::json!(job.model);
    body["compare"] = serde_json::Value::Null;
    body["clip"] = serde_json::json!(0);
    if let Err(e) = stages.time("style", || run_restyle(&mut st, id, &body.to_string())) {
        return (Outcome::Failed, format!("{name}  {from} ---> failed: {e:#}"));
    }
    let s = st.sessions.get_mut(&id).expect("session kept across the restyle");
    s.compare_actions = None;
    let Some(styled) = s.styled.take() else {
        return (
            Outcome::Failed,
            format!("{name}  {from} ---> failed: the restyle produced no script"),
        );
    };
    let mut out_meta = meta;
    if !out_meta.is_object() {
        out_meta = serde_json::json!({});
    }
    out_meta["model"] = serde_json::json!(job.model);
    out_meta["settings"] = serde_json::json!(style::flags_line(&s.params));
    out_meta["filler"] = serde_json::json!(styled.filler);
    out_meta["artifacts"] = serde_json::json!(styled.artifacts);
    // the tag the review list reads: what made this file, what it replaced, and
    // whether a backup or a new file means it can be undone
    out_meta["converted_by"] = serde_json::json!("GoblinScript batch");
    out_meta["converted_from"] = serde_json::json!(from);
    out_meta["backup"] = serde_json::json!(!(job.overwrite && !job.backup));
    // whether the script being replaced was machine-made or hand-made, so the
    // list can show both tags: the converted one and what it started as
    out_meta["converted_from_kind"] = serde_json::json!(match crate::script_kind(&script) {
        crate::ScriptKind::Ai => "ai",
        crate::ScriptKind::Hand => "hand",
        crate::ScriptKind::Converted | crate::ScriptKind::ConvertedNoBackup => {
            crate::converted_base(&script)
        }
        crate::ScriptKind::Unknown => "unknown",
    });
    // a batch's output is machine work again, whatever the editor did to the old file
    if let Some(o) = out_meta.as_object_mut() {
        o.remove("hand_edited");
    }
    let actions = match serde_json::to_value(&styled.actions) {
        Ok(a) => a,
        Err(e) => return (Outcome::Failed, format!("{name}  {from} ---> failed: {e:#}")),
    };
    let mut backup_made: Option<PathBuf> = None;
    let result = stages.time("write", || {
        if job.overwrite && job.backup && script.exists() {
            match keep_backup(&script, stamp, false) {
                Ok(bak) => backup_made = Some(bak),
                Err(e) => {
                    return (
                        Outcome::Failed,
                        format!("{name}  {from} ---> failed to keep a backup: {e}"),
                    );
                }
            }
        }
        match save_script(&dest, &actions, Some(&out_meta)) {
            Ok(()) => {
                let file = dest.file_name().unwrap_or_default().to_string_lossy().to_string();
                if job.overwrite && job.backup {
                    (
                        Outcome::Converted,
                        format!("{name}  {from} ---> {}  (replaced, old kept as .bak)", job.model),
                    )
                } else if job.overwrite {
                    (
                        Outcome::Converted,
                        format!("{name}  {from} ---> {}  (replaced, no backup)", job.model),
                    )
                } else {
                    (
                        Outcome::Converted,
                        format!("{name}  {from} ---> {}  (wrote {file})", job.model),
                    )
                }
            }
            Err(e) => (
                Outcome::Failed,
                format!("{name}  {from} ---> failed to write: {e:#}"),
            ),
        }
    });
    if result.0 == Outcome::Converted {
        stages.written = Some(Written {
            video,
            script: dest,
            created: !job.overwrite,
            backup: backup_made,
        });
    }
    result
}

pub(crate) struct LibState {
    root: String,
    entries: Vec<Entry>,
    /// Where the program keeps its per-video caches (`--cache`, or `cache`
    /// beside the exe). A video's own cache is `<this>/<fingerprint>`. `None`
    /// turns automatic attach off; a folder pasted into the page still works.
    cache_root: Option<PathBuf>,
    /// `--bundle` (or `None` = the embedded one). Loaded lazily: Library mode
    /// must not touch the GPU until the user opts into cached-session restyle.
    bundle_path: Option<PathBuf>,
    bundle: Option<Arc<Bundle>>,
    /// One attached cached session per entry. Attaching is manual and
    /// read-only; nothing here is ever written back to the cache.
    sessions: HashMap<usize, LibSession>,
}

/// A cached session attached to one library entry.
struct LibSession {
    cache_dir: PathBuf,
    meta: CacheMeta,
    /// The normalized copy that belongs to these latents (read-only).
    norm: Option<PathBuf>,
    /// Shot cuts on the video clock, read from `cuts.json` when present.
    cuts_ms: Vec<f64>,
    params: style::Params,
    choice: review::Choice,
    /// Built only after restyle is enabled: a `DraftOut` whose tracks come from
    /// the cached latents' head pass. `None` keeps the session file-backed.
    draft: Option<crate::DraftOut>,
    /// The in-memory restyled script. Never written to disk; Save/Save As are
    /// the only writes and they are explicit.
    styled: Option<crate::Styled>,
    compare_actions: Option<Vec<style::Action>>,
    conf: Vec<f64>,
    restyle: bool,
    warnings: Vec<String>,
    /// Attached by itself, from the local cache folder, rather than picked.
    auto: bool,
}

fn empty_tracks() -> style::Tracks {
    style::Tracks {
        vmarg: Vec::new(),
        level: Vec::new(),
        env: Vec::new(),
        band: None,
        plat: None,
        rev: None,
        period: Vec::new(),
        conf: Vec::new(),
        borrow_level: Vec::new(),
        borrow_w: Vec::new(),
    }
}

fn ensure_bundle(st: &mut LibState) -> Result<Arc<Bundle>> {
    if let Some(b) = &st.bundle {
        return Ok(Arc::clone(b));
    }
    // No console output here: the terminal UI shares this process and owns the screen.
    let path = st.bundle_path.clone();
    let b = Arc::new(crate::load_bundle(path.as_deref())?);
    st.bundle = Some(Arc::clone(&b));
    Ok(b)
}

fn read_cache_meta(dir: &Path) -> Result<CacheMeta> {
    let path = dir.join("meta.json");
    let txt = std::fs::read(&path)
        .with_context(|| format!("could not read {}", path.display()))?;
    serde_json::from_slice(&txt).with_context(|| format!("bad {}", path.display()))
}

/// The cached normalized video: the one `meta.norm` names, else any mp4 in the
/// folder. Read-only; never transcoded.
fn find_norm(dir: &Path, meta: &CacheMeta) -> Option<PathBuf> {
    let named = dir.join(format!("{}.mp4", meta.norm));
    if named.is_file() {
        return Some(named);
    }
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .filter(|p| {
            p.extension()
                .and_then(|x| x.to_str())
                .map(|x| x.eq_ignore_ascii_case("mp4"))
                .unwrap_or(false)
        })
        .collect();
    found.sort();
    found.into_iter().next()
}

fn read_cache_cuts(dir: &Path, warnings: &mut Vec<String>) -> Vec<f64> {
    let path = dir.join("cuts.json");
    let Ok(txt) = std::fs::read_to_string(&path) else {
        warnings.push("cuts.json missing (no shot cuts)".to_string());
        return Vec::new();
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else {
        warnings.push("cuts.json unreadable (no shot cuts)".to_string());
        return Vec::new();
    };
    let mut out: Vec<f64> = v
        .get("cuts")
        .and_then(|c| c.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_f64())
                .filter(|x| x.is_finite() && *x > 0.0)
                .collect()
        })
        .unwrap_or_default();
    out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    out.dedup_by(|a, b| (*a - *b).abs() < 1.0);
    out
}

fn script_actions(e: &Entry) -> (Vec<style::Action>, serde_json::Value) {
    let Some(sp) = &e.script else {
        return (Vec::new(), serde_json::json!({}));
    };
    let Ok(txt) = std::fs::read_to_string(sp) else {
        return (Vec::new(), serde_json::json!({}));
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else {
        return (Vec::new(), serde_json::json!({}));
    };
    let actions = v
        .get("actions")
        .and_then(|a| a.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| {
                    let at = x.get("at")?.as_f64()?;
                    let pos = x.get("pos")?.as_f64()?;
                    Some(style::Action {
                        at: at.round() as i64,
                        pos: pos.round() as i64,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let meta = v.get("metadata").cloned().unwrap_or_else(|| serde_json::json!({}));
    (actions, meta)
}

/// The cache folder the program made for `video`: `<cache root>/<fingerprint>`,
/// the same name `Cache::open` gives it. `None` when there is none on disk.
pub(crate) fn video_cache_dir(cache_root: &Path, video: &Path) -> Option<PathBuf> {
    let dir = cache_root.join(crate::cache::fingerprint(video).ok()?);
    dir.join("meta.json").is_file().then_some(dir)
}

/// Attach this video's own cache, read-only, the first time its page is asked
/// for. Loads no model: restyle stays an explicit opt-in.
fn ensure_auto_session(st: &mut LibState, id: usize) {
    if st.sessions.contains_key(&id) {
        return;
    }
    let Some(e) = st.entries.get(id) else {
        return;
    };
    let Some(root) = st.cache_root.clone() else {
        return;
    };
    if let Some(dir) = video_cache_dir(&root, Path::new(&e.video)) {
        // found by the video's own fingerprint: attached with restyle on, as the
        // page says, and the user can still point to another folder
        if attach_cache(st, id, &dir.display().to_string(), true).is_ok() {
            if let Some(s) = st.sessions.get_mut(&id) {
                s.auto = true;
            }
        }
    }
}

fn attach_cache(st: &mut LibState, id: usize, path: &str, restyle: bool) -> Result<()> {
    anyhow::ensure!(id < st.entries.len(), "entry {id} not found");
    let dir = if path.trim().is_empty() {
        st.sessions
            .get(&id)
            .map(|s| s.cache_dir.clone())
            .context("enter a cache folder first")?
    } else {
        PathBuf::from(path.trim())
    };
    let dir = dir
        .canonicalize()
        .with_context(|| format!("could not open cache folder {}", dir.display()))?;
    anyhow::ensure!(dir.is_dir(), "not a folder: {}", dir.display());
    // A cache root is accepted too: the video's own folder is looked up inside
    // it by the same fingerprint the program names its caches with.
    let dir = if dir.join("meta.json").is_file() {
        dir
    } else {
        let video = PathBuf::from(&st.entries[id].video);
        video_cache_dir(&dir, &video).with_context(|| {
            format!(
                "no cache for {} under {}",
                st.entries[id].name,
                dir.display()
            )
        })?
    };
    let meta = read_cache_meta(&dir)?;
    let mut warnings = Vec::new();
    let lat = dir.join("latents.i8");
    let want = meta
        .rows
        .saturating_mul(meta.dim)
        .saturating_mul(meta.grid)
        .saturating_mul(meta.grid);
    match std::fs::metadata(&lat) {
        Ok(m) if m.len() as usize == want => {}
        Ok(m) => warnings.push(format!(
            "latents.i8 is {} bytes, meta says {} -- restyle needs the full file",
            m.len(),
            want
        )),
        Err(_) => warnings.push("latents.i8 missing: restyle needs it".to_string()),
    }
    let cuts_ms = read_cache_cuts(&dir, &mut warnings);
    let norm = find_norm(&dir, &meta);
    if norm.is_none() {
        warnings.push("no normalized .mp4 in the cache folder".to_string());
    }
    let params = style::Params::default();
    let choice = review::Choice {
        model: "(cached session)".to_string(),
        compare: None,
        spans: Vec::new(),
        cuts_ms: None,
    };
    st.sessions.insert(
        id,
        LibSession {
            cache_dir: dir,
            meta,
            norm,
            cuts_ms,
            params,
            choice,
            draft: None,
            styled: None,
            compare_actions: None,
            conf: Vec::new(),
            restyle: false,
            warnings,
            auto: false,
        },
    );
    if restyle {
        set_restyle(st, id, true)?;
    }
    Ok(())
}

fn set_restyle(st: &mut LibState, id: usize, enabled: bool) -> Result<()> {
    anyhow::ensure!(st.sessions.contains_key(&id), "attach a cache folder first");
    if !enabled {
        let s = st.sessions.get_mut(&id).unwrap();
        s.restyle = false;
        s.styled = None;
        s.compare_actions = None;
        s.conf.clear();
        return Ok(());
    }
    ensure_draft(st, id)?;
    let pack = match &st.bundle {
        Some(b) => b.manifest.pack.clone(),
        None => String::new(),
    };
    let s = st.sessions.get_mut(&id).unwrap();
    if !pack.is_empty() {
        s.choice.model = pack;
    }
    s.restyle = true;
    if let Some(d) = &s.draft {
        s.conf = d.tracks.conf.clone();
    }
    Ok(())
}

/// Build the cached-session draft and run the ONE head pass over the existing
/// latents. No transcode, no crop detection, no encoder, no perception.
fn ensure_draft(st: &mut LibState, id: usize) -> Result<()> {
    if st
        .sessions
        .get(&id)
        .and_then(|s| s.draft.as_ref())
        .is_some()
    {
        return Ok(());
    }
    anyhow::ensure!(id < st.entries.len(), "entry {id} not found");
    let bundle = ensure_bundle(st)?;
    let man = &bundle.manifest;
    let entry_name = st.entries[id].name.clone();
    let src = PathBuf::from(&st.entries[id].video);
    let (cache_dir, meta, cuts, norm, params) = {
        let s = st.sessions.get(&id).context("attach a cache folder first")?;
        (
            s.cache_dir.clone(),
            s.meta.clone(),
            s.cuts_ms.clone(),
            s.norm.clone(),
            s.params.clone(),
        )
    };
    anyhow::ensure!(
        meta.dim == man.dim && meta.grid == man.grid,
        "cache was decoded at dim {} grid {}, this bundle uses dim {} grid {}",
        meta.dim,
        meta.grid,
        man.dim,
        man.grid
    );
    anyhow::ensure!(
        meta.basis_id == man.basis_id && meta.encoder == man.encoder,
        "cache was decoded by {} / basis {}, this bundle is {} / basis {}",
        meta.encoder,
        meta.basis_id,
        man.encoder,
        man.basis_id
    );
    let rows = meta.rows;
    let times: Vec<f64> = (0..rows).map(|i| man.row_ms(i)).collect();
    let shot_edges = boundaries::shot_edges(&cuts, rows, |i| man.row_ms(i));
    let crop = autocrop::read_cached(&cache_dir, man, meta.gamma).map(|p| p.view(man.grid_fps));
    let mut d = crate::DraftOut {
        name: entry_name,
        src,
        cuts_ms: cuts.clone(),
        norm: norm.clone(),
        // Never written: library restyle only produces in-memory actions.
        dst: cache_dir.join("library-restyle.tmp.funscript"),
        tracks: empty_tracks(),
        trunk: String::new(),
        tracks_seed: u64::MAX,
        shelf: HashMap::new(),
        shelf_cuts: cuts,
        shot_edges,
        times,
        cache_dir: cache_dir.clone(),
        dur_ms: meta.span_ms as f64,
        t0_ms: 0.0,
        is_vr: false,
        crop,
        pack: man.pack.clone(),
    };
    let seed = crate::seed_for(&bundle, &params);
    crate::retrack(&mut d, bundle.as_ref(), seed)?;
    let s = st.sessions.get_mut(&id).unwrap();
    s.conf = d.tracks.conf.clone();
    s.draft = Some(d);
    Ok(())
}

/// The review page's `Clip` for an attached cache, so the normal choice/params
/// parsers can validate a restyle message.
fn lib_clip(st: &LibState, id: usize) -> Result<review::Clip> {
    let e = st.entries.get(id).context("entry not found")?;
    let s = st.sessions.get(&id).context("attach a cache folder first")?;
    let (hz, row0) = match &st.bundle {
        Some(b) => (b.manifest.row_hz(), b.manifest.row_ms(0)),
        None => {
            let span = s.meta.span_ms.max(1) as f64;
            (s.meta.rows as f64 * 1000.0 / span, 0.0)
        }
    };
    let models = match &st.bundle {
        Some(b) => b.models().unwrap_or_else(|_| {
            vec![ModelInfo {
                name: s.choice.model.clone(),
                trunk: "library".to_string(),
            }]
        }),
        None => vec![ModelInfo {
            name: s.choice.model.clone(),
            trunk: "library".to_string(),
        }],
    };
    let script = e
        .script
        .as_ref()
        .map(PathBuf::from)
        .unwrap_or_else(|| s.cache_dir.join("library-restyle.funscript"));
    let (video, is_original) = match &s.norm {
        Some(n) if n.exists() => (n.clone(), false),
        _ => (PathBuf::from(&e.video), true),
    };
    Ok(review::Clip {
        name: e.name.clone(),
        script,
        video,
        fallback: None,
        is_original,
        duration_ms: s.meta.span_ms as f64,
        row_hz: hz,
        row0_ms: row0,
        t0_ms: 0.0,
        crop: s.draft.as_ref().and_then(|d| d.crop.clone()),
        model: s.choice.model.clone(),
        models,
        compare: s.cache_dir.join("compare.funscript"),
        cuts_ms: s.cuts_ms.clone(),
    })
}

fn restyled_script_json(s: &LibSession) -> Option<serde_json::Value> {
    let styled = s.styled.as_ref()?;
    Some(serde_json::json!({
        "version": "1.0",
        "inverted": false,
        "range": 100,
        "actions": styled.actions,
        "metadata": {
            "creator": env!("CARGO_PKG_NAME"),
            "tool": "GoblinScript Library",
            "model": s.choice.model,
            "settings": style::flags_line(&s.params),
            "filler": styled.filler,
            "artifacts": styled.artifacts,
        }
    }))
}

/// Run one restyle synchronously from the cached latents. The result stays in
/// memory; only Save/Save As ever write a file.
fn run_restyle(st: &mut LibState, id: usize, body: &str) -> Result<()> {
    ensure_draft(st, id)?;
    let clip = lib_clip(st, id)?;
    let (params, choice) = {
        let s = st.sessions.get(&id).context("attach a cache folder first")?;
        let p = review::params_from_json(body, &s.params)?;
        let c = review::parse_choice(body, &clip, &s.choice)?;
        (p, c)
    };
    let bundle = ensure_bundle(st)?;
    let mut compare_actions: Option<Vec<style::Action>> = None;
    let out = {
        let s = st.sessions.get_mut(&id).unwrap();
        let d = s.draft.as_mut().context("cached session has no draft")?;
        crate::with_cuts(d, bundle.as_ref(), &params, choice.cuts_ms.as_deref(), |d| {
            if let Some(m) = &choice.compare {
                let cb = bundle.select(m)?;
                crate::retrack(d, &cb, crate::seed_for(&cb, &params))?;
                let styled = crate::style_draft(d, &cb.manifest, &params, &[]);
                compare_actions = Some(styled.actions);
            }
            let bb = bundle.select(&choice.model)?;
            crate::retrack(d, &bb, crate::seed_for(&bb, &params))?;
            let (mixed, cap_x, cap_f0, conf, manual_ms, pieces, protect_ms) =
                crate::mixed_tracks(d, bundle.as_ref(), &params, &choice, &bb)?;
            let styled = crate::style_draft_with(
                d, &bb.manifest, &params, &[], &mixed, &cap_x, &cap_f0, &manual_ms, &pieces,
                &protect_ms,
            );
            Ok((styled, conf))
        })?
    };
    let (styled, conf) = out;
    let s = st.sessions.get_mut(&id).unwrap();
    s.params = params;
    s.choice = choice;
    s.conf = conf;
    s.compare_actions = compare_actions;
    s.styled = Some(styled);
    Ok(())
}

fn query_usize(url: &str, key: &str) -> Option<usize> {
    let q = url.split_once('?')?.1;
    for part in q.split('&') {
        let (k, v) = part.split_once('=').unwrap_or((part, ""));
        if k == key {
            return v.parse().ok();
        }
    }
    None
}

fn query_string(url: &str, key: &str) -> Option<String> {
    let q = url.split_once('?')?.1;
    for part in q.split('&') {
        let (k, v) = part.split_once('=').unwrap_or((part, ""));
        if k == key {
            return Some(percent_decode(v));
        }
    }
    None
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(a), Some(b)) = (hex(bytes[i+1]), hex(bytes[i+2])) {
                out.push((a<<4)|b);
                i += 3;
                continue;
            }
        }
        if bytes[i] == b'+' { out.push(b' '); i += 1; continue; }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}
fn hex(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b-b'0'),
        b'a'..=b'f' => Some(b-b'a'+10),
        b'A'..=b'F' => Some(b-b'A'+10),
        _ => None,
    }
}

fn read_body(req: &mut tiny_http::Request) -> String {
    let mut s = String::new();
    let _ = std::io::Read::read_to_string(req.as_reader(), &mut s);
    s
}

fn respond_json(req: tiny_http::Request, body: &serde_json::Value) {
    let mut r = Response::from_string(body.to_string());
    r.add_header(
        Header::from_bytes(&b"Content-Type"[..], &b"application/json; charset=utf-8"[..])
            .unwrap(),
    );
    let _ = req.respond(r);
}

/// The running drafts, one per video: each is a console window running this
/// program on that video.
static DRAFTS: std::sync::Mutex<std::collections::BTreeMap<usize, std::process::Child>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Start create mode on one video in a console window of its own: this same
/// program, run on the video with the cache kept in the local cache folder. The
/// window closes itself when the draft is done, and stays open for a key if it
/// failed, so the reason can be read. A hand-made script is copied once first.
fn start_draft(st: &mut LibState, id: usize) -> Result<()> {
    let entry = st.entries.get(id).context("no such video in this folder")?;
    let video = PathBuf::from(&entry.video);
    let root = st
        .cache_root
        .clone()
        .context("no local cache folder is set, so a draft has nowhere to keep its cache")?;
    let mut runs = DRAFTS.lock().unwrap();
    if let Some(child) = runs.get_mut(&id) {
        if child.try_wait()?.is_none() {
            anyhow::bail!("this video is already being drafted");
        }
    }
    runs.remove(&id);
    if let Some(script) = entry.script.as_ref().map(PathBuf::from) {
        if crate::hand_protected(&script) {
            let bak = hand_backup_path(&script);
            if !bak.exists() {
                if let Some(dir) = bak.parent() {
                    std::fs::create_dir_all(dir)?;
                }
                std::fs::copy(&script, &bak)?;
            }
        }
    }
    let exe = std::env::current_exe()?;
    #[cfg(windows)]
    let mut cmd = {
        use std::os::windows::process::CommandExt;
        let line = format!(
            "\"{}\" \"{}\" --force --keep-cache --no-crop-edit --cache \"{}\" || pause",
            exe.display(),
            video.display(),
            root.display()
        );
        let mut c = std::process::Command::new("cmd");
        // CREATE_NEW_CONSOLE: the draft gets a window of its own
        c.arg("/c").raw_arg(format!("\"{line}\"")).creation_flags(0x0000_0010);
        c
    };
    #[cfg(not(windows))]
    let mut cmd = {
        let mut c = std::process::Command::new(&exe);
        c.arg(&video).args(["--force", "--keep-cache", "--no-crop-edit", "--cache"]).arg(&root);
        c
    };
    runs.insert(id, cmd.spawn().context("could not start the draft")?);
    Ok(())
}

/// Where a draft stands: running, done, or failed.
fn draft_status(id: usize) -> serde_json::Value {
    let mut runs = DRAFTS.lock().unwrap();
    let state = match runs.get_mut(&id) {
        None => return serde_json::json!({ "state": "idle" }),
        Some(child) => match child.try_wait() {
            Ok(None) => "running",
            Ok(Some(st)) if st.success() => "done",
            _ => "failed",
        },
    };
    if state != "running" {
        runs.remove(&id);
    }
    serde_json::json!({ "state": state })
}

/// The system's Save As window, for a path the user names and places: opened
/// at the video's folder with the suggested name. `None` when cancelled.
fn save_dialog(suggest: &Path) -> Option<PathBuf> {
    let dir = suggest.parent().map(|p| p.display().to_string()).unwrap_or_default();
    let name = suggest
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "script.funscript".to_string());
    let script = "Add-Type -AssemblyName System.Windows.Forms; \
        $d = New-Object System.Windows.Forms.SaveFileDialog; \
        $d.Filter = 'Funscript (*.funscript)|*.funscript|All files (*.*)|*.*'; \
        $d.InitialDirectory = $env:GS_DIR; $d.FileName = $env:GS_NAME; \
        if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.FileName }";
    let mut cmd = std::process::Command::new("powershell");
    cmd.args(["-NoProfile", "-STA", "-Command", script])
        .env("GS_DIR", dir)
        .env("GS_NAME", name);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd.output().ok()?;
    let picked = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!picked.is_empty()).then(|| PathBuf::from(picked))
}

/// What the page asks for when it opens a video: a hand-made script is copied
/// once to its backup (the comparison's reference), then any cache is attached.
fn ensure_entry(st: &mut LibState, id: usize) {
    if let Some(script) = st.entries.get(id).and_then(|e| e.script.clone()).map(PathBuf::from) {
        let bak = hand_backup_path(&script);
        if !bak.exists() && crate::hand_protected(&script) {
            if let Some(dir) = bak.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let _ = std::fs::copy(&script, &bak);
        }
    }
    ensure_auto_session(st, id);
}

fn draft_list(video: &Path) -> Vec<serde_json::Value> {
    let Some(stem) = video.file_stem().map(|s| s.to_string_lossy().to_string()) else { return vec![]; };
    let Some(parent) = video.parent() else { return vec![]; };
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(parent) else { return out; };
    for e in rd.flatten() {
        let p = e.path();
        if !p.is_file() { continue; }
        let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("");
        if !ext.eq_ignore_ascii_case("funscript") { continue; }
        let name = p.file_name().unwrap_or_default().to_string_lossy().to_string();
        let low = name.to_ascii_lowercase();
        let stem_low = stem.to_ascii_lowercase();
        let is_match = low == format!("{stem_low}.funscript") || low.starts_with(&format!("{stem_low}."));
        if !is_match { continue; }
        out.push(serde_json::json!({
            "name": name,
            "path": p.display().to_string(),
            "is_primary": low == format!("{stem_low}.funscript"),
        }));
    }
    // the hand-made script as first found, kept once: read-only in the compare
    let bak = hand_backup_path(&video.with_extension("funscript"));
    if bak.is_file() {
        out.push(serde_json::json!({
            "name": "original (hand-made, read-only)",
            "path": bak.display().to_string(),
            "is_primary": false,
            "original": true,
        }));
    }
    out.sort_by(|a,b| a.get("name").and_then(|x|x.as_str()).unwrap_or("").to_lowercase().cmp(&b.get("name").and_then(|x|x.as_str()).unwrap_or("").to_lowercase()));
    out
}

/// Structurally valid presets for a library entry with no bundle loaded yet.
/// The regeneration controls that read these are disabled until opt-in.
fn dummy_presets() -> serde_json::Value {
    serde_json::json!({
        "dwells": {"cautious": 1.0, "normal": 0.5, "eager": 0.2},
        "stillness": {"low": 0.15, "normal": 0.35, "high": 0.6},
        "depth": {
            "subtle": {"depth_dose": 0.35, "depth_window": 10},
            "even":   {"depth_dose": 0.60, "depth_window": 10},
            "locked": {"depth_dose": 0.85, "depth_window": 10}
        },
        "filler": {
            "subtle": {"filler_gap_s": 2.0, "filler_rate": 40.0, "filler_amp": 15.0, "filler_pattern":"wave"},
            "steady": {"filler_gap_s": 1.0, "filler_rate": 50.0, "filler_amp": 18.0, "filler_pattern":"wave"},
            "bursts": {"filler_gap_s": 1.0, "filler_rate": 60.0, "filler_amp": 20.0, "filler_pattern":"wave"}
        },
        "intensity": {
            "min": style::INTENSITY_MIN,
            "base": style::INTENSITY_MAX,
            "tiers": [style::INTENSITY_UNLOCKED_MAX, style::INTENSITY_UNLOCKED_100],
        },
    })
}

fn library_state_json(st: &LibState, id: usize) -> Result<serde_json::Value> {
    let e = st.entries.get(id).context("entry not found")?;
    let video = PathBuf::from(&e.video);
    let session = st.sessions.get(&id);
    let (disk_actions, disk_meta) = script_actions(e);
    let (actions, metadata) = match session.and_then(|s| s.styled.as_ref()) {
        Some(s) => (
            s.actions.clone(),
            serde_json::json!({
                "creator": env!("CARGO_PKG_NAME"),
                "tool": "GoblinScript Library",
                "model": session.map(|x| x.choice.model.clone()).unwrap_or_default(),
                "filler": s.filler,
                "artifacts": s.artifacts,
            }),
        ),
        None => (disk_actions, disk_meta),
    };
    let max_at = actions.iter().map(|a| a.at as f64).fold(0.0f64, f64::max);
    let duration_ms = session
        .map(|s| s.meta.span_ms as f64)
        .filter(|d| *d > 0.0)
        .or_else(|| ffprobe_duration_ms(&video))
        .unwrap_or(max_at);
    let drafts = draft_list(&video);

    let model_name = session
        .map(|s| s.choice.model.clone())
        .unwrap_or_else(|| "(library file)".to_string());
    let models = match &st.bundle {
        Some(b) => b.models().unwrap_or_else(|_| {
            vec![ModelInfo {
                name: model_name.clone(),
                trunk: "library".to_string(),
            }]
        }),
        None => vec![ModelInfo {
            name: model_name.clone(),
            trunk: "library".to_string(),
        }],
    };
    let (params, defaults, flags) = match session {
        Some(s) => (
            review::params_json(&s.params),
            review::params_json(&s.params),
            style::flags_line(&s.params),
        ),
        None => {
            // The real defaults, so every menu seeds on a value it offers.
            let dummy = review::params_json(&style::Params::default());
            (
                dummy.clone(),
                dummy,
                "library mode: existing script (no inference)".to_string(),
            )
        }
    };
    let cuts_ms = session.map(|s| s.cuts_ms.clone()).unwrap_or_default();
    let cuts_cur = session.and_then(|s| s.choice.cuts_ms.clone());
    let spans = session.map(|s| s.choice.spans.clone()).unwrap_or_default();
    let crop = session
        .and_then(|s| s.draft.as_ref())
        .and_then(|d| d.crop.clone());
    let restyle = session.map(|s| s.restyle).unwrap_or(false);
    let cache_dir = session.map(|s| s.cache_dir.display().to_string());
    let cache_status = session
        .map(|s| {
            let mut parts = vec![if s.auto {
                format!("loaded: found this video's cache in the local cache folder ({} rows), restyle on -- pick another folder to use a different one", s.meta.rows)
            } else {
                format!("cached session: {} rows", s.meta.rows)
            }];
            parts.push(if s.restyle {
                "restyle on (cached-latents head pass)".to_string()
            } else {
                "read-only (restyle off)".to_string()
            });
            parts.extend(s.warnings.iter().cloned());
            parts.join(" | ")
        })
        .unwrap_or_else(|| {
            if e.script.is_none() {
                "no script and no cache for this video -- Draft builds one from the video, or attach a cache folder".to_string()
            } else {
                "no cache for this video in the local cache folder -- editing the file only; attach a cache folder, or Draft, to restyle".to_string()
            }
        });
    let hand_backup = e.script.as_ref().map(|s| hand_backup_path(Path::new(s)));
    let backup_present = hand_backup.as_ref().is_some_and(|p| p.is_file());
    let warnings = session.map(|s| s.warnings.clone()).unwrap_or_default();

    let presets = match &st.bundle {
        Some(b) => review::presets_json(review::Presets {
            dwell_ramp: b.manifest.plat_soft[0],
            still_eps: b.manifest.still_eps,
        }),
        None => dummy_presets(),
    };

    let clip = serde_json::json!({
        "name": e.name,
        "model": model_name,
        "compare": session.and_then(|s| s.choice.compare.clone()),
        "spans": spans,
        "cuts_ms": cuts_ms,
        "cuts_cur": cuts_cur,
        "models": models,
        "actions": actions.len(),
        "styling": false,
        "duration_ms": duration_ms,
        "video": format!("/video/0?id={id}"),
        "fallback": null,
        "original": true,
        "t0_ms": 0.0,
        "crop": crop,
        "params": params,
        "defaults": defaults,
        "flags": flags,
    });

    let mut root = serde_json::Map::new();
    root.insert("boot".into(), serde_json::json!("library"));
    root.insert("mode".into(), serde_json::json!("library"));
    root.insert("root".into(), serde_json::json!(st.root));
    root.insert("entry_id".into(), serde_json::json!(id));
    root.insert("entry_name".into(), serde_json::json!(e.name));
    root.insert("entry_rel".into(), serde_json::json!(e.rel));
    root.insert("script_path".into(), serde_json::json!(e.script));
    root.insert("has_prev".into(), serde_json::json!(id > 0));
    root.insert("has_next".into(), serde_json::json!(id + 1 < st.entries.len()));
    root.insert("entry_count".into(), serde_json::json!(st.entries.len()));
    root.insert("fills".into(), serde_json::json!([]));
    root.insert("presets".into(), presets);
    root.insert("theme".into(), crate::theme::css_vars());
    root.insert("error".into(), serde_json::Value::Null);
    root.insert("clips".into(), serde_json::Value::Array(vec![clip]));
    root.insert("drafts".into(), serde_json::Value::Array(drafts));
    root.insert(
        "hand_backup".into(),
        serde_json::json!(hand_backup.as_ref().map(|p| p.display().to_string())),
    );
    root.insert("hand_backup_present".into(), serde_json::json!(backup_present));
    root.insert("entry_video".into(), serde_json::json!(e.video));
    root.insert("library_actions".into(), serde_json::to_value(&actions)?);
    root.insert("library_metadata".into(), metadata);
    root.insert("cache_dir".into(), serde_json::json!(cache_dir));
    root.insert("cache_status".into(), serde_json::json!(cache_status));
    root.insert("restyle".into(), serde_json::json!(restyle));
    root.insert("cache_warnings".into(), serde_json::json!(warnings));
    root.insert(
        "bundle".into(),
        serde_json::json!(st
            .bundle_path
            .as_ref()
            .map(|p| p.display().to_string())),
    );
    Ok(serde_json::Value::Object(root))
}

fn ffprobe_duration_ms(video: &Path) -> Option<f64> {
    // Best-effort only. No transcoding. If ffprobe missing, UI falls back to video duration.
    let out = std::process::Command::new("ffprobe")
        .args(["-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1"])
        .arg(video)
        .output().ok()?;
    if !out.status.success() { return None; }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let sec: f64 = s.parse().ok()?;
    Some(sec * 1000.0)
}

fn save_script(path: &Path, actions: &serde_json::Value, metadata: Option<&serde_json::Value>) -> Result<()> {
    let Some(arr) = actions.as_array() else { anyhow::bail!("actions must be an array"); };
    let mut meta_val: serde_json::Value = metadata.cloned().unwrap_or(serde_json::Value::Null);
    if meta_val.is_null() {
        if let Ok(existing) = std::fs::read_to_string(path) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&existing) {
                meta_val = v.get("metadata").cloned().unwrap_or(serde_json::Value::Null);
            }
        }
    }
    let mut root = serde_json::json!({
        "version": "1.0",
        "inverted": false,
        "range": 100,
        "actions": arr,
    });
    if !meta_val.is_null() {
        root["metadata"] = meta_val;
    } else {
        root["metadata"] = serde_json::json!({
            "creator": env!("CARGO_PKG_NAME"),
            "description": "Edited in GoblinScript library mode"
        });
    }
    if let Some(m) = root.get_mut("metadata").and_then(|m| m.as_object_mut()) {
        m.entry("creator".to_string()).or_insert(serde_json::Value::String(env!("CARGO_PKG_NAME").to_string()));
        m.entry("tool".to_string()).or_insert(serde_json::Value::String("GoblinScript Library".to_string()));
    }
    let txt = serde_json::to_string_pretty(&root)?;
    let tmp = path.with_extension("funscript.tmp");
    std::fs::write(&tmp, txt).with_context(|| format!("could not write {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("could not replace {}", path.display()))?;
    Ok(())
}


/// The file the page streams for a video. The original, when a browser can play
/// it as it is. Otherwise, when its video stream is H.264 (the codec every
/// browser plays), its streams copied into an MP4 -- no re-encode, so it takes
/// seconds, and the full-quality picture stays. The copy is kept in the
/// `playback` folder of the cache root, and remembered for the session.
fn browser_video(video: &Path, cache_root: Option<&Path>) -> PathBuf {
    static MADE: std::sync::Mutex<Option<std::collections::BTreeMap<PathBuf, PathBuf>>> =
        std::sync::Mutex::new(None);
    if crate::ffmpeg::browser_playable(video) {
        return video.to_path_buf();
    }
    let Some(root) = cache_root else {
        return video.to_path_buf();
    };
    let mut made = MADE.lock().unwrap();
    let made = made.get_or_insert_with(Default::default);
    if let Some(p) = made.get(video) {
        return p.clone();
    }
    let out = match remux_for_browser(video, root) {
        Some(p) => p,
        None => video.to_path_buf(),
    };
    made.insert(video.to_path_buf(), out.clone());
    out
}

fn remux_for_browser(video: &Path, root: &Path) -> Option<PathBuf> {
    let codec = std::process::Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0"])
        .arg(video)
        .output()
        .ok()?;
    if String::from_utf8_lossy(&codec.stdout).trim() != "h264" {
        return None;
    }
    let fp = crate::cache::fingerprint(video).ok()?;
    let dir = root.join("playback");
    let out = dir.join(format!("{fp}.mp4"));
    if out.is_file() {
        return Some(out);
    }
    std::fs::create_dir_all(&dir).ok()?;
    let tmp = dir.join(format!("{fp}.part.mp4"));
    let remux = |audio: &[&str]| {
        std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-i"])
            .arg(video)
            .args(["-map", "0:v:0", "-map", "0:a:0?", "-c:v", "copy"])
            .args(audio)
            .args(["-movflags", "+faststart"])
            .arg(&tmp)
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    };
    if (remux(&["-c:a", "copy"]) || remux(&["-c:a", "aac"])) && std::fs::rename(&tmp, &out).is_ok() {
        return Some(out);
    }
    let _ = std::fs::remove_file(&tmp);
    None
}

fn serve_file(req: tiny_http::Request, path: &Path) {
    let Ok(mut f) = std::fs::File::open(path) else {
        let _ = req.respond(Response::from_string("not found").with_status_code(StatusCode(404)));
        return;
    };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let ctype = content_type(path);
    // simple range support for video seeking
    let range = req
        .headers()
        .iter()
        .find(|h| h.field.equiv("Range"))
        .and_then(|h| h.value.as_str().strip_prefix("bytes="))
        .map(|s| s.to_string());
    if let Some(r) = range {
        if let Some((start, end)) = parse_range(&r, len) {
            use std::io::{Read, Seek, SeekFrom};
            if f.seek(SeekFrom::Start(start)).is_ok() {
                let to_read = end.saturating_sub(start) + 1;
                let mut buf = vec![0u8; to_read as usize];
                if f.read_exact(&mut buf).is_ok() {
                    let mut resp = Response::from_data(buf).with_status_code(StatusCode(206));
                    resp.add_header(Header::from_bytes(&b"Content-Type"[..], ctype.as_bytes()).unwrap());
                    resp.add_header(Header::from_bytes(&b"Accept-Ranges"[..], &b"bytes"[..]).unwrap());
                    resp.add_header(Header::from_bytes(&b"Content-Range"[..], format!("bytes {start}-{end}/{len}").as_bytes()).unwrap());
                    resp.add_header(Header::from_bytes(&b"Content-Length"[..], to_read.to_string().as_bytes()).unwrap());
                    let _ = req.respond(resp);
                    return;
                }
            }
        }
    }
    let mut resp = Response::from_file(f);
    resp.add_header(Header::from_bytes(&b"Content-Type"[..], ctype.as_bytes()).unwrap());
    resp.add_header(Header::from_bytes(&b"Accept-Ranges"[..], &b"bytes"[..]).unwrap());
    resp.add_header(Header::from_bytes(&b"Content-Length"[..], len.to_string().as_bytes()).unwrap());
    let _ = req.respond(resp);
}

fn parse_range(r: &str, len: u64) -> Option<(u64, u64)> {
    let (a, b) = r.split_once('-')?;
    if a.is_empty() {
        let suffix: u64 = b.parse().ok()?;
        if suffix == 0 || len == 0 { return None; }
        let start = len.saturating_sub(suffix);
        return Some((start, len - 1));
    }
    let start: u64 = a.parse().ok()?;
    let end: u64 = if b.is_empty() {
        len.saturating_sub(1)
    } else {
        b.parse::<u64>().ok()?.min(len.saturating_sub(1))
    };
    if start > end || start >= len { return None; }
    Some((start, end))
}

fn content_type(path: &Path) -> String {
    match path.extension().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase().as_str() {
        "mp4" | "m4v" => "video/mp4".into(),
        "webm" => "video/webm".into(),
        "mkv" => "video/x-matroska".into(),
        "mov" => "video/quicktime".into(),
        "avi" => "video/x-msvideo".into(),
        "json" | "funscript" => "application/json; charset=utf-8".into(),
        _ => "application/octet-stream".into(),
    }
}

fn page_html() -> String {
    r#"<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GoblinScript Library</title>
<style>
:root{--bg:#0e130c;--panel:#151d14;--edge:#4c6144;--hi:#8bc34a;--hi2:#b6e07a;--ink:#f4f9f0;--muted:#b7c7ab;--bad:#ef5350;--ok:#8bc34a}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.4 ui-monospace,Consolas,monospace}
.bar{display:flex;gap:10px;align-items:center;padding:10px 14px;background:var(--panel);border-bottom:2px solid var(--edge);position:sticky;top:0}
.bar h1{font-size:14px;margin:0;color:var(--hi2);letter-spacing:.05em;text-transform:uppercase}
.bar .meta{color:var(--muted);font-size:12px}
.wrap{padding:14px;max-width:1400px;margin:0 auto}
.controls{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px}
input,select{background:#0b100a;color:var(--ink);border:1px solid var(--edge);padding:8px 10px;font:inherit}
input{min-width:280px;flex:1}
table{width:100%;border-collapse:collapse;background:var(--panel);border:1px solid var(--edge)}
th,td{padding:8px 10px;border-bottom:1px solid #263122;text-align:left;vertical-align:middle}
th{color:var(--hi2);cursor:pointer;user-select:none;position:sticky;top:52px;background:#182017}
tr:hover{background:#1a2419}
.badge{display:inline-block;padding:2px 8px;border:1px solid var(--edge);font-size:11px}
.yes{color:var(--ok);border-color:#47613d}.no{color:#e6b0ac;border-color:#6a3a38}
a{color:var(--hi2)} .path{color:var(--muted);font-size:12px}
.count{margin:8px 0;color:var(--muted);font-size:12px}
.empty{padding:24px;color:var(--muted)}
.note{margin:10px 0 0;color:var(--muted);font-size:12px}
</style></head>
<body>
<div class="bar"><h1>GoblinScript Library</h1><div class="meta" id="root"></div></div>
<div class="wrap">
  <div class="controls">
    <input id="q" placeholder="Search filename or path..." />
    <select id="sort">
      <option value="name">Sort: name</option>
      <option value="rel">Sort: path</option>
      <option value="has_script">Sort: has script</option>
      <option value="modified_unix">Sort: modified</option>
    </select>
    <select id="dir"><option value="asc">Ascending</option><option value="desc">Descending</option></select>
    <select id="filter">
      <option value="all">All videos</option>
      <option value="yes">Has script</option>
      <option value="no">Missing script</option>
    </select>
  </div>
  <div class="count" id="count"></div>
  <table>
    <thead><tr>
      <th data-k="name">Video</th><th data-k="rel">Path</th><th data-k="has_script">Script</th><th>Open</th>
    </tr></thead>
    <tbody id="rows"></tbody>
  </table>
  <div class="note">Library mode (stage 1): browse and open existing video/script pairs. No transcoding, no crop detection, no inference, no automatic generation.</div>
</div>
<script>
let data={root:'',entries:[]};
const q=document.getElementById('q'), sort=document.getElementById('sort'), dir=document.getElementById('dir'), filter=document.getElementById('filter');
async function load(){
  const r=await fetch('/api/list'); data=await r.json();
  document.getElementById('root').textContent=data.root;
  render();
}
function render(){
  const term=q.value.trim().toLowerCase();
  let rows=data.entries.filter(e=>{
    if(filter.value==='yes' && !e.has_script) return false;
    if(filter.value==='no' && e.has_script) return false;
    if(!term) return true;
    return e.name.toLowerCase().includes(term) || e.rel.toLowerCase().includes(term);
  });
  const k=sort.value, d=dir.value==='asc'?1:-1;
  rows.sort((a,b)=>{
    let av=a[k], bv=b[k];
    if(typeof av==='string') return d*av.toLowerCase().localeCompare(bv.toLowerCase());
    return d*((av||0)-(bv||0));
  });
  document.getElementById('count').textContent=`${rows.length} shown / ${data.entries.length} total / ${data.entries.filter(e=>e.has_script).length} with scripts`;
  const tb=document.getElementById('rows'); tb.innerHTML='';
  for(const e of rows){
    const tr=document.createElement('tr');
    const script=e.has_script?`<span class="badge yes">script found</span>`:`<span class="badge no">no script</span>`;
    const openVideo=`<a href="/api/video?id=${e.id}" target="_blank">video</a>`;
    const openScript=e.has_script?` | <a href="/api/script?id=${e.id}" target="_blank">script</a>`:'';
    const edit=e.has_script?` | <a href="/edit?id=${e.id}" target="_blank">open in editor</a>`:'';
    tr.innerHTML=`<td>${esc(e.name)}</td><td class="path">${esc(e.rel)}</td><td>${script}</td><td>${openVideo}${openScript}${edit}</td>`;
    tb.appendChild(tr);
  }
  if(!rows.length){ tb.innerHTML='<tr><td colspan="4" class="empty">No matching videos.</td></tr>'; }
}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
q.addEventListener('input',render); sort.addEventListener('change',render); dir.addEventListener('change',render); filter.addEventListener('change',render);
document.querySelectorAll('th[data-k]').forEach(th=>th.addEventListener('click',()=>{ if(sort.value===th.dataset.k){dir.value=dir.value==='asc'?'desc':'asc';} else {sort.value=th.dataset.k; dir.value='asc';} render(); }));
load();
</script></body></html>"#.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn touch(p: &Path) {
        if let Some(parent) = p.parent() { fs::create_dir_all(parent).unwrap(); }
        fs::write(p, b"").unwrap();
    }

    #[test]
    fn scan_finds_videos_in_selected_folder_only_and_pairs_scripts() {
        let root = std::env::temp_dir().join(format!("gs_lib_scan_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        touch(&root.join("a.mp4"));
        touch(&root.join("a.funscript"));
        touch(&root.join("sub/b.mkv")); // should be ignored (non-recursive)
        touch(&root.join("sub/c.webm"));
        touch(&root.join("sub/c.model.funscript"));
        touch(&root.join("sub/ignore.txt"));

        let entries = scan(&root).unwrap();
        let names: Vec<String> = entries.iter().map(|e| e.rel.clone()).collect();
        assert!(names.iter().any(|n| n.ends_with("a.mp4")));
        assert!(!names.iter().any(|n| n.ends_with("b.mkv")));
        assert!(!names.iter().any(|n| n.ends_with("c.webm")));
        assert_eq!(entries.len(), 1);
        let a = entries.iter().find(|e| e.name == "a.mp4").unwrap();
        assert!(a.has_script);

        let _ = fs::remove_dir_all(&root);
    }

    /// Undo puts a batch back: a new file goes, a replaced funscript comes back
    /// from its backup, and a converted script carries the tag the list shows.
    #[test]
    fn undo_restores_what_a_batch_did() {
        let root = std::env::temp_dir().join(format!("gs_undo_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let original = r#"{"actions":[],"metadata":{"model":"v0.5.1"}}"#;
        let converted = r#"{"actions":[],"metadata":{"model":"target","converted_by":"GoblinScript batch","backup":true}}"#;
        let replaced = root.join("a.funscript");
        let bak = root.join("a.funscript.bak");
        fs::write(&replaced, converted).unwrap();
        fs::write(&bak, original).unwrap();
        let created = root.join("b.target.funscript");
        fs::write(&created, converted).unwrap();
        assert!(matches!(crate::script_kind(&replaced), crate::ScriptKind::Converted));
        let manifest = root.join("m.json");
        let doc = serde_json::json!({
            "model": "target",
            "entries": [
                { "video": "a.mp4", "script": replaced.display().to_string(), "created": false, "backup": bak.display().to_string() },
                { "video": "b.mp4", "script": created.display().to_string(), "created": true, "backup": null },
            ]
        });
        fs::write(&manifest, doc.to_string()).unwrap();
        undo_batch(&manifest).unwrap();
        assert!(!created.exists(), "the new file was not removed");
        assert_eq!(fs::read_to_string(&replaced).unwrap(), original, "the original was not restored");
        assert!(bak.exists(), "the backup stays in its folder");
        let _ = fs::remove_dir_all(&root);
    }

    /// A stop asked before the run starts nothing: the batch says so and ends.
    #[test]
    fn a_stop_starts_no_video() {
        let root = std::env::temp_dir().join(format!("gs_stop_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        touch(&root.join("a.mp4"));
        fs::write(root.join("a.funscript"), r#"{"actions":[],"metadata":{"model":"v"}}"#).unwrap();
        let state = Arc::new(std::sync::Mutex::new(LibState {
            root: root.display().to_string(),
            entries: scan(&root).unwrap(),
            bundle_path: None,
            bundle: None,
            sessions: HashMap::new(),
            cache_root: None,
        }));
        let job = BatchJob {
            ids: vec![0],
            model: "other".to_string(),
            overwrite: false,
            backup: true,
        };
        let stop = std::sync::atomic::AtomicBool::new(true);
        let mut lines: Vec<String> = Vec::new();
        run_batch(&state, &job, &stop, &mut |_s, l| lines.push(l));
        assert!(lines[0].starts_with("stopped at your request -- 0 of 1 done"), "{lines:?}");
        assert!(!root.join("a.other.funscript").exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn only_the_newest_batch_reports_are_kept() {
        let dir = std::env::temp_dir().join(format!("gs_prune_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for stamp in 1..=22u64 {
            touch(&dir.join(format!("goblinscript-batch-{stamp}.csv")));
            touch(&dir.join(format!("goblinscript-batch-{stamp}.manifest.json")));
        }
        touch(&dir.join("goblinscript-batch.log"));
        assert_eq!(prune_reports(&dir, REPORTS_KEPT), 2);
        assert!(!dir.join("goblinscript-batch-2.csv").exists());
        assert!(!dir.join("goblinscript-batch-2.manifest.json").exists());
        assert!(dir.join("goblinscript-batch-3.csv").exists());
        assert!(dir.join("goblinscript-batch-22.manifest.json").exists());
        assert!(dir.join("goblinscript-batch.log").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_hand_edited_or_unstamped_script_is_protected() {
        let root = std::env::temp_dir().join(format!("gs_protect_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let ai = root.join("ai.funscript");
        fs::write(&ai, r#"{"metadata":{"model":"x","tags":["ai-generated"]},"actions":[{"at":0,"pos":50}]}"#).unwrap();
        let edited = root.join("edited.funscript");
        fs::write(&edited, r#"{"metadata":{"model":"x","tags":["ai-generated"],"hand_edited":true},"actions":[{"at":0,"pos":50}]}"#).unwrap();
        let hand = root.join("hand.funscript");
        fs::write(&hand, r#"{"actions":[{"at":0,"pos":50}]}"#).unwrap();
        assert!(!crate::hand_protected(&ai));
        assert!(crate::hand_protected(&edited));
        assert!(crate::hand_protected(&hand));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn an_identical_script_is_backed_up_once() {
        let root = std::env::temp_dir().join(format!("gs_dedupe_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let script = root.join("clip.funscript");
        fs::write(&script, "one").unwrap();
        let first = keep_backup(&script, 1000, false).unwrap();
        let again = keep_backup(&script, 2000, false).unwrap();
        assert_eq!(first, again, "the same bytes were written twice");
        fs::write(&script, "two").unwrap();
        let changed = keep_backup(&script, 3000, false).unwrap();
        assert_ne!(first, changed, "changed bytes must keep their own backup");
        assert_eq!(fs::read_dir(root.join("goblinscript-backups")).unwrap().count(), 2);
        let _ = fs::remove_dir_all(&root);
    }

    /// Each replace keeps its own backup, in a folder beside the video, named
    /// with its batch's time, so backups of several batches never collide.
    #[test]
    fn backups_are_kept_per_batch_in_their_own_folder() {
        let root = std::env::temp_dir().join(format!("gs_bak_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let script = root.join("clip.funscript");
        touch(&script);
        let first = backup_path(&script, 1000);
        assert!(first.ends_with("goblinscript-backups/clip.funscript.1000.bak"), "{}", first.display());
        touch(&first);
        let second = backup_path(&script, 1000);
        assert!(second.ends_with("goblinscript-backups/clip.funscript.1000-2.bak"), "{}", second.display());
        assert!(backup_path(&script, 2000).ends_with("goblinscript-backups/clip.funscript.2000.bak"));
        let _ = fs::remove_dir_all(&root);
    }
    /// A batch names every video it skips and leaves their files alone: no
    /// script, already on the chosen model, and no cache to convert from.
    #[test]
    fn batch_names_each_skip_and_writes_nothing_for_it() {
        let root = std::env::temp_dir().join(format!("gs_lib_batch_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        touch(&root.join("a.mp4"));
        fs::write(
            root.join("a.funscript"),
            r#"{"version":"1.0","actions":[{"at":0,"pos":0}],"metadata":{"model":"target-model"}}"#,
        )
        .unwrap();
        touch(&root.join("b.mp4"));
        touch(&root.join("c.mp4"));
        fs::write(
            root.join("c.funscript"),
            r#"{"version":"1.0","actions":[{"at":0,"pos":0}],"metadata":{"model":"v0.5.1"}}"#,
        )
        .unwrap();
        let entries = scan(&root).unwrap();
        let before = fs::read(root.join("a.funscript")).unwrap();
        let state = Arc::new(std::sync::Mutex::new(LibState {
            root: root.display().to_string(),
            entries,
            bundle_path: None,
            bundle: None,
            sessions: HashMap::new(),
            cache_root: None,
        }));
        let job = BatchJob {
            ids: vec![0, 1, 2],
            model: "target-model".to_string(),
            overwrite: false,
            backup: true,
        };
        let mut lines: Vec<String> = Vec::new();
        run_batch(&state, &job, &std::sync::atomic::AtomicBool::new(false), &mut |_s, l| lines.push(l));
        assert_eq!(lines.len(), 5, "{lines:#?}");
        assert!(lines[3].starts_with("summary:") && lines[3].contains("2 skipped"), "{}", lines[3]);
        assert!(lines[0].starts_with("a.mp4") && lines[0].contains("no changes made"), "{}", lines[0]);
        assert!(lines[1].starts_with("b.mp4") && lines[1].contains("no script"), "{}", lines[1]);
        assert!(lines[2].starts_with("c.mp4") && lines[2].contains("no cache"), "{}", lines[2]);
        assert_eq!(fs::read(root.join("a.funscript")).unwrap(), before);
        assert!(!root.join("c.target-model.funscript").exists());
        let _ = fs::remove_dir_all(&root);
    }

    /// The batch on a copied folder with the real bundle and cache root:
    /// `GS_BATCH_SRC`, `GS_BATCH_CACHE`, `GS_BATCH_BUNDLE`, `GS_BATCH_MODEL`.
    /// Prints one line per video, as the terminal would show it.
    #[test]
    #[ignore]
    fn batch_real_folder_copy() {
        let src = PathBuf::from(std::env::var("GS_BATCH_SRC").unwrap());
        let cache = PathBuf::from(std::env::var("GS_BATCH_CACHE").unwrap());
        let bundle = PathBuf::from(std::env::var("GS_BATCH_BUNDLE").unwrap());
        let model = std::env::var("GS_BATCH_MODEL").unwrap();
        let entries = scan(&src).unwrap();
        let ids: Vec<usize> = (0..entries.len()).collect();
        let state = Arc::new(std::sync::Mutex::new(LibState {
            root: src.display().to_string(),
            entries,
            bundle_path: Some(bundle),
            bundle: None,
            sessions: HashMap::new(),
            cache_root: Some(cache),
        }));
        let job = BatchJob {
            ids,
            model,
            overwrite: false,
            backup: true,
        };
        run_batch(&state, &job, &std::sync::atomic::AtomicBool::new(false), &mut |_s, l| println!("LINE {l}"));
    }

    /// The dry run costs a video from its cache's length and the batch log's own
    /// timings, and writes nothing: one minute of video that took ten seconds
    /// to read is an estimate of ten seconds for the next one-minute video.
    #[test]
    fn dry_run_estimates_from_the_log_and_writes_nothing() {
        let base = std::env::temp_dir().join(format!("gs_dry_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let root = base.join("videos");
        let cache_root = base.join("cache");
        fs::create_dir_all(&root).unwrap();
        touch(&root.join("a.mp4"));
        fs::write(root.join("a.funscript"), r#"{"actions":[],"metadata":{"model":"v"}}"#).unwrap();
        let fp = crate::cache::fingerprint(&root.join("a.mp4")).unwrap();
        let cache_dir = cache_root.join(&fp);
        fs::create_dir_all(&cache_dir).unwrap();
        fs::write(
            cache_dir.join("meta.json"),
            r#"{"rows":10,"dim":64,"grid":24,"basis_id":"b","encoder":"e","crop":null,"norm":"n","gamma":1.0,"decode_rev":1,"span_ms":60000}"#,
        )
        .unwrap();
        let log = base.join("batch.log");
        fs::write(
            &log,
            "a.mp4  v ---> w  (wrote x)  took 0:10, video 1:00  [lookup 0.0s, cache+head 10.0s, total 10.0s]\n",
        )
        .unwrap();
        let state = Arc::new(std::sync::Mutex::new(LibState {
            root: root.display().to_string(),
            entries: scan(&root).unwrap(),
            bundle_path: None,
            bundle: None,
            sessions: HashMap::new(),
            cache_root: Some(cache_root.clone()),
        }));
        let job = BatchJob {
            ids: vec![0],
            model: "target".to_string(),
            overwrite: false,
            backup: true,
        };
        let dry = dry_run(&state, &job, &log);
        assert!(dry.summary.starts_with("1 would convert, 0 skipped -- estimated 0:10"), "{}", dry.summary);
        assert!(dry.summary.contains("from the 1 videos timed"), "{}", dry.summary);
        assert!(dry.lines[0].contains("would convert, about 0:10"), "{:?}", dry.lines);
        assert!(!root.join("a.target.funscript").exists());
        let _ = fs::remove_dir_all(&base);
    }

    /// --diagnose runs on a folder and reports without writing anything.
    #[test]
    fn diagnose_reports_a_folder_without_writing() {
        let root = std::env::temp_dir().join(format!("gs_diag_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        touch(&root.join("a.mp4"));
        fs::write(root.join("a.funscript"), r#"{"actions":[],"metadata":{"model":"v0.5.1"}}"#).unwrap();
        let cache = root.join("cache");
        diagnose(&root, &cache).unwrap();
        assert!(!cache.exists(), "diagnose must not create a cache folder");
        let _ = fs::remove_dir_all(&root);
    }

    /// The real conversion, on a copy: `GS_BATCH_SRC` is a folder with one video
    /// and its script, `GS_BATCH_CACHE` the cache root, `GS_BATCH_BUNDLE` the bundle.
    /// Run by hand with `cargo test -- --ignored batch_converts`.
    #[test]
    #[ignore]
    fn batch_converts_a_copy_with_the_real_bundle() {
        let src = PathBuf::from(std::env::var("GS_BATCH_SRC").unwrap());
        let cache = PathBuf::from(std::env::var("GS_BATCH_CACHE").unwrap());
        let bundle = PathBuf::from(std::env::var("GS_BATCH_BUNDLE").unwrap());
        let root = std::env::temp_dir().join(format!("gs_batch_real_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        for f in fs::read_dir(&src).unwrap().flatten() {
            if f.path().is_file() {
                fs::copy(f.path(), root.join(f.file_name())).unwrap();
            }
        }
        let entries = scan(&root).unwrap();
        let state = Arc::new(std::sync::Mutex::new(LibState {
            root: root.display().to_string(),
            entries,
            bundle_path: Some(bundle),
            bundle: None,
            sessions: HashMap::new(),
            cache_root: Some(cache),
        }));
        let models = batch_models(&state).unwrap();
        assert!(models.iter().any(|m| m == "anime-v1"), "{models:?}");
        let job = BatchJob {
            ids: vec![0],
            model: "anime-v1".to_string(),
            overwrite: false,
            backup: true,
        };
        let mut lines: Vec<String> = Vec::new();
        run_batch(&state, &job, &std::sync::atomic::AtomicBool::new(false), &mut |_s, l| lines.push(l));
        println!("{lines:#?}");
        let out = root.join("British.anime-v1.funscript");
        assert!(out.is_file(), "no output: {lines:?}");
        let v: serde_json::Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
        assert_eq!(v["metadata"]["model"], serde_json::json!("anime-v1"));
        assert!(v["actions"].as_array().map(|a| a.len()).unwrap_or(0) > 10);
        let original: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("British.funscript")).unwrap()).unwrap();
        assert_eq!(original["metadata"]["model"], serde_json::json!("v0.5.1"), "original changed");
    }

    /// A video finds its own cache by its fingerprint, with no path typed in.
    #[test]
    fn a_video_finds_its_own_cache_by_fingerprint() {
        let sample = Path::new(env!("CARGO_MANIFEST_DIR")).join("Compare files video removed");
        let video = sample.join("Lilmochi.mp4");
        if !video.is_file() || !sample.join("627a0be87e36b399").join("meta.json").is_file() {
            return;
        }
        let found = video_cache_dir(&sample, &video).expect("no cache found for Lilmochi");
        assert!(found.ends_with("627a0be87e36b399"), "found {}", found.display());
    }

    /// Attaching a cache is read-only and loads no model: the bundle stays
    /// unloaded and the state still serves the file-backed script.
    #[test]
    fn attach_cache_is_read_only_and_loads_no_bundle() {
        let sample = Path::new(env!("CARGO_MANIFEST_DIR")).join("Compare files video removed");
        let cache = sample.join("627a0be87e36b399");
        if !cache.join("meta.json").is_file() {
            return;
        }
        let root = std::env::temp_dir().join(format!("gs_lib_attach_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        touch(&root.join("Lilmochi.mp4"));
        fs::copy(sample.join("Lilmochi.funscript"), root.join("Lilmochi.funscript")).unwrap();
        let entries = scan(&root).unwrap();
        let mut st = LibState {
            root: root.display().to_string(),
            entries,
            bundle_path: None,
            bundle: None,
            sessions: HashMap::new(),
            cache_root: Some(sample.clone()),
        };
        attach_cache(&mut st, 0, &cache.display().to_string(), false).unwrap();
        assert!(st.bundle.is_none(), "attaching a cache must not load the model bundle");
        let s = st.sessions.get(&0).unwrap();
        assert!(!s.restyle);
        assert!(s.meta.rows > 0);
        let body = library_state_json(&st, 0).unwrap();
        assert_eq!(body["restyle"], serde_json::json!(false));
        assert!(body["library_actions"].as_array().map(|a| !a.is_empty()).unwrap_or(false));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn scan_search_sort_keys_are_stable() {
        let root = std::env::temp_dir().join(format!("gs_lib_sort_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        touch(&root.join("z.mp4"));
        touch(&root.join("a.mp4"));
        let entries = scan(&root).unwrap();
        assert_eq!(entries[0].name, "a.mp4");
        assert_eq!(entries[1].name, "z.mp4");
        let _ = fs::remove_dir_all(&root);
    }
}
