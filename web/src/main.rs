mod game;
mod notation;

use game::Game;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, SyncSender},
    },
    time::{Duration, Instant},
};

struct Job {
    id: String,
    game: Game,
    created: Instant,
}

struct Entry {
    created: Instant,
    status: Value,
    stop: Arc<AtomicBool>,
    finished: bool,
}

type Jobs = Arc<Mutex<HashMap<String, Entry>>>;

fn job_id() -> std::io::Result<String> {
    let mut random = [0u8; 16];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut random)?;
    Ok(random.iter().map(|b| format!("{b:02x}")).collect())
}

fn worker(receiver: Arc<Mutex<mpsc::Receiver<Job>>>, jobs: Jobs, queued: Arc<AtomicUsize>) {
    loop {
        // Share admission only: release the receiver lock before running a search.
        let Ok(mut job) = receiver.lock().unwrap().recv() else {
            break;
        };
        queued.fetch_sub(1, Ordering::SeqCst);
        let queue_ms = job.created.elapsed().as_millis();
        let stop = job.game.searcher.stop_handle();
        if !stop.load(Ordering::Relaxed) {
            jobs.lock().unwrap().get_mut(&job.id).unwrap().status =
                json!({"phase":"running", "queue_ms":queue_ms});
            if let Err(error) = job.game.reply() {
                if let Some(entry) = jobs.lock().unwrap().get_mut(&job.id) {
                    entry.status = json!({"phase":"error", "error":error});
                    entry.finished = true;
                }
                continue;
            }
        }
        let result = if stop.load(Ordering::Relaxed) {
            json!({"phase":"cancelled"})
        } else {
            json!({"phase":"done", "queue_ms":queue_ms, "state":job.game.state()})
        };
        if let Some(entry) = jobs.lock().unwrap().get_mut(&job.id) {
            entry.status = result;
            entry.finished = true;
        }
    }
}

fn response(stream: &mut TcpStream, status: &str, mime: &str, body: &[u8]) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    stream.write_all(body)
}

fn json_response(stream: &mut TcpStream, status: &str, body: Value) -> std::io::Result<()> {
    response(
        stream,
        status,
        "application/json",
        body.to_string().as_bytes(),
    )
}

fn static_asset(path: &str) -> Option<(&'static str, &'static [u8])> {
    Some(match path {
        "/" => (
            "text/html; charset=utf-8",
            include_bytes!("../static/index.html"),
        ),
        "/app.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../static/app.js"),
        ),
        "/style.css" => (
            "text/css; charset=utf-8",
            include_bytes!("../static/style.css"),
        ),
        "/chen.svg" => ("image/svg+xml", include_bytes!("../static/chen.svg")),
        "/chen-scene.svg" => ("image/svg+xml", include_bytes!("../static/chen-scene.svg")),
        _ => return None,
    })
}

fn handle(
    stream: &mut TcpStream,
    sender: &SyncSender<Job>,
    jobs: &Jobs,
    queued: &Arc<AtomicUsize>,
) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(3)))?;
    stream.set_write_timeout(Some(Duration::from_secs(3)))?;
    let mut bytes = Vec::new();
    let mut buffer = [0; 2048];
    let end = loop {
        let n = stream.read(&mut buffer)?;
        if n == 0 {
            return Ok(());
        }
        bytes.extend_from_slice(&buffer[..n]);
        if bytes.len() > 16_384 {
            return response(
                stream,
                "413 Content Too Large",
                "text/plain",
                b"Request too large",
            );
        }
        if let Some(i) = bytes.windows(4).position(|b| b == b"\r\n\r\n") {
            break i + 4;
        }
    };
    let header = String::from_utf8_lossy(&bytes[..end]).into_owned();
    let mut first = header.lines().next().unwrap_or("").split_whitespace();
    let method = first.next().unwrap_or("");
    let path = first.next().unwrap_or("");

    if method == "GET" {
        if let Some((mime, body)) = static_asset(path) {
            return response(stream, "200 OK", mime, body);
        }
        if path == "/api/state" {
            return json_response(stream, "200 OK", Game::new().state());
        }
        if let Some(id) = path.strip_prefix("/api/jobs/") {
            let map = jobs.lock().unwrap();
            let Some(entry) = map.get(id) else {
                return json_response(
                    stream,
                    "404 Not Found",
                    json!({"error": "Job expired or unknown"}),
                );
            };
            let mut status = entry.status.clone();
            if status["phase"] == "queued" {
                status["waiting_ms"] = json!(entry.created.elapsed().as_millis());
            }
            return json_response(stream, "200 OK", status);
        }
        return response(stream, "404 Not Found", "text/plain", b"Not found");
    }

    if method != "POST" {
        return response(
            stream,
            "405 Method Not Allowed",
            "text/plain",
            b"Use GET or POST",
        );
    }

    let mut length = None;
    let mut json_type = false;
    for line in header.lines().skip(1) {
        if let Some((key, value)) = line.split_once(':') {
            if key.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse::<usize>().ok();
            } else if key.eq_ignore_ascii_case("content-type") {
                json_type = value.trim() == "application/json";
            }
        }
    }
    let Some(length) = length.filter(|n| *n <= 8192) else {
        return response(
            stream,
            "400 Bad Request",
            "text/plain",
            b"Invalid request length",
        );
    };
    // JSON-only writes with no CORS headers prevent cross-origin browser forms.
    if !json_type {
        return response(
            stream,
            "415 Unsupported Media Type",
            "text/plain",
            b"Use application/json",
        );
    }
    while bytes.len() < end + length {
        let n = stream.read(&mut buffer)?;
        if n == 0 {
            return response(stream, "400 Bad Request", "text/plain", b"Incomplete body");
        }
        bytes.extend_from_slice(&buffer[..n]);
    }
    let Ok(data) = serde_json::from_slice::<Value>(&bytes[end..end + length]) else {
        return json_response(stream, "400 Bad Request", json!({"error": "Invalid JSON"}));
    };

    if path == "/api/cancel" {
        let map = jobs.lock().unwrap();
        if let Some(entry) = data["id"].as_str().and_then(|id| map.get(id)) {
            entry.stop.store(true, Ordering::Relaxed);
        }
        return json_response(stream, "200 OK", json!({"cancelled": true}));
    }
    if !matches!(path, "/api/new" | "/api/move" | "/api/state") {
        return json_response(
            stream,
            "404 Not Found",
            json!({"error": "Unknown endpoint"}),
        );
    }
    let game = match Game::from_request(path, data) {
        Ok(game) => game,
        Err(error) => return json_response(stream, "400 Bad Request", json!({"error": error})),
    };
    if path == "/api/state" {
        return json_response(stream, "200 OK", game.state());
    }

    let id = job_id()?;
    let created = Instant::now();
    {
        let mut map = jobs.lock().unwrap();
        map.retain(|_, entry| {
            !entry.finished || entry.created.elapsed() < Duration::from_secs(120)
        });
        if map.len() >= 64
            && let Some(oldest) = map
                .iter()
                .filter(|(_, entry)| entry.finished)
                .min_by_key(|(_, entry)| entry.created)
                .map(|(id, _)| id.clone())
        {
            map.remove(&oldest);
        }
        if map.len() >= 64 {
            return json_response(
                stream,
                "429 Too Many Requests",
                json!({"error": "Chen is busy; try again shortly"}),
            );
        }
        map.insert(
            id.clone(),
            Entry {
                created,
                status: json!({"phase":"queued"}),
                stop: game.searcher.stop_handle(),
                finished: false,
            },
        );
    }
    queued.fetch_add(1, Ordering::SeqCst);
    if sender
        .try_send(Job {
            id: id.clone(),
            game,
            created,
        })
        .is_err()
    {
        queued.fetch_sub(1, Ordering::SeqCst);
        jobs.lock().unwrap().remove(&id);
        return json_response(
            stream,
            "429 Too Many Requests",
            json!({"error": "Chen's queue is full; try again shortly"}),
        );
    }
    json_response(stream, "202 Accepted", json!({"id": id, "phase": "queued"}))
}

fn main() -> std::io::Result<()> {
    let port = std::env::var("CHEN_WEB_PORT")
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(8787);
    let workers = match std::env::var("CHEN_WEB_WORKERS") {
        Ok(value) => value
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=6).contains(n))
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "CHEN_WEB_WORKERS must be 1..6",
                )
            })?,
        Err(std::env::VarError::NotPresent) => 6,
        Err(error) => return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, error)),
    };
    let listener = TcpListener::bind(("127.0.0.1", port))?;
    println!(
        "Chen {} is playing at http://127.0.0.1:{port} ({workers} independent search workers) — Ctrl+C to stop",
        env!("CHEN_REVISION")
    );
    let jobs: Jobs = Arc::new(Mutex::new(HashMap::new()));
    let queued = Arc::new(AtomicUsize::new(0));
    let readers = Arc::new(AtomicUsize::new(0));
    let (sender, receiver) = mpsc::sync_channel(8);
    let receiver = Arc::new(Mutex::new(receiver));
    for _ in 0..workers {
        let receiver = receiver.clone();
        let worker_jobs = jobs.clone();
        let worker_queued = queued.clone();
        std::thread::spawn(move || worker(receiver, worker_jobs, worker_queued));
    }
    for connection in listener.incoming() {
        let mut stream = connection?;
        if readers.fetch_add(1, Ordering::SeqCst) >= 32 {
            readers.fetch_sub(1, Ordering::SeqCst);
            let _ = json_response(
                &mut stream,
                "503 Service Unavailable",
                json!({"error": "Too many connections"}),
            );
            continue;
        }
        let sender = sender.clone();
        let jobs = jobs.clone();
        let queued = queued.clone();
        let readers = readers.clone();
        std::thread::spawn(move || {
            if let Err(error) = handle(&mut stream, &sender, &jobs, &queued) {
                eprintln!("Request ended: {error}");
            }
            readers.fetch_sub(1, Ordering::SeqCst);
        });
    }
    Ok(())
}
