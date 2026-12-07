use chen::{
    BackendKind, OpeningBook, Position, SearchBackend, SearchConfig, SearchLimits,
    core::perft,
    strength::{BudgetStrength, StrengthPolicy},
};
use std::{
    env,
    io::{self, BufRead, Write},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

fn main() {
    if let Err(error) = run() {
        eprintln!("chen: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None | Some("uci") => uci(),
        Some("perft" | "divide") => run_perft(&args[0], &args[1..]),
        Some("bench") => bench(&args[1..]),
        Some("help" | "--help" | "-h") => {
            println!(
                "Chen chess engine\n\
                 \x20 chen [uci]\n\
                 \x20 chen perft|divide DEPTH [FEN]\n\
                 \x20 chen bench [--depth N] [--movetime MS] [--nodes N] [--backend rainbow|hybrid|serious] [--eval rainbow|tapered|material] [--pvs] [--no-tt] [--no-qsearch] [--no-ordering] [--aspiration CP] [--hash MB] [--book] [--book-seed N] [--book-plies N] [--suite FILE]"
            );
            Ok(())
        }
        Some(command) => Err(format!("unknown command: {command}")),
    }
}

fn output(line: impl AsRef<str>) {
    println!("{}", line.as_ref());
    let _ = io::stdout().flush();
}

fn run_perft(mode: &str, args: &[String]) -> Result<(), String> {
    let depth = args
        .first()
        .ok_or("usage: chen perft|divide DEPTH [FEN]")?
        .parse::<u32>()
        .map_err(|_| "invalid depth")?;
    if depth > 10 {
        return Err("perft depth must be <= 10".into());
    }
    let mut p = if args.len() > 1 {
        Position::from_fen(&args[1..].join(" "))?
    } else {
        Position::startpos()
    };
    let start = Instant::now();
    let nodes = if mode == "divide" && depth > 0 {
        let mut total = 0;
        for mv in p.legal_moves() {
            let undo = p.make_move(mv);
            let count = perft(&mut p, depth - 1);
            p.unmake_move(mv, undo);
            println!("{mv}: {count}");
            total += count;
        }
        total
    } else {
        perft(&mut p, depth)
    };
    println!(
        "nodes {nodes} time_ms {} nps {}",
        start.elapsed().as_millis(),
        (nodes as f64 / start.elapsed().as_secs_f64().max(0.000001)) as u64
    );
    Ok(())
}

struct Job {
    stop: Arc<AtomicBool>,
    worker: JoinHandle<Box<dyn SearchBackend>>,
}

fn finish(job: &mut Option<Job>, searcher: &mut Option<Box<dyn SearchBackend>>) {
    if let Some(job) = job.take() {
        job.stop.store(true, Ordering::Relaxed);
        if let Ok(engine) = job.worker.join() {
            *searcher = Some(engine);
        }
    }
}

struct UciOptions {
    backend: BackendKind,
    eval: String,
    config: SearchConfig,
    level: u8,
    book: Option<Arc<OpeningBook>>,
    book_seed: u64,
    book_plies: usize,
}

impl Default for UciOptions {
    fn default() -> Self {
        Self {
            backend: BackendKind::Rainbow,
            eval: "tapered".into(),
            config: SearchConfig {
                pvs: true,
                ..Default::default()
            },
            level: 20,
            book: None,
            book_seed: 0,
            book_plies: 12,
        }
    }
}

impl UciOptions {
    fn create_engine(&self) -> Result<Box<dyn SearchBackend>, String> {
        let mut engine = self.backend.create(Some(&self.eval), self.config.clone())?;
        engine.set_book(self.book.clone(), self.book_seed, self.book_plies);
        Ok(engine)
    }

    fn apply_option(&mut self, name: &str, value: &str) -> bool {
        match name {
            "backend" => BackendKind::parse(value).map(|b| self.backend = b).is_ok(),
            "eval" if matches!(value, "rainbow" | "tapered" | "material") => {
                self.eval = value.to_string();
                true
            }
            "hash" => parse_range(value, 1..=1024, |v| self.config.hash_mb = v),
            "aspirationwindow" => {
                parse_range(value, 0..=32000, |v| self.config.aspiration_window = v)
            }
            "level" => parse_range(value, 1..=20, |v| self.level = v),
            "bookplies" => parse_range(value, 1..=40, |v| self.book_plies = v),
            "bookseed" => value.parse::<u64>().map(|v| self.book_seed = v).is_ok(),
            "book" => value
                .parse::<bool>()
                .map(|enabled| {
                    self.book = enabled
                        .then(|| {
                            self.book
                                .clone()
                                .or_else(|| OpeningBook::bundled().map(Arc::new))
                        })
                        .flatten();
                    if enabled && self.book.is_none() {
                        output("info string opening book unavailable in this build");
                    }
                })
                .is_ok(),
            "usett" => value.parse::<bool>().map(|v| self.config.tt = v).is_ok(),
            "quiescence" => value
                .parse::<bool>()
                .map(|v| self.config.quiescence = v)
                .is_ok(),
            "moveordering" => value
                .parse::<bool>()
                .map(|v| self.config.move_ordering = v)
                .is_ok(),
            "pvs" => value.parse::<bool>().map(|v| self.config.pvs = v).is_ok(),
            _ => false,
        }
    }
}

fn parse_range<T: std::str::FromStr + Ord>(
    value: &str,
    range: std::ops::RangeInclusive<T>,
    set: impl FnOnce(T),
) -> bool {
    match value.parse::<T>() {
        Ok(v) if range.contains(&v) => {
            set(v);
            true
        }
        _ => false,
    }
}

fn uci() -> Result<(), String> {
    let mut position = Position::startpos();
    let mut history = Vec::new();
    let mut opts = UciOptions::default();
    let mut engine = Some(opts.create_engine()?);
    let mut job: Option<Job> = None;

    for line in io::stdin().lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(&command) = tokens.first() else {
            continue;
        };
        match command {
            "uci" => {
                output("id name Chen 0.1.0");
                output("id author Chen contributors");
                output(
                    "option name Backend type combo default rainbow var rainbow var hybrid var serious",
                );
                output(
                    "option name Eval type combo default tapered var tapered var material var rainbow",
                );
                output("option name Hash type spin default 16 min 1 max 1024");
                output("option name UseTT type check default true");
                output("option name Quiescence type check default true");
                output("option name MoveOrdering type check default true");
                output("option name PVS type check default true");
                output("option name AspirationWindow type spin default 0 min 0 max 32000");
                output("option name Level type spin default 20 min 1 max 20");
                output("option name Book type check default false");
                output("option name BookSeed type spin default 0 min 0 max 4294967295");
                output("option name BookPlies type spin default 12 min 1 max 40");
                output("uciok");
            }
            "isready" => output("readyok"),
            "quit" => {
                finish(&mut job, &mut engine);
                break;
            }
            "stop" => finish(&mut job, &mut engine),
            "ucinewgame" => {
                finish(&mut job, &mut engine);
                if let Some(e) = engine.as_mut() {
                    e.clear();
                }
                history.clear();
            }
            "setoption" => {
                finish(&mut job, &mut engine);
                let name_i = tokens.iter().position(|&t| t == "name");
                let val_i = tokens.iter().position(|&t| t == "value");
                if let (Some(n), Some(v)) = (name_i, val_i)
                    && n < v
                    && v + 1 < tokens.len()
                {
                    let name = tokens[n + 1..v].join(" ").to_lowercase();
                    let value = tokens[v + 1..].join(" ");
                    if opts.apply_option(&name, &value) {
                        match opts.create_engine() {
                            Ok(created) => engine = Some(created),
                            Err(err) => {
                                engine = None;
                                output(format!("info string backend creation failed: {err}"));
                            }
                        }
                    } else {
                        output("info string invalid or unsupported option");
                    }
                } else {
                    output("info string malformed setoption");
                }
            }
            "position" => {
                finish(&mut job, &mut engine);
                match parse_position(&tokens[1..]) {
                    Ok((p, h)) => {
                        position = p;
                        history = h;
                    }
                    Err(e) => output(format!("info string {e}")),
                }
            }
            "go" => {
                finish(&mut job, &mut engine);
                match parse_limits(&tokens[1..], &position) {
                    Ok(limits) => {
                        let limits = BudgetStrength::new(opts.level)?.apply(limits);
                        let mut searcher = match engine.take() {
                            Some(s) => s,
                            None => opts.create_engine()?,
                        };
                        searcher.set_book(opts.book.clone(), opts.book_seed, opts.book_plies);
                        let stop = searcher.stop_handle();
                        stop.store(false, Ordering::Relaxed);
                        let mut p = position;
                        let h = history.clone();
                        let worker = thread::spawn(move || {
                            match searcher.search(&mut p, limits, &h, &mut |r| output(r.uci_info()))
                            {
                                Ok(result) => {
                                    if let Some(stats) = searcher.rainbow_stats() {
                                        let s = stats.pv_spectrum;
                                        output(format!(
                                            "info string rainbow cdcl-mate-prunes {} cdcl-capture-hints {} resonance-ext {} grassmann-overloads {} seam-rescues {} spectrum kingV {:+} kingB {:+} kingC {:+} matB {:+} matC {:+} interfV {:+} promoR {:+}",
                                            stats.cdcl_mate_prunes,
                                            stats.cdcl_capture_hints,
                                            stats.resonance_extensions,
                                            stats.grassmann_overloads,
                                            stats.seam_rescues,
                                            s.king_violet,
                                            s.king_blue,
                                            s.king_cyan,
                                            s.matter_blue,
                                            s.matter_cyan,
                                            s.interf_violet,
                                            s.promo_red
                                        ));
                                    }
                                    output(format!(
                                        "bestmove {}",
                                        result.best_move.map_or("0000".into(), |m| m.to_string())
                                    ));
                                }
                                Err(error) => {
                                    output(format!("info string search backend failed: {error}"));
                                    output("bestmove 0000");
                                }
                            }
                            searcher
                        });
                        job = Some(Job { stop, worker });
                    }
                    Err(e) => output(format!("info string {e}")),
                }
            }
            "d" => output(format!("info string {}", position.to_fen())),
            _ => {}
        }
    }
    finish(&mut job, &mut engine);
    Ok(())
}

fn parse_position(tokens: &[&str]) -> Result<(Position, Vec<u64>), String> {
    let moves_at = tokens
        .iter()
        .position(|&t| t == "moves")
        .unwrap_or(tokens.len());
    let mut p = match tokens.first() {
        Some(&"startpos") if moves_at == 1 => Position::startpos(),
        Some(&"fen") if moves_at == 7 => Position::from_fen(&tokens[1..7].join(" "))?,
        _ => return Err("invalid position command".into()),
    };
    let mut history = Vec::new();
    if moves_at < tokens.len() {
        for token in &tokens[moves_at + 1..] {
            let mv = p.parse_uci_move(token)?;
            history.push(p.hash());
            p.make_move(mv);
        }
    }
    Ok((p, history))
}

fn parse_limits(tokens: &[&str], p: &Position) -> Result<SearchLimits, String> {
    let mut limits = SearchLimits::default();
    let mut remaining = None;
    let mut increment = 0;
    let mut moves_to_go = 30;
    let mut infinite = false;
    let mut explicit = false;
    let mut i = 0;
    while i < tokens.len() {
        let key = tokens[i];
        if key == "infinite" {
            infinite = true;
            i += 1;
            continue;
        }
        if !matches!(
            key,
            "depth" | "nodes" | "movetime" | "wtime" | "btime" | "winc" | "binc" | "movestogo"
        ) {
            return Err(format!("unsupported go parameter: {key}"));
        }
        let value = tokens
            .get(i + 1)
            .ok_or("missing go value")?
            .parse::<u64>()
            .map_err(|_| "invalid go value")?;
        match key {
            "depth" => {
                limits.depth = value.clamp(1, 64) as u8;
                explicit = true;
            }
            "nodes" => {
                limits.nodes = Some(value);
                explicit = true;
            }
            "movetime" => {
                limits.time = Some(Duration::from_millis(value));
                explicit = true;
            }
            "movestogo" => moves_to_go = value.max(1),
            "wtime" if p.side_to_move() == chen::Color::White => remaining = Some(value),
            "btime" if p.side_to_move() == chen::Color::Black => remaining = Some(value),
            "winc" if p.side_to_move() == chen::Color::White => increment = value,
            "binc" if p.side_to_move() == chen::Color::Black => increment = value,
            _ => {}
        }
        i += 2;
    }
    if !infinite && limits.time.is_none() {
        if let Some(time) = remaining {
            let usable = time.saturating_sub(20).max(1);
            let budget = (time / moves_to_go)
                .saturating_add(increment.saturating_mul(3) / 4)
                .min(usable)
                .max(1);
            limits.time = Some(Duration::from_millis(budget));
        } else if !explicit {
            limits.time = Some(Duration::from_secs(1));
        }
    }
    Ok(limits)
}

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn bench(args: &[String]) -> Result<(), String> {
    let mut opts = UciOptions::default();
    let mut depth = 4u8;
    let mut node_limit = None;
    let mut time_limit = None;
    let mut use_book = false;
    let mut suite = "benches/positions.txt".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--no-tt" => opts.config.tt = false,
            "--no-qsearch" => opts.config.quiescence = false,
            "--no-ordering" => opts.config.move_ordering = false,
            "--pvs" => opts.config.pvs = true,
            "--no-pvs" => opts.config.pvs = false,
            "--book" => use_book = true,
            flag @ ("--depth" | "--nodes" | "--movetime" | "--eval" | "--suite" | "--hash"
            | "--backend" | "--book-seed" | "--book-plies" | "--aspiration") => {
                let val = args.get(i + 1).ok_or("missing bench value")?;
                match flag {
                    "--depth" => depth = val.parse().map_err(|_| "invalid depth")?,
                    "--nodes" => node_limit = Some(val.parse().map_err(|_| "invalid nodes")?),
                    "--movetime" => {
                        time_limit = Some(Duration::from_millis(
                            val.parse().map_err(|_| "invalid movetime")?,
                        ))
                    }
                    "--eval" => opts.eval = val.clone(),
                    "--backend" => opts.backend = BackendKind::parse(val)?,
                    "--suite" => suite = val.clone(),
                    "--hash" => opts.config.hash_mb = val.parse().map_err(|_| "invalid hash")?,
                    "--book-seed" => {
                        opts.book_seed = val.parse().map_err(|_| "invalid book seed")?
                    }
                    "--book-plies" => {
                        opts.book_plies = val.parse().map_err(|_| "invalid book plies")?
                    }
                    "--aspiration" => {
                        opts.config.aspiration_window =
                            val.parse().map_err(|_| "invalid aspiration")?
                    }
                    _ => unreachable!(),
                }
                i += 1;
            }
            other => return Err(format!("unknown bench argument: {other}")),
        }
        i += 1;
    }
    if !(1..=64).contains(&depth)
        || !(1..=1024).contains(&opts.config.hash_mb)
        || opts.config.aspiration_window > 32000
    {
        return Err("depth must be 1..64; hash 1..1024 MiB; aspiration 0..32000 cp".into());
    }
    let contents = std::fs::read_to_string(&suite).map_err(|e| format!("{suite}: {e}"))?;
    let positions: Vec<_> = contents
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
        .map(|line| {
            let (name, fen) = line.split_once('|').ok_or("suite format is name | FEN")?;
            Ok((name.trim(), Position::from_fen(fen.trim())?))
        })
        .collect::<Result<_, String>>()?;
    if positions.is_empty() {
        return Err("empty benchmark suite".into());
    }
    opts.book = use_book
        .then(|| OpeningBook::bundled().map(Arc::new))
        .flatten();
    if opts.book_seed != 0 && opts.book.is_none() {
        return Err("--book-seed needs an available opening book".into());
    }
    for (name, mut p) in positions {
        let fen = p.to_fen();
        let mut searcher = opts.create_engine()?;
        let result = searcher.search(
            &mut p,
            SearchLimits {
                depth,
                nodes: node_limit,
                time: time_limit,
            },
            &[],
            &mut |_| {},
        )?;
        println!(
            "{{\"engine\":\"chen\",\"version\":\"{}\",\"backend\":{},\"position\":{},\"fen\":{},\"depth\":{},\"score_cp\":{},\"bestmove\":{},\"nodes\":{},\"qnodes\":{},\"elapsed_ns\":{},\"nps\":{},\"stopped\":{},\"pv\":{}}}",
            env!("CARGO_PKG_VERSION"),
            json_string(opts.backend.as_str()),
            json_string(name),
            json_string(&fen),
            result.depth,
            result.score,
            json_string(&result.best_move.map_or("0000".into(), |m| m.to_string())),
            result.nodes,
            result.qnodes,
            result.elapsed.as_nanos(),
            result.nps(),
            result.stopped,
            json_string(
                &result
                    .pv
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(" ")
            )
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_parse_is_transactional() {
        assert!(parse_position(&["startpos", "moves", "e2e4", "e7e5"]).is_ok());
        assert!(parse_position(&["startpos", "moves", "e2e5"]).is_err());
        assert!(parse_position(&["fen", "bad"]).is_err());
    }

    #[test]
    fn clock_and_limits() {
        let p = Position::startpos();
        let l = parse_limits(&["wtime", "30000", "winc", "1000", "btime", "5"], &p).unwrap();
        assert_eq!(l.time, Some(Duration::from_millis(1750)));
        assert_eq!(parse_limits(&["depth", "3"], &p).unwrap().time, None);
        assert!(parse_limits(&["searchmoves", "e2e4"], &p).is_err());
    }
}
