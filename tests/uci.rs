use chen::Position;
use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::{self, Receiver},
    thread,
    time::Duration,
};

struct Engine {
    child: Child,
    input: ChildStdin,
    lines: Receiver<String>,
}

impl Engine {
    fn new() -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_chen"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        let input = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, lines) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                if tx.send(line.unwrap()).is_err() {
                    break;
                }
            }
        });
        Self {
            child,
            input,
            lines,
        }
    }
    fn send(&mut self, line: &str) {
        writeln!(self.input, "{line}").unwrap();
        self.input.flush().unwrap();
    }
    fn until(&self, prefix: &str) -> String {
        loop {
            let line = self
                .lines
                .recv_timeout(Duration::from_secs(10))
                .expect("UCI response timeout");
            if line.starts_with(prefix) {
                return line;
            }
        }
    }
    fn collect_until(&self, prefix: &str) -> Vec<String> {
        let mut lines = Vec::new();
        loop {
            let line = self
                .lines
                .recv_timeout(Duration::from_secs(10))
                .expect("UCI response timeout");
            let done = line.starts_with(prefix);
            lines.push(line);
            if done {
                return lines;
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn uci_search_stop_options_and_recovery() {
    let mut engine = Engine::new();
    engine.send("uci");
    engine.until("uciok");
    engine.send("isready");
    engine.until("readyok");
    engine.send("setoption name Backend value serious");
    engine.send("setoption name Hash value 1");
    engine.send("setoption name Eval value material");
    engine.send("setoption name Quiescence value false");
    engine.send("setoption name PVS value true");
    engine.send("setoption name AspirationWindow value 1");
    engine.send("position startpos moves e2e4 e7e5");
    engine.send("go depth 3");
    let best = engine.until("bestmove ");
    let mut p = Position::startpos();
    for text in ["e2e4", "e7e5"] {
        let mv = p.parse_uci_move(text).unwrap();
        p.make_move(mv);
    }
    assert!(
        p.parse_uci_move(best.split_whitespace().nth(1).unwrap())
            .is_ok()
    );
    engine.send("go infinite");
    engine.send("isready");
    engine.until("readyok");
    engine.send("stop");
    engine.until("bestmove ");
    for _ in 0..10 {
        engine.send("go infinite");
        engine.send("stop");
        engine.until("bestmove ");
    }
    engine.send("position startpos moves e2e5");
    engine.until("info string illegal move:");
    engine.send("d");
    assert_eq!(
        engine.until("info string "),
        format!("info string {}", p.to_fen())
    );
    engine.send("go nodes 25");
    assert!(
        engine
            .until("bestmove ")
            .split_whitespace()
            .nth(1)
            .is_some()
    );
    engine.send("position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1");
    engine.send("go depth 2");
    assert_eq!(engine.until("bestmove "), "bestmove 0000");
    engine.send("quit");
}

#[test]
fn uci_backends_and_resource_levels_are_selectable() {
    let mut engine = Engine::new();
    engine.send("uci");
    engine.until("uciok");
    engine.send("setoption name Backend value bogus");
    engine.until("info string invalid or unsupported option");
    engine.send("setoption name Level value 1");
    for backend in ["rainbow", "hybrid", "serious"] {
        engine.send(&format!("setoption name Backend value {backend}"));
        engine.send("position startpos");
        engine.send("go depth 64");
        let info = engine.until("info depth ");
        assert!(info.starts_with("info depth 1 "), "{backend}: {info}");
        let best = engine.until("bestmove ");
        assert!(
            Position::startpos()
                .parse_uci_move(best.split_whitespace().nth(1).unwrap())
                .is_ok()
        );
    }
    engine.send("quit");
}

#[test]
fn opening_book_selects_legal_moves_and_toggles() {
    let mut engine = Engine::new();
    engine.send("uci");
    engine.until("uciok");
    engine.send("setoption name Book value true");
    engine.send("position startpos");
    engine.send("go depth 8");
    let lines = engine.collect_until("bestmove ");
    let info = lines
        .iter()
        .find(|l| l.contains(" book "))
        .expect("book info line");
    assert!(
        info.contains("depth 0") && info.contains("score cp 0"),
        "{info}"
    );
    let move_text = lines
        .last()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .to_string();
    let start = Position::startpos();
    assert!(start.parse_uci_move(&move_text).is_ok(), "{move_text}");

    let mut position = Position::startpos();
    let first = position.parse_uci_move(&move_text).unwrap();
    position.make_move(first);
    let reply = position.legal_moves()[0];
    position.make_move(reply);
    engine.send(&format!("position startpos moves {first} {reply}"));
    engine.send("go depth 8");
    let lines = engine.collect_until("bestmove ");
    let next = lines.last().unwrap().split_whitespace().nth(1).unwrap();
    assert!(position.parse_uci_move(next).is_ok(), "{next}");

    engine.send("setoption name Book value false");
    engine.send("position startpos");
    engine.send("go depth 3");
    let lines = engine.collect_until("bestmove ");
    assert!(lines.iter().all(|l| !l.contains(" book ")), "{lines:?}");
    assert!(
        lines.iter().any(|l| l.starts_with("info depth 3 ")),
        "{lines:?}"
    );
    engine.send("quit");
}
