//! Stateless-per-request chess game state, validation, search dispatch, and JSON snapshots.

use crate::notation;
use chen::{
    BackendKind, Color, Move, OpeningBook, Position, SearchBackend, SearchConfig, SearchLimits,
    strength::{BudgetStrength, StrengthPolicy},
};
use serde_json::{Value, json};
use std::{
    io::Read,
    sync::{Arc, OnceLock},
    time::Duration,
};

/// Half-moves of opening-book play offered before search takes over.
const BOOK_PLIES: usize = 12;

fn bundled_book() -> Option<Arc<OpeningBook>> {
    static BOOK: OnceLock<Option<Arc<OpeningBook>>> = OnceLock::new();
    BOOK.get_or_init(|| OpeningBook::bundled().map(Arc::new))
        .clone()
}

fn random_seed() -> u64 {
    let mut bytes = [0u8; 8];
    match std::fs::File::open("/dev/urandom").and_then(|mut file| file.read_exact(&mut bytes)) {
        Ok(()) => u64::from_le_bytes(bytes),
        Err(_) => 0,
    }
}

fn make_searcher(backend: BackendKind) -> Box<dyn SearchBackend> {
    backend
        .create(
            None,
            SearchConfig {
                pvs: true,
                ..Default::default()
            },
        )
        .expect("valid built-in backend")
}

pub(crate) struct Game {
    position: Position,
    history: Vec<u64>,
    moves: Vec<String>,
    san_moves: Vec<String>,
    human: Color,
    level: u8,
    milliseconds: u64,
    depth_limit: u8,
    node_limit: Option<u64>,
    backend: BackendKind,
    book: bool,
    pub(crate) searcher: Box<dyn SearchBackend>,
    telemetry: Value,
}

impl Game {
    pub(crate) fn new() -> Self {
        let backend = BackendKind::Rainbow;
        Self {
            position: Position::startpos(),
            history: Vec::new(),
            moves: Vec::new(),
            san_moves: Vec::new(),
            human: Color::White,
            level: 20,
            milliseconds: 1000,
            depth_limit: 64,
            node_limit: None,
            backend,
            book: false,
            searcher: make_searcher(backend),
            telemetry: Value::Null,
        }
    }

    pub(crate) fn from_request(path: &str, data: Value) -> Result<Self, String> {
        let mut game = Self::new();
        game.human = match data["side"].as_str() {
            Some("white") => Color::White,
            Some("black") => Color::Black,
            _ => return Err("Choose white or black".into()),
        };
        game.level = data["level"]
            .as_u64()
            .filter(|n| (1..=20).contains(n))
            .ok_or("Level must be 1–20")? as u8;
        game.milliseconds = data["time_ms"].as_u64().unwrap_or(1000);
        if !(50..=1000).contains(&game.milliseconds) {
            return Err("Move time must be 50–1000 ms".into());
        }
        game.depth_limit = match data.get("depth") {
            None | Some(Value::Null) => 64,
            Some(value) => value
                .as_u64()
                .filter(|n| (1..=64).contains(n))
                .ok_or("Depth must be 1–64")? as u8,
        };
        game.node_limit = match data.get("nodes") {
            None | Some(Value::Null) => None,
            Some(value) => Some(
                value
                    .as_u64()
                    .filter(|n| (1..=20_000_000).contains(n))
                    .ok_or("Nodes must be 1–20000000")?,
            ),
        };
        game.backend = match data["backend"].as_str() {
            None => BackendKind::Rainbow,
            Some("rainbow") => BackendKind::Rainbow,
            Some("hybrid") => BackendKind::Hybrid,
            Some("serious") => BackendKind::Serious,
            _ => return Err("Backend must be rainbow, hybrid or serious".into()),
        };
        game.book = data.get("book").and_then(Value::as_bool).unwrap_or(false);
        if game.backend != BackendKind::Rainbow {
            game.searcher = make_searcher(game.backend);
        }
        if game.book {
            game.searcher
                .set_book(bundled_book(), random_seed(), BOOK_PLIES);
        }

        if path == "/api/new" {
            return Ok(game);
        }
        if path != "/api/move" && path != "/api/state" {
            return Err("Unknown endpoint".into());
        }
        let moves = data["moves"].as_array().ok_or("Missing move history")?;
        if moves.len() > 512 || (path == "/api/move" && moves.len() == 512) {
            return Err("Game reached this checkpoint's 512-ply limit".into());
        }
        for text in moves {
            let mv = game
                .position
                .parse_uci_move(text.as_str().ok_or("Invalid move history")?)?;
            if game.outcome().is_some() {
                return Err("Move history continues after game end".into());
            }
            game.push(mv);
        }
        if path == "/api/state" {
            return Ok(game);
        }
        if game.position.side_to_move() != game.human {
            return Err("It is Chen's turn".into());
        }
        if game.outcome().is_some() {
            return Err("The game has ended".into());
        }
        if data["fen"].as_str() != Some(game.position.to_fen().as_str()) {
            return Err("Board and history disagree".into());
        }
        let mv = game
            .position
            .parse_uci_move(data["move"].as_str().ok_or("Missing move")?)?;
        game.push(mv);
        Ok(game)
    }

    pub(crate) fn reply(&mut self) -> Result<(), String> {
        if self.position.side_to_move() == self.human || self.outcome().is_some() {
            return Ok(());
        }
        let limits = BudgetStrength::new(self.level)
            .unwrap()
            .apply(SearchLimits {
                time: Some(Duration::from_millis(self.milliseconds)),
                depth: self.depth_limit,
                nodes: self.node_limit,
            });
        let result =
            self.searcher
                .search(&mut self.position, limits, &self.history, &mut |_| {})?;
        let opening = result.book_move.as_ref().map(|entry| entry.name.clone());
        let rainbow = self.searcher.rainbow_stats().map_or(Value::Null, |stats| {
            let s = stats.pv_spectrum;
            json!({
                "cdcl_mate_prunes": stats.cdcl_mate_prunes,
                "cdcl_capture_hints": stats.cdcl_capture_hints,
                "resonance_ext": stats.resonance_extensions,
                "grassmann_overloads": stats.grassmann_overloads,
                "seam_rescues": stats.seam_rescues,
                "spectrum": {
                    "king_violet": s.king_violet, "king_blue": s.king_blue,
                    "king_cyan": s.king_cyan, "matter_blue": s.matter_blue,
                    "matter_cyan": s.matter_cyan, "interf_violet": s.interf_violet,
                    "promo_red": s.promo_red
                }
            })
        });
        self.telemetry = json!({
            "depth": result.depth,
            "nodes": result.nodes,
            "nps": result.nps(),
            "ms": result.elapsed.as_millis(),
            "book": result.book_move.is_some(),
            "opening": opening,
            "pv": result.pv.iter().map(ToString::to_string).collect::<Vec<_>>(),
            "rainbow": rainbow
        });
        if let Some(mv) = result.best_move {
            self.push(mv);
        }
        Ok(())
    }

    pub(crate) fn state(&self) -> Value {
        let pieces: Vec<_> = (0..64)
            .map(|sq| {
                self.position.piece_at(sq).map(|(color, piece)| {
                    let c = ["p", "n", "b", "r", "q", "k"][piece.index()];
                    if color == Color::White {
                        c.to_uppercase()
                    } else {
                        c.into()
                    }
                })
            })
            .collect();
        json!({
            "pieces": pieces,
            "fen": self.position.to_fen(),
            "legal": self.position.legal_moves().iter().map(ToString::to_string).collect::<Vec<_>>(),
            "side": if self.position.side_to_move() == Color::White { "white" } else { "black" },
            "human": if self.human == Color::White { "white" } else { "black" },
            "check": self.position.is_in_check(self.position.side_to_move()),
            "outcome": self.outcome(),
            "moves": self.moves,
            "san_moves": self.san_moves,
            "telemetry": self.telemetry,
            "revision": env!("CHEN_REVISION"),
            "level": self.level,
            "milliseconds": self.milliseconds,
            "depth_limit": self.depth_limit,
            "node_limit": self.node_limit,
            "backend": self.backend.as_str(),
            "book": self.book
        })
    }

    fn outcome(&self) -> Option<String> {
        if self.position.legal_moves().is_empty() {
            return Some(if self.position.is_in_check(self.position.side_to_move()) {
                if self.position.side_to_move().opposite() == self.human {
                    "Checkmate — You win".into()
                } else {
                    "Checkmate — Chen wins".into()
                }
            } else {
                "Draw — stalemate".into()
            });
        }
        if self.moves.len() >= 512 {
            return Some("Game stopped — checkpoint 512-ply limit".into());
        }
        if self.position.insufficient_material() {
            return Some("Draw — insufficient material".into());
        }
        if self.position.halfmove_clock() >= 100 {
            return Some("Draw — fifty-move rule".into());
        }
        if self
            .history
            .iter()
            .filter(|&&h| h == self.position.hash())
            .count()
            >= 2
        {
            return Some("Draw — threefold repetition".into());
        }
        None
    }

    fn push(&mut self, mv: Move) {
        self.history.push(self.position.hash());
        self.moves.push(mv.to_string());
        self.san_moves.push(notation::san(&self.position, mv));
        self.position.make_move(mv);
    }
}
