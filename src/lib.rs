//! Chen: a self-contained Rust chess engine with Rainbow Radiance, Hybrid, and Tapered PVS.

pub mod attacks;
pub mod backend;
pub mod core;
pub mod eval;
pub mod hybrid;
pub mod opening;
pub mod rainbow;
pub mod search;
pub mod strength;
pub mod tt;

pub use backend::{BackendKind, SearchBackend};
pub use core::{Color, Move, Piece, Position, Undo, perft};
pub use eval::{Evaluator, Material, Tapered};
pub use hybrid::HybridSearch;
pub use opening::{BookMove, OpeningBook};
pub use rainbow::{RainbowEval, RainbowSearch, RainbowSearchStats, RainbowSpectrum};
pub use search::{SearchConfig, SearchLimits, SearchResult, Searcher};
