//! Shared search-backend contract and unified factory used by both UCI CLI and web server.

use crate::{
    OpeningBook, Position, SearchConfig, SearchLimits, SearchResult, Searcher,
    eval::evaluator,
    hybrid::HybridSearch,
    rainbow::{RainbowSearch, RainbowSearchStats},
};
use std::sync::{Arc, atomic::AtomicBool};

/// Playable search engines exposed uniformly across CLI, UCI, and web.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackendKind {
    #[default]
    Rainbow,
    Hybrid,
    Serious,
}

impl BackendKind {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "rainbow" => Ok(Self::Rainbow),
            "hybrid" => Ok(Self::Hybrid),
            "serious" | "alphabeta" => Ok(Self::Serious),
            _ => Err(format!(
                "unknown search backend: {name} (expected rainbow, hybrid, or serious)"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rainbow => "rainbow",
            Self::Hybrid => "hybrid",
            Self::Serious => "serious",
        }
    }

    pub fn create(
        self,
        eval_name: Option<&str>,
        config: SearchConfig,
    ) -> Result<Box<dyn SearchBackend>, String> {
        match self {
            Self::Rainbow => Ok(Box::new(RainbowSearch::new(config))),
            Self::Hybrid => Ok(Box::new(HybridSearch::new(config))),
            Self::Serious => {
                let eval = evaluator(eval_name.unwrap_or("tapered"))?;
                Ok(Box::new(Searcher::new(eval, config)))
            }
        }
    }
}

/// Search scheduling independent from the evaluator and UI/UCI transport.
pub trait SearchBackend: Send {
    fn name(&self) -> &str;
    fn stop_handle(&self) -> Arc<AtomicBool>;
    fn clear(&mut self);
    fn set_book(&mut self, _book: Option<Arc<OpeningBook>>, _seed: u64, _plies: usize) {}
    fn search(
        &mut self,
        position: &mut Position,
        limits: SearchLimits,
        history: &[u64],
        report: &mut dyn FnMut(&SearchResult),
    ) -> Result<SearchResult, String>;
    fn rainbow_stats(&self) -> Option<RainbowSearchStats> {
        None
    }
}

impl SearchBackend for Searcher {
    fn name(&self) -> &str {
        "serious"
    }
    fn stop_handle(&self) -> Arc<AtomicBool> {
        Searcher::stop_handle(self)
    }
    fn clear(&mut self) {
        Searcher::clear(self);
    }
    fn set_book(&mut self, book: Option<Arc<OpeningBook>>, seed: u64, plies: usize) {
        Searcher::set_book(self, book, seed, plies);
    }
    fn search(
        &mut self,
        position: &mut Position,
        limits: SearchLimits,
        history: &[u64],
        report: &mut dyn FnMut(&SearchResult),
    ) -> Result<SearchResult, String> {
        Ok(Searcher::search(self, position, limits, history, report))
    }
}
