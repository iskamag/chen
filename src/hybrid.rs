//! Playable hybrid backend: fast 2-ply mate/reply safety screen, then Tapered PVS.

use crate::{
    backend::SearchBackend,
    core::{Move, Position},
    eval::{Evaluator, Tapered},
    opening::OpeningBook,
    search::{MATE, SearchConfig, SearchLimits, SearchResult, Searcher},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

struct Candidate {
    mv: Move,
    score: i32,
    is_mate: bool,
    allows_mate: Option<bool>,
}

pub struct HybridSearch {
    inner: Searcher,
}

impl HybridSearch {
    pub fn new(config: SearchConfig) -> Self {
        Self {
            inner: Searcher::new(
                Box::new(Tapered),
                SearchConfig {
                    pvs: true,
                    aspiration_window: if config.aspiration_window == 0 {
                        25
                    } else {
                        config.aspiration_window
                    },
                    ..config
                },
            ),
        }
    }
}

impl SearchBackend for HybridSearch {
    fn name(&self) -> &str {
        "hybrid"
    }

    fn stop_handle(&self) -> Arc<AtomicBool> {
        self.inner.stop_handle()
    }

    fn clear(&mut self) {
        self.inner.clear();
    }

    fn set_book(&mut self, book: Option<Arc<OpeningBook>>, seed: u64, plies: usize) {
        self.inner.set_book(book, seed, plies);
    }

    fn search(
        &mut self,
        position: &mut Position,
        mut limits: SearchLimits,
        history: &[u64],
        report: &mut dyn FnMut(&SearchResult),
    ) -> Result<SearchResult, String> {
        let started = Instant::now();
        let budget = limits.time.unwrap_or(Duration::from_secs(1));
        let deadline = started
            + budget
                .saturating_sub(Duration::from_millis(35))
                .max(Duration::from_millis(1));
        let gate_deadline = deadline.min(started + Duration::from_millis(25));
        let stop = self.stop_handle();
        let candidates = screen_candidates(position, history, &stop, gate_deadline);
        let Some(first) = candidates.first() else {
            return Ok(self.inner.search(position, limits, history, report));
        };
        let mate = candidates.iter().find(|c| c.is_mate);
        let choice = mate.unwrap_or(first);
        let mut result = SearchResult {
            best_move: Some(choice.mv),
            score: choice.score,
            depth: u8::from(mate.is_some()),
            nodes: 0,
            qnodes: 0,
            elapsed: started.elapsed(),
            pv: vec![choice.mv],
            stopped: false,
            hashfull: 0,
            book_move: None,
        };
        if mate.is_some() {
            report(&result);
        } else if !stop.load(Ordering::Relaxed) && Instant::now() < deadline {
            if limits.time.is_some() {
                limits.time = Some(deadline.saturating_duration_since(Instant::now()));
            }
            let mut searched = self.inner.search(position, limits, history, report);
            let safe_exists = candidates.iter().any(|c| c.allows_mate == Some(false));
            let accepted = searched
                .best_move
                .and_then(|mv| candidates.iter().find(|c| c.mv == mv))
                .is_some_and(|c| !safe_exists || c.allows_mate == Some(false));
            if !accepted {
                searched.best_move = result.best_move;
                searched.score = result.score;
                searched.depth = 0;
                searched.pv = result.pv;
                searched.book_move = None;
            }
            result = searched;
        }
        result.elapsed = started.elapsed();
        result.stopped |= stop.load(Ordering::Relaxed);
        Ok(result)
    }
}

fn screen_candidates(
    position: &Position,
    history: &[u64],
    stop: &AtomicBool,
    deadline: Instant,
) -> Vec<Candidate> {
    let mut eval = Tapered;
    let mut choices: Vec<Candidate> = position
        .legal_moves()
        .into_iter()
        .map(|mv| {
            let mut child = *position;
            child.make_move(mv);
            let no_reply = !child.has_legal_move();
            let in_check = child.is_in_check(child.side_to_move());
            let is_mate = no_reply && in_check;
            let draw = (no_reply && !in_check)
                || child.halfmove_clock() >= 100
                || child.insufficient_material()
                || history
                    .iter()
                    .rev()
                    .take(child.halfmove_clock() as usize)
                    .filter(|&&h| h == child.hash())
                    .count()
                    >= 2;
            let score = if is_mate {
                MATE
            } else if draw {
                0
            } else {
                -eval.evaluate(&child)
            };
            Candidate {
                mv,
                score,
                is_mate,
                allows_mate: if no_reply { Some(false) } else { None },
            }
        })
        .collect();
    choices.sort_by_key(|c| std::cmp::Reverse(c.score));

    if !choices.iter().any(|c| c.is_mate) {
        for c in &mut choices {
            if c.allows_mate.is_some() || stop.load(Ordering::Relaxed) || Instant::now() >= deadline
            {
                continue;
            }
            let mut child = *position;
            child.make_move(c.mv);
            let mut mated = false;
            for reply in child.legal_moves() {
                let undo = child.make_move(reply);
                let reply_mates =
                    child.is_in_check(child.side_to_move()) && !child.has_legal_move();
                child.unmake_move(reply, undo);
                if reply_mates {
                    mated = true;
                    break;
                }
            }
            c.allows_mate = Some(mated);
        }
    }

    choices.sort_by_key(|c| {
        (
            std::cmp::Reverse(c.is_mate),
            match c.allows_mate {
                Some(false) => 0,
                None => 1,
                Some(true) => 2,
            },
            std::cmp::Reverse(c.score),
        )
    });
    choices
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chooses_mate_for_both_colors_without_mutating_root() {
        for fen in [
            "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1",
            "8/8/8/8/8/6k1/5q2/7K b - - 0 1",
        ] {
            let mut p = Position::from_fen(fen).unwrap();
            let mut hybrid = HybridSearch::new(SearchConfig::default());
            let result = hybrid
                .search(
                    &mut p,
                    SearchLimits {
                        time: Some(Duration::from_millis(100)),
                        ..Default::default()
                    },
                    &[],
                    &mut |_| {},
                )
                .unwrap();
            assert_eq!(p.to_fen(), fen);
            p.make_move(result.best_move.unwrap());
            assert!(p.legal_moves().is_empty());
            assert!(p.is_in_check(p.side_to_move()));
        }
    }

    #[test]
    fn respects_search_limits_and_shares_cancellation() {
        let mut hybrid = HybridSearch::new(SearchConfig::default());
        let mut p = Position::startpos();
        let result = hybrid
            .search(
                &mut p,
                SearchLimits {
                    depth: 2,
                    nodes: Some(128),
                    time: Some(Duration::from_millis(100)),
                },
                &[],
                &mut |_| {},
            )
            .unwrap();
        assert!(result.depth <= 2 && result.nodes <= 128);
        assert!(p.legal_moves().contains(&result.best_move.unwrap()));
        hybrid.stop_handle().store(true, Ordering::Relaxed);
        let result = hybrid
            .search(&mut p, SearchLimits::default(), &[], &mut |_| {})
            .unwrap();
        assert!(result.stopped);
        assert!(p.legal_moves().contains(&result.best_move.unwrap()));
    }
}
