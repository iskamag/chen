//! Rainbow Radiance Search (`RainbowSearch`): iterative PVS/TT coupled to `RainbowEval`,
//! zero-commutator CDCL mate/capture clauses, discovered-check resonance quiescence,
//! `F_4093` Grassmann overload, and root fail-low seam rescue.

use super::{
    cdcl::{
        CaptureClause, MateClause, build_capture_clause, build_mate_clause, capture_clause_matches,
        mate_clause_matches,
    },
    eval::{RainbowEval, RainbowSpectrum},
    grassmann::ALL_RAYS,
};
use crate::{
    backend::SearchBackend,
    core::{Move, Position},
    opening::OpeningBook,
    search::{
        BookSetting, INF, MATE, MAX_EVAL, MAX_PLY, MoveOrderer, SearchConfig, SearchLimits,
        SearchResult, from_tt, is_capture, is_draw, to_tt, tt_key,
    },
    tt::{Bound, Entry, TranspositionTable},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RainbowSearchStats {
    pub cdcl_mate_prunes: u64,
    pub cdcl_capture_hints: u64,
    pub resonance_extensions: u64,
    pub grassmann_overloads: u64,
    pub seam_rescues: u64,
    pub root_spectrum: RainbowSpectrum,
    pub pv_spectrum: RainbowSpectrum,
}

/// Pure-Integer Sun-Sword-MirrorPU Radiance Search (`rainbow`).
pub struct RainbowSearch {
    config: SearchConfig,
    table: TranspositionTable,
    stop: Arc<AtomicBool>,
    nodes: u64,
    qnodes: u64,
    deadline: Option<Instant>,
    node_limit: Option<u64>,
    aborted: bool,
    history: Vec<u64>,
    orderer: MoveOrderer,
    child_pvs: Vec<Vec<Move>>,
    parent_snapshots: Vec<Position>,
    mate_clauses: Vec<[Option<MateClause>; 2]>,
    cap_clauses: Vec<[Option<CaptureClause>; 2]>,
    root_completed_first: bool,
    root_partial_best_move: Option<Move>,
    root_partial_best_score: i32,
    root_partial_pv: Vec<Move>,
    book: Option<BookSetting>,
    stats: RainbowSearchStats,
}

impl RainbowSearch {
    pub fn new(config: SearchConfig) -> Self {
        let table = TranspositionTable::new(config.hash_mb);
        Self {
            config,
            table,
            stop: Arc::new(AtomicBool::new(false)),
            nodes: 0,
            qnodes: 0,
            deadline: None,
            node_limit: None,
            aborted: false,
            history: Vec::with_capacity(256),
            orderer: MoveOrderer::new(),
            child_pvs: vec![Vec::new(); MAX_PLY],
            parent_snapshots: vec![Position::startpos(); MAX_PLY],
            mate_clauses: vec![[None, None]; MAX_PLY],
            cap_clauses: vec![[None, None]; MAX_PLY],
            root_completed_first: false,
            root_partial_best_move: None,
            root_partial_best_score: -INF,
            root_partial_pv: Vec::new(),
            book: None,
            stats: RainbowSearchStats::default(),
        }
    }

    pub fn stats(&self) -> RainbowSearchStats {
        self.stats
    }

    #[inline(always)]
    fn visit(&mut self, q: bool) -> bool {
        if self.aborted {
            return false;
        }
        if self.node_limit.is_some_and(|limit| self.nodes >= limit) {
            self.aborted = true;
            return false;
        }
        if (self.nodes & 1023) == 0
            && (self.stop.load(Ordering::Relaxed)
                || self.deadline.is_some_and(|d| Instant::now() >= d))
        {
            self.aborted = true;
            return false;
        }
        self.nodes += 1;
        if q {
            self.qnodes += 1;
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        p: &mut Position,
        depth: i32,
        ply: usize,
        mut alpha: i32,
        beta: i32,
        cdcl_hint: Option<Move>,
        pv: &mut Vec<Move>,
    ) -> i32 {
        if depth <= 0 && self.config.quiescence {
            return self.quiesce(p, ply, 0, alpha, beta, pv);
        }
        if !self.visit(false) {
            return 0;
        }
        let mut moves = p.legal_moves();
        if moves.is_empty() {
            return if p.is_in_check(p.side_to_move()) {
                -MATE + ply as i32
            } else {
                0
            };
        }
        if ply > 0 && is_draw(p, &self.history, 2) {
            return 0;
        }
        if ply >= MAX_PLY - 1 || depth <= 0 {
            return RainbowEval::evaluate_prism(p, 3, true)
                .score_stm
                .clamp(-MAX_EVAL, MAX_EVAL);
        }

        let key = tt_key(p, &self.history);
        let entry = self.config.tt.then(|| self.table.get(key)).flatten();
        if ply > 0
            && let Some(e) = entry
            && e.depth as i32 >= depth
        {
            let score = from_tt(e.score, ply);
            if e.bound == Bound::Exact
                || (e.bound == Bound::Lower && score >= beta)
                || (e.bound == Bound::Upper && score <= alpha)
            {
                if let Some(mv) = e.best
                    && moves.contains(&mv)
                {
                    pv.push(mv);
                }
                return score;
            }
        }

        if self.config.move_ordering {
            self.orderer
                .order(p, &mut moves, entry.and_then(|e| e.best), cdcl_hint, ply);
        }

        let original_alpha = alpha;
        let mut best = -INF;
        let mut best_move = None;
        let mut child = std::mem::take(&mut self.child_pvs[ply]);

        let use_cdcl = depth >= 3;
        if use_cdcl {
            self.parent_snapshots[ply] = *p;
        }
        let mut mate_count = 0usize;
        let mut cap_count = 0usize;

        for (index, mv) in moves.into_iter().enumerate() {
            let quiet = !is_capture(p, mv) && mv.promotion.is_none();
            let undo_pos = p.make_move(mv);

            if use_cdcl && mate_count > 0 {
                let parent_ref = &self.parent_snapshots[ply];
                let refuted_by = self.mate_clauses[ply]
                    .iter()
                    .take(mate_count)
                    .flatten()
                    .find(|cl| mate_clause_matches(parent_ref, cl, mv, p))
                    .map(|cl| cl.r);
                if let Some(r_mate) = refuted_by {
                    self.stats.cdcl_mate_prunes += 1;
                    p.unmake_move(mv, undo_pos);
                    let score = -MATE + (ply as i32 + 2);
                    if score > best {
                        best = score;
                        best_move = Some(mv);
                        pv.clear();
                        pv.push(mv);
                        pv.push(r_mate);
                    }
                    continue;
                }
            }

            let mut next_hint = None;
            if use_cdcl && cap_count > 0 {
                let parent_ref = &self.parent_snapshots[ply];
                if let Some(cl) = self.cap_clauses[ply]
                    .iter()
                    .take(cap_count)
                    .flatten()
                    .find(|cl| capture_clause_matches(parent_ref, cl, mv, p))
                {
                    self.stats.cdcl_capture_hints += 1;
                    next_hint = Some(cl.r);
                }
            }

            self.history.push(p.hash());
            child.clear();
            let score = if self.config.pvs && index > 0 && beta - alpha > 1 {
                let probe = -self.negamax(
                    p,
                    depth - 1,
                    ply + 1,
                    -alpha - 1,
                    -alpha,
                    next_hint,
                    &mut child,
                );
                if !self.aborted && probe > alpha && probe < beta {
                    child.clear();
                    -self.negamax(p, depth - 1, ply + 1, -beta, -alpha, next_hint, &mut child)
                } else {
                    probe
                }
            } else {
                -self.negamax(p, depth - 1, ply + 1, -beta, -alpha, next_hint, &mut child)
            };
            self.history.pop();

            if !self.aborted
                && use_cdcl
                && let Some(&ref_move) = child.first()
            {
                if score == -MATE + (ply as i32 + 2) && mate_count < 2 {
                    if let Some(cl) =
                        build_mate_clause(&self.parent_snapshots[ply], mv, p, ref_move)
                    {
                        self.mate_clauses[ply][mate_count] = Some(cl);
                        mate_count += 1;
                    }
                } else if score <= alpha
                    && cap_count < 2
                    && p.piece_at(ref_move.to).is_some()
                    && let Some(cl) =
                        build_capture_clause(&self.parent_snapshots[ply], mv, p, ref_move)
                {
                    self.cap_clauses[ply][cap_count] = Some(cl);
                    cap_count += 1;
                }
            }

            p.unmake_move(mv, undo_pos);
            if self.aborted {
                self.child_pvs[ply] = child;
                return 0;
            }
            if ply == 0 && index == 0 {
                self.root_completed_first = true;
            }
            if score > best {
                best = score;
                best_move = Some(mv);
                pv.clear();
                pv.push(mv);
                pv.extend_from_slice(&child);
                if ply == 0 {
                    self.root_partial_best_move = Some(mv);
                    self.root_partial_best_score = score;
                    self.root_partial_pv.clear();
                    self.root_partial_pv.extend_from_slice(pv);
                }
            }
            alpha = alpha.max(score);
            if alpha >= beta {
                if quiet {
                    self.orderer.record_cutoff(ply, mv, depth);
                }
                break;
            }
        }
        self.child_pvs[ply] = child;

        if self.config.tt {
            self.table.store(Entry {
                key,
                depth: depth as u8,
                score: to_tt(best, ply),
                bound: if best <= original_alpha {
                    Bound::Upper
                } else if best >= beta {
                    Bound::Lower
                } else {
                    Bound::Exact
                },
                best: best_move,
                generation: 0,
            });
        }
        best
    }

    fn quiesce(
        &mut self,
        p: &mut Position,
        ply: usize,
        qply: usize,
        mut alpha: i32,
        beta: i32,
        pv: &mut Vec<Move>,
    ) -> i32 {
        if !self.visit(true) {
            return 0;
        }
        let check = p.is_in_check(p.side_to_move());
        if ply > 0 && is_draw(p, &self.history, 2) {
            return 0;
        }

        let (mut best, mut moves) = if check {
            let evasions = p.legal_moves();
            if evasions.is_empty() {
                return -MATE + ply as i32;
            }
            if ply >= MAX_PLY - 1 {
                return RainbowEval::evaluate_prism(p, 3, false)
                    .score_stm
                    .clamp(-MAX_EVAL, MAX_EVAL);
            }
            (-INF, evasions)
        } else {
            let eval_out = RainbowEval::evaluate_prism(p, 3, qply == 0);
            if eval_out.stm_overloaded {
                self.stats.grassmann_overloads += 1;
            }
            let stand = eval_out.score_stm.clamp(-MAX_EVAL, MAX_EVAL);
            if ply >= MAX_PLY - 1 {
                return stand;
            }
            if stand >= beta {
                return if p.has_legal_move() { stand } else { 0 };
            }
            alpha = alpha.max(stand);

            let mut tacts = p.legal_tactical_moves();
            if tacts.is_empty() && !p.has_legal_move() {
                return 0;
            }
            if qply == 0 && eval_out.stm_hidden_king_xray {
                let opp_king = p.king_square(p.side_to_move().opposite());
                let king_lines = ALL_RAYS[opp_king as usize];
                for mv in p.legal_moves() {
                    if is_capture(p, mv) || mv.promotion.is_some() {
                        continue;
                    }
                    if (king_lines >> mv.from) & 1 != 0 {
                        let undo_pos = p.make_move(mv);
                        let gives_chk = p.is_in_check(p.side_to_move());
                        p.unmake_move(mv, undo_pos);
                        if gives_chk {
                            tacts.push(mv);
                            self.stats.resonance_extensions += 1;
                        }
                    }
                }
            }
            (stand, tacts)
        };

        if self.config.move_ordering {
            self.orderer.order(p, &mut moves, None, None, ply);
        }
        let mut child = std::mem::take(&mut self.child_pvs[ply]);
        for mv in moves {
            let undo_pos = p.make_move(mv);
            self.history.push(p.hash());
            child.clear();
            let score = -self.quiesce(p, ply + 1, qply + 1, -beta, -alpha, &mut child);
            self.history.pop();
            p.unmake_move(mv, undo_pos);

            if self.aborted {
                self.child_pvs[ply] = child;
                return 0;
            }
            if score > best {
                best = score;
                pv.clear();
                pv.push(mv);
                pv.extend_from_slice(&child);
            }
            alpha = alpha.max(score);
            if alpha >= beta {
                break;
            }
        }
        self.child_pvs[ply] = child;
        best
    }
}

impl SearchBackend for RainbowSearch {
    fn name(&self) -> &str {
        "rainbow"
    }

    fn stop_handle(&self) -> Arc<AtomicBool> {
        self.stop.clone()
    }

    fn clear(&mut self) {
        self.table.clear();
        self.orderer.clear();
        self.stats = RainbowSearchStats::default();
    }

    fn set_book(&mut self, book: Option<Arc<OpeningBook>>, seed: u64, plies: usize) {
        self.book = BookSetting::new(book, seed, plies);
    }

    fn rainbow_stats(&self) -> Option<RainbowSearchStats> {
        Some(self.stats)
    }

    fn search(
        &mut self,
        position: &mut Position,
        limits: SearchLimits,
        history: &[u64],
        report: &mut dyn FnMut(&SearchResult),
    ) -> Result<SearchResult, String> {
        let start = Instant::now();
        self.nodes = 0;
        self.qnodes = 0;
        self.aborted = false;
        self.stats = RainbowSearchStats::default();
        self.deadline = limits.time.map(|d| start + d);
        self.node_limit = limits.nodes;
        self.history.clear();
        self.history.extend_from_slice(history);
        self.history.push(position.hash());
        self.orderer.age();

        let root_out = RainbowEval::evaluate_prism(position, 3, true);
        self.stats.root_spectrum = root_out.spectrum;
        self.stats.pv_spectrum = root_out.spectrum;

        let legal = position.legal_moves();
        if legal.is_empty() {
            let res = SearchResult {
                best_move: None,
                score: if position.is_in_check(position.side_to_move()) {
                    -MATE
                } else {
                    0
                },
                depth: 0,
                nodes: 0,
                qnodes: 0,
                elapsed: start.elapsed(),
                pv: Vec::new(),
                stopped: false,
                hashfull: self.table.hashfull(),
                book_move: None,
            };
            report(&res);
            return Ok(res);
        }

        if let Some(res) = self
            .book
            .as_ref()
            .and_then(|b| b.probe(position, history.len(), &legal, start.elapsed()))
        {
            report(&res);
            return Ok(res);
        }

        let mut best_result = SearchResult {
            best_move: Some(legal[0]),
            score: root_out.score_stm.clamp(-MAX_EVAL, MAX_EVAL),
            depth: 0,
            nodes: 0,
            qnodes: 0,
            elapsed: start.elapsed(),
            pv: vec![legal[0]],
            stopped: false,
            hashfull: self.table.hashfull(),
            book_move: None,
        };

        let max_depth = limits.depth.clamp(1, 64);
        let mut pv = Vec::new();
        for depth in 1..=max_depth {
            pv.clear();
            self.root_completed_first = false;
            self.root_partial_best_move = None;
            self.root_partial_best_score = -INF;
            self.root_partial_pv.clear();

            let score = self.negamax(position, depth as i32, 0, -INF, INF, None, &mut pv);
            if self.aborted && depth > 1 {
                if self.root_completed_first
                    && let Some(partial_mv) = self.root_partial_best_move
                    && Some(partial_mv) != best_result.best_move
                {
                    self.stats.seam_rescues += 1;
                    best_result.best_move = Some(partial_mv);
                    best_result.score = self.root_partial_best_score;
                    best_result.pv = self.root_partial_pv.clone();
                }
                best_result.stopped = true;
                best_result.nodes = self.nodes;
                best_result.qnodes = self.qnodes;
                best_result.elapsed = start.elapsed();
                break;
            }
            if let Some(&mv) = pv.first() {
                let mut pv_pos = *position;
                if pv.iter().all(|&pmv| {
                    let ok = pv_pos.legal_moves().contains(&pmv);
                    if ok {
                        pv_pos.make_move(pmv);
                    }
                    ok
                }) {
                    self.stats.pv_spectrum =
                        RainbowEval::evaluate_prism(&pv_pos, 3, false).spectrum;
                }
                best_result = SearchResult {
                    best_move: Some(mv),
                    score,
                    depth,
                    nodes: self.nodes,
                    qnodes: self.qnodes,
                    elapsed: start.elapsed(),
                    pv: pv.clone(),
                    stopped: self.aborted,
                    hashfull: self.table.hashfull(),
                    book_move: None,
                };
                report(&best_result);
            }
            if self.aborted || score.abs() >= MATE - MAX_PLY as i32 {
                break;
            }
        }
        Ok(best_result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rainbow_search_finds_discovered_check_queen_win_at_depth_one() {
        let mut p = Position::from_fen("8/5pkp/8/2q5/3N4/8/1B3PPP/6K1 w - - 0 1").unwrap();
        let mut engine = RainbowSearch::new(SearchConfig {
            pvs: true,
            ..SearchConfig::default()
        });
        let res = engine
            .search(
                &mut p,
                SearchLimits {
                    depth: 1,
                    nodes: None,
                    time: None,
                },
                &[],
                &mut |_| {},
            )
            .unwrap();
        let best = res.best_move.unwrap().to_string();
        assert!(matches!(best.as_str(), "d4e6" | "d4b3"), "got {best}");
        assert!(res.score > 500, "got {}", res.score);
    }
}
