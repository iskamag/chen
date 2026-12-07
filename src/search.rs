//! Fail-soft negamax baseline with independently switchable search features.
use crate::{
    core::{Move, Piece, Position},
    eval::{Evaluator, VALUES},
    opening::{BookMove, OpeningBook, book_result},
    tt::{Bound, Entry, TranspositionTable},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
pub const MATE: i32 = 30_000;
pub const MAX_EVAL: i32 = 29_000;
pub(crate) const INF: i32 = 32_000;
pub(crate) const MAX_PLY: usize = 128;

#[derive(Clone, Debug)]
pub struct SearchConfig {
    pub tt: bool,
    pub quiescence: bool,
    pub move_ordering: bool,
    /// Scout later moves and re-search only an improving, non-cutting probe.
    pub pvs: bool,
    /// Initial iterative-deepening half-window in cp; zero keeps full windows.
    pub aspiration_window: u16,
    pub hash_mb: usize,
}
impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            tt: true,
            quiescence: true,
            move_ordering: true,
            pvs: false,
            aspiration_window: 0,
            hash_mb: 16,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SearchStats {
    pub pvs_probes: u64,
    pub pvs_researches: u64,
    pub aspiration_retries: u64,
}
#[derive(Clone, Debug)]
pub struct SearchLimits {
    pub depth: u8,
    pub nodes: Option<u64>,
    pub time: Option<Duration>,
}
impl Default for SearchLimits {
    fn default() -> Self {
        Self {
            depth: 64,
            nodes: None,
            time: None,
        }
    }
}
#[derive(Clone, Debug)]
pub struct SearchResult {
    pub best_move: Option<Move>,
    pub score: i32,
    pub depth: u8,
    pub nodes: u64,
    pub qnodes: u64,
    pub elapsed: Duration,
    pub pv: Vec<Move>,
    pub stopped: bool,
    pub hashfull: usize,
    /// Set when an opening book supplied `best_move` instead of search.
    pub book_move: Option<BookMove>,
}
impl SearchResult {
    pub fn nps(&self) -> u64 {
        (self.nodes as f64 / self.elapsed.as_secs_f64().max(0.000001)) as u64
    }
    pub fn uci_info(&self) -> String {
        let score = if self.score.abs() >= MATE - MAX_PLY as i32 {
            let plies = MATE - self.score.abs();
            format!("mate {}", self.score.signum() * ((plies + 1) / 2))
        } else {
            format!("cp {}", self.score)
        };
        let book = if self.book_move.is_some() {
            " book"
        } else {
            ""
        };
        format!(
            "info depth {}{} score {} nodes {} nps {} hashfull {} time {} pv {}",
            self.depth,
            book,
            score,
            self.nodes,
            self.nps(),
            self.hashfull,
            self.elapsed.as_millis(),
            self.pv
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(" ")
        )
    }
}
pub(crate) struct BookSetting {
    book: Arc<OpeningBook>,
    max_plies: usize,
    seed: u64,
}
impl BookSetting {
    pub(crate) fn new(book: Option<Arc<OpeningBook>>, seed: u64, max_plies: usize) -> Option<Self> {
        book.map(|book| Self {
            book,
            max_plies: max_plies.clamp(1, 64),
            seed,
        })
    }
    pub(crate) fn probe(
        &self,
        p: &Position,
        plies: usize,
        legal: &[Move],
        elapsed: Duration,
    ) -> Option<SearchResult> {
        if plies < self.max_plies
            && let Some(entry) = self.book.probe(p, plies, self.seed)
            && legal.contains(&entry.mv)
        {
            let mut result = book_result(entry);
            result.elapsed = elapsed;
            return Some(result);
        }
        None
    }
}
pub(crate) struct MoveOrderer {
    killers: [[Option<Move>; 2]; MAX_PLY],
    quiet_history: [[i32; 64]; 64],
    scratch: Vec<(i32, usize, Move)>,
}
impl MoveOrderer {
    pub(crate) fn new() -> Self {
        Self {
            killers: [[None; 2]; MAX_PLY],
            quiet_history: [[0; 64]; 64],
            scratch: Vec::with_capacity(64),
        }
    }
    pub(crate) fn clear(&mut self) {
        self.killers = [[None; 2]; MAX_PLY];
        self.quiet_history = [[0; 64]; 64];
    }
    pub(crate) fn age(&mut self) {
        self.killers = [[None; 2]; MAX_PLY];
        for row in &mut self.quiet_history {
            for cell in row {
                *cell /= 4;
            }
        }
    }
    pub(crate) fn record_cutoff(&mut self, ply: usize, mv: Move, depth: i32) {
        let slot = ply.min(MAX_PLY - 1);
        if self.killers[slot][0] != Some(mv) {
            self.killers[slot][1] = self.killers[slot][0];
            self.killers[slot][0] = Some(mv);
        }
        let h = &mut self.quiet_history[mv.from as usize][mv.to as usize];
        *h = (*h + depth * depth).min(600_000);
    }
    pub(crate) fn order(
        &mut self,
        p: &Position,
        moves: &mut [Move],
        hash_move: Option<Move>,
        priority_move: Option<Move>,
        ply: usize,
    ) {
        if moves.len() < 2 {
            return;
        }
        let killers = self.killers[ply.min(MAX_PLY - 1)];
        self.scratch.clear();
        for (index, &mv) in moves.iter().enumerate() {
            let score = if Some(mv) == priority_move {
                2_200_000
            } else if Some(mv) == hash_move {
                2_000_000
            } else if is_capture(p, mv) {
                let victim = p
                    .piece_at(mv.to)
                    .map_or(100, |(_, piece)| VALUES[piece.index()]);
                let attacker = p
                    .piece_at(mv.from)
                    .map_or(0, |(_, piece)| VALUES[piece.index()]);
                1_000_000 + victim * 10 - attacker
                    + mv.promotion.map_or(0, |piece| VALUES[piece.index()])
            } else if let Some(promo) = mv.promotion {
                900_000 + VALUES[promo.index()]
            } else if killers[0] == Some(mv) {
                800_000
            } else if killers[1] == Some(mv) {
                700_000
            } else {
                self.quiet_history[mv.from as usize][mv.to as usize]
            };
            self.scratch.push((-score, index, mv));
        }
        self.scratch
            .sort_unstable_by_key(|&(score, index, _)| (score, index));
        for (mv, &(_, _, ordered)) in moves.iter_mut().zip(&self.scratch) {
            *mv = ordered;
        }
    }
}
pub(crate) fn is_capture(p: &Position, mv: Move) -> bool {
    p.piece_at(mv.to).is_some()
        || (p
            .piece_at(mv.from)
            .is_some_and(|(_, piece)| piece == Piece::Pawn)
            && mv.from % 8 != mv.to % 8)
}
pub(crate) fn is_draw(p: &Position, history: &[u64], min_reps: usize) -> bool {
    p.halfmove_clock() >= 100
        || p.insufficient_material()
        || history
            .iter()
            .rev()
            .take(p.halfmove_clock() as usize + 1)
            .filter(|&&h| h == p.hash())
            .count()
            >= min_reps
}
// Draw context is mixed into TT identity; entries cannot cross different game histories.
pub(crate) fn tt_key(p: &Position, history: &[u64]) -> u64 {
    history
        .iter()
        .rev()
        .take(p.halfmove_clock() as usize + 1)
        .fold(
            p.hash() ^ (p.halfmove_clock() as u64).wrapping_mul(0x9e3779b97f4a7c15),
            |acc, h| acc.rotate_left(7) ^ h.wrapping_mul(0x517cc1b727220a95),
        )
}
pub struct Searcher {
    config: SearchConfig,
    evaluator: Box<dyn Evaluator>,
    table: TranspositionTable,
    stop: Arc<AtomicBool>,
    started: Instant,
    limits: SearchLimits,
    nodes: u64,
    qnodes: u64,
    aborted: bool,
    history: Vec<u64>,
    orderer: MoveOrderer,
    child_pvs: [Vec<Move>; MAX_PLY],
    stats: SearchStats,
    book: Option<BookSetting>,
}
impl Searcher {
    pub fn new(evaluator: Box<dyn Evaluator>, config: SearchConfig) -> Self {
        let table = TranspositionTable::new(config.hash_mb);
        Self {
            config,
            evaluator,
            table,
            stop: Arc::new(AtomicBool::new(false)),
            started: Instant::now(),
            limits: SearchLimits::default(),
            nodes: 0,
            qnodes: 0,
            aborted: false,
            history: Vec::new(),
            orderer: MoveOrderer::new(),
            child_pvs: std::array::from_fn(|_| Vec::new()),
            stats: SearchStats::default(),
            book: None,
        }
    }
    pub fn config(&self) -> &SearchConfig {
        &self.config
    }
    pub fn stats(&self) -> SearchStats {
        self.stats
    }
    /// Policy changes invalidate scores and ordering state from earlier experiments.
    pub fn set_config(&mut self, config: SearchConfig) {
        if config.hash_mb != self.config.hash_mb {
            self.table = TranspositionTable::new(config.hash_mb);
        }
        self.config = config;
        self.clear();
    }
    pub fn set_evaluator(&mut self, evaluator: Box<dyn Evaluator>) {
        self.evaluator = evaluator;
        self.clear();
    }
    fn static_eval(&mut self, position: &Position) -> i32 {
        self.evaluator.evaluate(position).clamp(-MAX_EVAL, MAX_EVAL)
    }
    pub fn stop_handle(&self) -> Arc<AtomicBool> {
        self.stop.clone()
    }
    /// Enable the opening book, or disable it with `None`. `seed` of zero picks
    /// the most common book move; any other seed varies the choice per game.
    pub fn set_book(&mut self, book: Option<Arc<OpeningBook>>, seed: u64, max_plies: usize) {
        self.book = BookSetting::new(book, seed, max_plies);
    }
    pub fn book_enabled(&self) -> bool {
        self.book.is_some()
    }
    pub fn clear(&mut self) {
        self.table.clear();
        self.orderer.clear();
    }
    pub fn evaluator_name(&self) -> &'static str {
        self.evaluator.name()
    }
    /// History contains previous positions only; the current root is appended here.
    pub fn search(
        &mut self,
        p: &mut Position,
        limits: SearchLimits,
        history: &[u64],
        mut report: impl FnMut(&SearchResult),
    ) -> SearchResult {
        self.started = Instant::now();
        self.limits = limits;
        self.nodes = 0;
        self.qnodes = 0;
        self.aborted = false;
        self.stats = SearchStats::default();
        // The caller clears the stop flag before starting a job, avoiding a startup race.
        self.history = history.to_vec();
        self.history.push(p.hash());
        self.evaluator.reset(p);
        self.table.new_search();
        let moves = p.legal_moves();
        let mut result = SearchResult {
            best_move: moves.first().copied(),
            score: if moves.is_empty() && p.is_in_check(p.side_to_move()) {
                -MATE
            } else {
                0
            },
            depth: 0,
            nodes: 0,
            qnodes: 0,
            elapsed: Duration::ZERO,
            pv: moves.first().copied().into_iter().collect(),
            stopped: false,
            hashfull: 0,
            book_move: None,
        };
        if !moves.is_empty() {
            // History is previous positions only; its length is the ply count.
            if let Some(result) = self
                .book
                .as_ref()
                .and_then(|b| b.probe(p, history.len(), &moves, Duration::ZERO))
            {
                report(&result);
                return result;
            }
            for depth in 1..=self.limits.depth.clamp(1, 64) {
                let mut delta = if depth > 1 && self.config.aspiration_window > 0 {
                    i32::from(self.config.aspiration_window).min(INF)
                } else {
                    2 * INF
                };
                // Keep the previous completed score as the centre. Both sides
                // widen geometrically, eventually reaching the full window.
                // Failed windows and interrupted retries never publish a depth.
                let (score, pv) = loop {
                    let alpha = (result.score - delta).max(-INF);
                    let beta = (result.score + delta).min(INF);
                    let mut pv = Vec::new();
                    let score = self.negamax(p, depth as i32, 0, alpha, beta, &mut pv);
                    if self.aborted || (score > alpha && score < beta) {
                        break (score, pv);
                    }
                    self.stats.aspiration_retries += 1;
                    delta = (delta * 2).min(2 * INF);
                };
                if self.aborted {
                    break;
                }
                result.score = score;
                result.depth = depth;
                if let Some(mv) = pv.first() {
                    result.best_move = Some(*mv);
                    result.pv = pv;
                }
                result.nodes = self.nodes;
                result.qnodes = self.qnodes;
                result.elapsed = self.started.elapsed();
                result.hashfull = self.table.hashfull();
                report(&result);
                if score.abs() >= MATE - MAX_PLY as i32 {
                    break;
                }
            }
        }
        result.nodes = self.nodes;
        result.qnodes = self.qnodes;
        result.elapsed = self.started.elapsed();
        result.stopped = self.aborted;
        result
    }
    fn visit(&mut self, q: bool) -> bool {
        if self.stop.load(Ordering::Relaxed)
            || self.limits.nodes.is_some_and(|n| self.nodes >= n)
            || (self.nodes & 255 == 0
                && self
                    .limits
                    .time
                    .is_some_and(|t| self.started.elapsed() >= t))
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
    fn ordered(&mut self, p: &Position, moves: &mut [Move], hash_move: Option<Move>, ply: usize) {
        if self.config.move_ordering {
            self.orderer.order(p, moves, hash_move, None, ply);
        }
    }
    fn negamax(
        &mut self,
        p: &mut Position,
        depth: i32,
        ply: usize,
        mut alpha: i32,
        beta: i32,
        pv: &mut Vec<Move>,
    ) -> i32 {
        if depth <= 0 && self.config.quiescence {
            return self.quiesce(p, ply, alpha, beta, pv);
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
        if is_draw(p, &self.history, 3) {
            return 0;
        }
        if ply >= MAX_PLY - 1 || depth <= 0 {
            return self.static_eval(p);
        }
        let key = tt_key(p, &self.history);
        let entry = if self.config.tt {
            self.table.get(key)
        } else {
            None
        };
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
        self.ordered(p, &mut moves, entry.and_then(|e| e.best), ply);
        let original_alpha = alpha;
        let mut best = -INF;
        let mut best_move = None;
        let mut child = std::mem::take(&mut self.child_pvs[ply]);
        for (index, mv) in moves.into_iter().enumerate() {
            let quiet = !is_capture(p, mv) && mv.promotion.is_none();
            let undo = p.make_move(mv);
            self.evaluator.after_make(p, mv);
            self.history.push(p.hash());
            child.clear();
            let score = if self.config.pvs && index > 0 && beta - alpha > 1 {
                self.stats.pvs_probes += 1;
                let probe = -self.negamax(p, depth - 1, ply + 1, -alpha - 1, -alpha, &mut child);
                if !self.aborted && probe > alpha && probe < beta {
                    self.stats.pvs_researches += 1;
                    child.clear();
                    -self.negamax(p, depth - 1, ply + 1, -beta, -alpha, &mut child)
                } else {
                    probe
                }
            } else {
                -self.negamax(p, depth - 1, ply + 1, -beta, -alpha, &mut child)
            };
            self.history.pop();
            p.unmake_move(mv, undo);
            self.evaluator.after_unmake(p, mv);
            if self.aborted {
                self.child_pvs[ply] = child;
                return 0;
            }
            if score > best {
                best = score;
                best_move = Some(mv);
                pv.clear();
                pv.push(mv);
                pv.extend_from_slice(&child);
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
        mut alpha: i32,
        beta: i32,
        pv: &mut Vec<Move>,
    ) -> i32 {
        if !self.visit(true) {
            return 0;
        }
        let check = p.is_in_check(p.side_to_move());
        let mut moves = if check {
            p.legal_moves()
        } else {
            p.legal_tactical_moves()
        };
        if moves.is_empty() && (check || !p.has_legal_move()) {
            return if check { -MATE + ply as i32 } else { 0 };
        }
        if is_draw(p, &self.history, 3) {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return self.static_eval(p);
        }
        let mut best = if check { -INF } else { self.static_eval(p) };
        if !check {
            if best >= beta {
                return best;
            }
            alpha = alpha.max(best);
        }
        self.ordered(p, &mut moves, None, ply);
        let mut child = std::mem::take(&mut self.child_pvs[ply]);
        for mv in moves {
            let undo = p.make_move(mv);
            self.evaluator.after_make(p, mv);
            self.history.push(p.hash());
            child.clear();
            let score = -self.quiesce(p, ply + 1, -beta, -alpha, &mut child);
            self.history.pop();
            p.unmake_move(mv, undo);
            self.evaluator.after_unmake(p, mv);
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
pub(crate) fn to_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE - MAX_PLY as i32 {
        score + ply as i32
    } else if score <= -MATE + MAX_PLY as i32 {
        score - ply as i32
    } else {
        score
    }
}
pub(crate) fn from_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE - MAX_PLY as i32 {
        score - ply as i32
    } else if score <= -MATE + MAX_PLY as i32 {
        score + ply as i32
    } else {
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::{Material, Tapered};

    #[test]
    fn quiescence_preserves_terminals_and_quiet_check_evasions() {
        for (fen, expected) in [
            ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", Some(0)),
            ("7k/6Q1/6K1/8/8/8/8/8 b - - 100 1", Some(-MATE + 3)),
            ("7k/8/8/8/8/8/1P6/r6K w - - 0 1", None),
        ] {
            let mut p = Position::from_fen(fen).unwrap();
            let original = p;
            let mut s = Searcher::new(Box::new(Tapered), SearchConfig::default());
            s.history.push(p.hash());
            let mut pv = Vec::new();
            let score = s.quiesce(&mut p, 3, -INF, INF, &mut pv);
            if let Some(expected) = expected {
                assert_eq!(score, expected);
                assert!(pv.is_empty());
            } else {
                assert!(p.is_in_check(p.side_to_move()));
                assert!(p.legal_tactical_moves().is_empty());
                assert!(score > -MATE + MAX_PLY as i32);
                assert!(p.legal_moves().contains(&pv[0]));
            }
            assert_eq!(p, original);
            assert_eq!(s.history, vec![p.hash()]);
        }
    }

    // Exhaustive finite-horizon oracle: no ordering, TT, PVS or alpha-beta.
    fn exhaustive(p: &mut Position, depth: i32, ply: i32) -> i32 {
        let moves = p.legal_moves();
        if moves.is_empty() {
            return if p.is_in_check(p.side_to_move()) {
                -MATE + ply
            } else {
                0
            };
        }
        if p.halfmove_clock() >= 100 || p.insufficient_material() {
            return 0;
        }
        if depth == 0 {
            return Material.evaluate(p);
        }
        moves
            .into_iter()
            .map(|mv| {
                let undo = p.make_move(mv);
                let value = -exhaustive(p, depth - 1, ply + 1);
                p.unmake_move(mv, undo);
                value
            })
            .max()
            .unwrap()
    }

    #[test]
    fn pvs_windows_match_exhaustive_bounds_and_original_tt_tags() {
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "4k3/8/2n5/8/3N4/8/4P3/4K3 w - - 0 1",
            "7k/P7/8/8/8/8/8/7K w - - 0 1",
        ] {
            let mut p = Position::from_fen(fen).unwrap();
            let before = p;
            let true_value = exhaustive(&mut p, 2, 0);
            for pvs in [false, true] {
                for ordering in [false, true] {
                    for (alpha, beta, bound) in [
                        (-INF, INF, Bound::Exact),
                        (true_value - 2, true_value - 1, Bound::Lower),
                        (true_value + 1, true_value + 2, Bound::Upper),
                        (true_value, true_value + 1, Bound::Upper),
                    ] {
                        let mut s = Searcher::new(
                            Box::new(Material),
                            SearchConfig {
                                pvs,
                                move_ordering: ordering,
                                quiescence: false,
                                hash_mb: 1,
                                ..SearchConfig::default()
                            },
                        );
                        s.history.push(p.hash());
                        let mut pv = Vec::new();
                        let value = s.negamax(&mut p, 2, 0, alpha, beta, &mut pv);
                        assert_eq!(p, before);
                        match bound {
                            Bound::Exact => assert_eq!(value, true_value),
                            Bound::Lower => assert!(beta <= value && value <= true_value),
                            Bound::Upper => assert!(true_value <= value && value <= alpha),
                        }
                        assert_eq!(s.table.get(tt_key(&p, &s.history)).unwrap().bound, bound);
                        if bound == Bound::Exact {
                            let undo = p.make_move(pv[0]);
                            assert_eq!(-exhaustive(&mut p, 1, 1), true_value);
                            p.unmake_move(pv[0], undo);
                        }
                        for mv in pv {
                            assert!(p.legal_moves().contains(&mv));
                            p.make_move(mv);
                        }
                        p = before;
                    }
                }
            }
        }
    }

    #[test]
    fn aspiration_retry_abort_does_not_publish_failed_window() {
        let config = SearchConfig {
            pvs: true,
            aspiration_window: 1,
            hash_mb: 1,
            ..SearchConfig::default()
        };
        let limits = SearchLimits {
            depth: 1,
            nodes: None,
            time: None,
        };
        let mut p = Position::startpos();
        let before = p;
        // Determine the exact boundary after one completed failed aspiration
        // attempt. The next retry must hit its node limit before visiting a node.
        let mut scout = Searcher::new(Box::new(Tapered), config.clone());
        let first = scout.search(&mut p, limits, &[], |_| {});
        let mut pv = Vec::new();
        let value = scout.negamax(&mut p, 2, 0, first.score - 1, first.score + 1, &mut pv);
        assert!(value < first.score);
        let budget = scout.nodes;
        let mut s = Searcher::new(Box::new(Tapered), config);
        let mut publications = Vec::new();
        let stopped = s.search(
            &mut p,
            SearchLimits {
                depth: 3,
                nodes: Some(budget),
                time: None,
            },
            &[],
            |r| publications.push((r.depth, r.score, r.pv.clone())),
        );
        assert!(stopped.stopped);
        assert_eq!(stopped.nodes, budget);
        assert_eq!(
            (stopped.depth, stopped.score, stopped.pv),
            (first.depth, first.score, first.pv)
        );
        assert_eq!(publications.len(), 1);
        assert_eq!(s.stats.aspiration_retries, 1);
        assert_eq!(p, before);
        assert_eq!(s.history, vec![p.hash()]);
    }

    #[test]
    fn cached_mate_distance_rebases_at_another_ply() {
        assert_eq!(from_tt(to_tt(MATE - 7, 3), 5), MATE - 9);
        assert_eq!(from_tt(to_tt(-MATE + 7, 3), 5), -MATE + 9);
        for score in [-100, 0, 100] {
            assert_eq!(from_tt(to_tt(score, 3), 5), score);
        }
    }
}
