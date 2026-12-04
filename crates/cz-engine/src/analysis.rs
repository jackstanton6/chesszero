//! Analysis API: what the app's "thinking panel" shows.
//!
//! # One tree, batched
//!
//! Self-play keeps the GPU busy by running hundreds of games, one leaf each per batch.
//! The app has *one* position, so [`Engine::analyse`] gathers up to
//! [`EngineOptions::batch_size`] leaves from the *same* tree before each network call.
//! What stops every selection in a batch from walking down the same path is **virtual
//! loss** (`SearchConfig::virtual_loss`): `select_leaf` counts each in-flight visit as a
//! lost one, so the next selection sees that line as temporarily worse and explores
//! elsewhere. The price: the later leaves in a batch are chosen with slightly stale
//! statistics, so bigger batches search a little less sharply per node. If a selection
//! lands on a leaf that is already waiting for the network (a "collision"), the batch
//! is cut short there (Leela does the same).
//!
//! # Reporting
//!
//! Lines are root moves sorted by visits (the move the search trusts most comes first);
//! values are averaged over each move's subtree and shown from White's point of view.
//! MCTS has no iterative-deepening depth, so `depth` is the average depth of the leaves
//! evaluated so far and `seldepth` the deepest one (Leela's convention).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use cozy_chess::{Color, Move};
use cz_chess::Position;
use cz_infer::{NetBackend, NetEvaluator};
use cz_mcts::tree::NodeId;
use cz_mcts::{Evaluator, LeafRequest, Proven, Search, SearchConfig};
use serde::{Deserialize, Serialize};

use crate::eval::q_to_centipawns;

/// When to stop searching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchLimit {
    /// Stop once the root has this many visits (including visits reused from the
    /// previous search, as in Leela's `go nodes`).
    Nodes(u64),
    TimeMs(u64),
    /// Until [`StopHandle::stop`] is called (analysis mode).
    Infinite,
}

/// "Analyse this position."
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisRequest {
    /// Start position (FEN) plus the moves played since (UCI), so repetitions are known.
    pub fen: String,
    pub moves: Vec<String>,
    pub limit: SearchLimit,
    /// Number of principal variations to report (1-5).
    pub multipv: u8,
}

/// One principal variation.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PvLine {
    /// Moves in UCI, starting with the candidate move.
    pub moves: Vec<String>,
    /// Visits of the first move (MCTS "confidence").
    pub visits: u64,
    /// W/D/L from White's view (the app always shows White's perspective).
    pub wdl_white: [f32; 3],
    /// Centipawns from White's view (see `eval`).
    pub cp_white: i32,
}

/// A progress report, emitted a few times per second while searching.
#[derive(Debug, Clone, PartialEq, Serialize, Default)]
pub struct AnalysisInfo {
    pub lines: Vec<PvLine>,
    /// Visits at the root.
    pub nodes: u64,
    /// New visits per second in this search.
    pub nodes_per_sec: u64,
    /// MCTS has no fixed depth: report the average depth of the evaluated leaves and the
    /// maximum depth reached ("seldepth"), as Leela does.
    pub depth: u32,
    pub seldepth: u32,
    pub time_ms: u64,
    /// Raw network policy at the root (UCI move, probability), sorted descending; this
    /// feeds the policy heatmap / arrows overlay. Empty for a finished game.
    pub raw_policy: Vec<(String, f32)>,
}

/// The network's unsearched view of a position: (move, probability) best first, and
/// W/D/L from White's view.
pub type RawEval = (Vec<(String, f32)>, [f32; 3]);

/// Errors from a request (bad input; the network itself panics on failure, see
/// `cz_infer::NetEvaluator`).
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum EngineError {
    #[error("{0}")]
    BadPosition(String),
}

/// Cross-thread "stop searching" switch for one [`Engine`].
#[derive(Debug, Clone, Default)]
pub struct StopHandle(Arc<AtomicBool>);

impl StopHandle {
    pub fn stop(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    /// Clear a stop request. Call it *before* handing a new search to the engine
    /// thread, so a stop that was meant for an earlier search cannot end this one.
    pub fn reset(&self) {
        self.0.store(false, Ordering::Relaxed);
    }

    pub fn is_stopped(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// Search settings for play and analysis.
#[derive(Debug, Clone)]
pub struct EngineOptions {
    /// Same PUCT settings as gating matches (`chesszero.loop.search_settings`):
    /// FPU reduction 0.3 at every node, dynamic FPU, no root noise.
    pub search: SearchConfig,
    /// Leaves gathered from the tree per network call (see the module docs).
    pub batch_size: usize,
    /// Softmax temperature on the policy logits (1.0 = as trained).
    pub policy_softmax_temp: f32,
    /// Minimum time between two `on_info` calls (200 ms = 5 per second).
    pub info_interval: Duration,
    /// Stop growing the tree beyond this many nodes (~40 bytes each), so infinite
    /// analysis cannot exhaust memory.
    pub max_tree_nodes: usize,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            search: SearchConfig {
                root_fpu_reduction: 0.3,
                dynamic_fpu: true,
                dirichlet_epsilon: 0.0,
                virtual_loss: 1,
                ..SearchConfig::default()
            },
            batch_size: 16,
            policy_softmax_temp: 1.0,
            info_interval: Duration::from_millis(200),
            max_tree_nodes: 20_000_000,
        }
    }
}

/// The search tree kept between calls, so the next move starts from the subtree the
/// last search already built (tree reuse).
struct Kept {
    fen: String,
    moves: Vec<String>,
    search: Search<Position>,
}

/// A loaded network plus search state, used for one game or analysis board.
pub struct Engine {
    evaluator: NetEvaluator<Box<dyn NetBackend>>,
    pub options: EngineOptions,
    stop: StopHandle,
    kept: Option<Kept>,
}

/// Running depth statistics of evaluated leaves.
#[derive(Default)]
struct Depths {
    sum: u64,
    count: u64,
    max: u32,
}

impl Engine {
    pub fn new(backend: Box<dyn NetBackend>) -> Self {
        Self::with_options(backend, EngineOptions::default())
    }

    pub fn with_options(backend: Box<dyn NetBackend>, options: EngineOptions) -> Self {
        Self {
            evaluator: NetEvaluator::new(backend, options.policy_softmax_temp),
            options,
            stop: StopHandle::default(),
            kept: None,
        }
    }

    /// A handle another thread can use to stop a running [`Engine::analyse`].
    pub fn stop_handle(&self) -> StopHandle {
        self.stop.clone()
    }

    /// Ask a running `analyse` to stop (same as `stop_handle().stop()`).
    pub fn stop(&self) {
        self.stop.stop();
    }

    /// Forget the kept tree (e.g. when a new game starts).
    pub fn clear_tree(&mut self) {
        self.kept = None;
    }

    /// Search until `req.limit`, a stop request or a proven result, calling `on_info`
    /// at most every `options.info_interval`. Returns the final info: its first line's
    /// first move is the best move (no lines if the game is already over).
    ///
    /// A stop requested *before* the call also ends it at once; the flag is cleared
    /// when `analyse` returns.
    pub fn analyse(
        &mut self,
        req: &AnalysisRequest,
        on_info: &mut dyn FnMut(&AnalysisInfo),
    ) -> Result<AnalysisInfo, EngineError> {
        let result = self.analyse_inner(req, on_info);
        self.stop.reset();
        result
    }

    fn analyse_inner(
        &mut self,
        req: &AnalysisRequest,
        on_info: &mut dyn FnMut(&AnalysisInfo),
    ) -> Result<AnalysisInfo, EngineError> {
        let (root, root_moves) = position_after(&req.fen, &req.moves)?;
        self.evaluator.policy_softmax_temp = self.options.policy_softmax_temp;
        let mut search = self.take_search(req, &root_moves, &root);
        let multipv = req.multipv.clamp(1, 5) as usize;
        let start = Instant::now();
        let start_visits = search.tree.root().visits as u64;
        let root_ply = root.ply();
        let mut depths = Depths::default();
        let mut last_info = Instant::now();

        if root.outcome().is_none() {
            while !self.done(&search, req.limit, start) {
                let remaining = match req.limit {
                    // done() guarantees visits < n here
                    SearchLimit::Nodes(n) => (n - search.tree.root().visits as u64) as usize,
                    _ => usize::MAX,
                };
                self.step(&mut search, remaining, root_ply, &mut depths);
                if last_info.elapsed() >= self.options.info_interval {
                    last_info = Instant::now();
                    on_info(&report(
                        &search,
                        &root,
                        multipv,
                        start_visits,
                        start,
                        &depths,
                    ));
                }
            }
        }
        let info = report(&search, &root, multipv, start_visits, start, &depths);
        self.kept = Some(Kept {
            fen: req.fen.clone(),
            moves: req.moves.clone(),
            search,
        });
        Ok(info)
    }

    /// Sample a move from the last search's root visits: temperature 0 = the most
    /// visited move; 1 = proportional to visits (opening variety in engine matches).
    /// `None` before any search or when the game is over.
    pub fn choose_move(&self, temperature: f32, rng: &mut impl rand::Rng) -> Option<String> {
        let kept = self.kept.as_ref()?;
        if kept.search.tree.children(0).is_empty() {
            return None;
        }
        let mv = kept.search.choose_move(temperature, rng);
        Some(kept.search.root_position.to_uci(mv))
    }

    /// The last search's best move: a proven win if there is one, else the most visited.
    /// `None` before any search or when the game is over.
    pub fn best_move(&self) -> Option<String> {
        use rand::SeedableRng;
        // Temperature 0 never draws a random number; the generator is a formality.
        self.choose_move(0.0, &mut rand::rngs::StdRng::seed_from_u64(0))
    }

    /// The raw network policy and value of one position, without search (the policy
    /// overlay). Returns (moves with probabilities, sorted descending; WDL from White's
    /// view). Empty moves for a finished game.
    pub fn raw_policy(&mut self, fen: &str, moves: &[String]) -> Result<RawEval, EngineError> {
        let (pos, _) = position_after(fen, moves)?;
        self.evaluator.policy_softmax_temp = self.options.policy_softmax_temp;
        if pos.outcome().is_some() {
            return Ok((Vec::new(), [0.0, 1.0, 0.0]));
        }
        let eval = self
            .evaluator
            .evaluate(std::slice::from_ref(&pos))
            .pop()
            .expect("one evaluation per position");
        let mut policy: Vec<(String, f32)> = pos
            .legal_moves()
            .into_iter()
            .zip(eval.priors)
            .map(|(mv, p)| (pos.to_uci(mv), p))
            .collect();
        policy.sort_by(|a, b| b.1.total_cmp(&a.1));
        let w = eval.wdl;
        Ok((
            policy,
            white_view([w.win, w.draw, w.loss], pos.side_to_move()),
        ))
    }

    /// Reuse the kept tree if `req` continues the kept game (same start, the old moves
    /// are a prefix of the new ones); otherwise start a fresh tree.
    fn take_search(
        &mut self,
        req: &AnalysisRequest,
        root_moves: &[Move],
        root: &Position,
    ) -> Search<Position> {
        if let Some(kept) = self.kept.take()
            && kept.fen == req.fen
            && req.moves.starts_with(&kept.moves)
        {
            let mut search = kept.search;
            for &mv in &root_moves[kept.moves.len()..] {
                search.advance(mv);
            }
            search.config = self.options.search.clone();
            return search;
        }
        Search::new(root.clone(), self.options.search.clone())
    }

    fn done(&self, search: &Search<Position>, limit: SearchLimit, start: Instant) -> bool {
        let root = search.tree.root();
        // A proven result (a forced mate found) cannot change: more search adds nothing.
        if self.stop.is_stopped()
            || search.tree.nodes.len() >= self.options.max_tree_nodes
            || root.proven != Proven::Unknown
        {
            return true;
        }
        match limit {
            SearchLimit::Nodes(n) => root.visits as u64 >= n,
            SearchLimit::TimeMs(ms) => start.elapsed() >= Duration::from_millis(ms),
            SearchLimit::Infinite => false,
        }
    }

    /// Gather one batch of leaves (at most `remaining`), evaluate them in one network
    /// call, and back the results up.
    fn step(
        &mut self,
        search: &mut Search<Position>,
        remaining: usize,
        root_ply: usize,
        depths: &mut Depths,
    ) {
        let want = self.options.batch_size.clamp(1, remaining.max(1));
        let mut leaves: Vec<LeafRequest<Position>> = Vec::with_capacity(want);
        let mut terminal_visits = 0;
        // Bounded, so a tree where most selections end in a known result (backed up
        // at once instead of returning a leaf) still comes back to check the limits.
        for _ in 0..want * 4 {
            if leaves.len() + terminal_visits >= want {
                break;
            }
            match search.select_leaf() {
                Some(leaf) if leaves.iter().any(|l| l.node == leaf.node) => {
                    search.cancel(&leaf); // collision: the batch is as wide as it gets
                    break;
                }
                Some(leaf) => leaves.push(leaf),
                None => terminal_visits += 1,
            }
        }
        if leaves.is_empty() {
            return;
        }
        let positions: Vec<Position> = leaves.iter().map(|l| l.position.clone()).collect();
        let evals = self.evaluator.evaluate(&positions);
        for (leaf, eval) in leaves.iter().zip(&evals) {
            let d = (leaf.position.ply() - root_ply) as u32;
            depths.sum += d as u64;
            depths.count += 1;
            depths.max = depths.max.max(d);
            search.apply(leaf, eval);
        }
    }
}

/// Parse `fen` and play `moves` (UCI); returns the position and the parsed moves.
pub(crate) fn position_after(
    fen: &str,
    moves: &[String],
) -> Result<(Position, Vec<Move>), EngineError> {
    let mut pos = Position::from_fen(fen).map_err(|e| EngineError::BadPosition(e.to_string()))?;
    let mut parsed = Vec::with_capacity(moves.len());
    for (i, uci) in moves.iter().enumerate() {
        let bad = |e: cz_chess::ChessError| {
            EngineError::BadPosition(format!("move {} ({uci}): {e}", i + 1))
        };
        let mv = pos.parse_uci(uci).map_err(bad)?;
        pos.play(mv).map_err(bad)?;
        parsed.push(mv);
    }
    Ok((pos, parsed))
}

/// `[w, d, l]` from the side to move's view -> White's view.
fn white_view(wdl: [f32; 3], side_to_move: Color) -> [f32; 3] {
    match side_to_move {
        Color::White => wdl,
        Color::Black => [wdl[2], wdl[1], wdl[0]],
    }
}

/// Children of `parent`, best first: proven wins, then visits, then Q, then prior.
fn ranked_children(search: &Search<Position>, parent: NodeId) -> Vec<NodeId> {
    let tree = &search.tree;
    let mut ids: Vec<NodeId> = tree.children(parent).collect();
    let key = |id: &NodeId| {
        let n = &tree.nodes[*id as usize];
        let won = n.wins_now || n.proven == Proven::Win;
        (won, n.visits, n.q().unwrap_or(-2.0), n.prior)
    };
    ids.sort_by(|a, b| {
        let (ka, kb) = (key(a), key(b));
        kb.0.cmp(&ka.0)
            .then(kb.1.cmp(&ka.1))
            .then(kb.2.total_cmp(&ka.2))
            .then(kb.3.total_cmp(&ka.3))
    });
    ids
}

/// Mean W/D/L of a node from the view of the player who moved into it.
fn node_wdl(search: &Search<Position>, id: NodeId) -> [f32; 3] {
    let n = &search.tree.nodes[id as usize];
    if n.wins_now || n.proven == Proven::Win {
        return [1.0, 0.0, 0.0];
    }
    if n.proven == Proven::Loss {
        return [0.0, 0.0, 1.0];
    }
    if n.visits == 0 {
        return [0.0, 1.0, 0.0];
    }
    let v = n.visits as f32;
    [n.wdl_sum[0] / v, n.wdl_sum[1] / v, n.wdl_sum[2] / v]
}

/// Longest PV reported (UI space; the tree may go deeper).
const MAX_PV: usize = 24;

fn report(
    search: &Search<Position>,
    root: &Position,
    multipv: usize,
    start_visits: u64,
    start: Instant,
    depths: &Depths,
) -> AnalysisInfo {
    let tree = &search.tree;
    let elapsed = start.elapsed();
    let nodes = tree.root().visits as u64;
    let stm = root.side_to_move();
    let lines = ranked_children(search, 0)
        .into_iter()
        .filter(|&id| {
            let n = &tree.nodes[id as usize];
            n.visits > 0 || n.wins_now
        })
        .take(multipv)
        .map(|first| {
            let mut pos = root.clone();
            let mut moves = Vec::new();
            let mut id = first;
            loop {
                let mv = tree.nodes[id as usize].mv.expect("child has a move");
                moves.push(pos.to_uci(mv));
                pos.play(mv).expect("tree moves are legal");
                match ranked_children(search, id).first() {
                    Some(&next) if tree.nodes[next as usize].visits > 0 && moves.len() < MAX_PV => {
                        id = next;
                    }
                    _ => break,
                }
            }
            let wdl_white = white_view(node_wdl(search, first), stm);
            PvLine {
                moves,
                visits: tree.nodes[first as usize].visits as u64,
                wdl_white,
                cp_white: q_to_centipawns(wdl_white[0] - wdl_white[2]),
            }
        })
        .collect();
    let mut raw_policy: Vec<(String, f32)> = tree
        .children(0)
        .map(|id| {
            let n = &tree.nodes[id as usize];
            (root.to_uci(n.mv.expect("child has a move")), n.prior)
        })
        .collect();
    raw_policy.sort_by(|a, b| b.1.total_cmp(&a.1));
    let secs = elapsed.as_secs_f64();
    AnalysisInfo {
        lines,
        nodes,
        nodes_per_sec: if secs > 0.0 {
            ((nodes - start_visits) as f64 / secs) as u64
        } else {
            0
        },
        depth: if depths.count > 0 {
            ((depths.sum as f64 / depths.count as f64).round() as u32).max(1)
        } else {
            0
        },
        seldepth: depths.max,
        time_ms: elapsed.as_millis() as u64,
        raw_policy,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cz_infer::{DummyBackend, InferError, NetOutput};

    const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    fn req(limit: SearchLimit, multipv: u8) -> AnalysisRequest {
        AnalysisRequest {
            fen: START.into(),
            moves: vec![],
            limit,
            multipv,
        }
    }

    fn engine() -> Engine {
        Engine::new(Box::new(DummyBackend))
    }

    /// Loves the policy slot of 1.e4 (for Black: its mirror, ...e5) and says the side
    /// to move is clearly better.
    struct Opinionated;
    impl NetBackend for Opinionated {
        fn run(&mut self, planes: &[f32]) -> Result<NetOutput, InferError> {
            let start = Position::startpos();
            let e4 = cz_chess::policy_map::policy_index(&start, start.parse_uci("e2e4").unwrap());
            let mut out = DummyBackend.run(planes)?;
            let n = out.wdl_logits.len() / 3;
            out.wdl_logits = (0..n).flat_map(|_| [2.0, 0.0, -2.0]).collect();
            for row in out.policy_logits.chunks_mut(cz_chess::POLICY_SIZE) {
                row[e4] = 8.0;
            }
            Ok(out)
        }
    }

    #[test]
    fn phase5_multipv_lines_sorted_by_visits() {
        let mut e = engine();
        let info = e
            .analyse(&req(SearchLimit::Nodes(400), 3), &mut |_| {})
            .unwrap();
        assert_eq!(info.lines.len(), 3);
        assert!(info.nodes >= 400);
        assert!(info.lines.windows(2).all(|w| w[0].visits >= w[1].visits));
        let starts: std::collections::HashSet<&str> =
            info.lines.iter().map(|l| l.moves[0].as_str()).collect();
        assert_eq!(starts.len(), 3, "distinct candidate moves");
        // Dummy net: certain draw everywhere, uniform policy over the 20 moves.
        assert_eq!(info.raw_policy.len(), 20);
        assert!((info.raw_policy[0].1 - 0.05).abs() < 1e-5);
        for l in &info.lines {
            assert!(l.wdl_white[1] > 0.99 && l.cp_white == 0);
            assert!(!l.moves.is_empty());
        }
        assert!(info.depth >= 1 && info.seldepth >= info.depth);
    }

    #[test]
    fn phase5_values_are_from_whites_view() {
        let mut e = Engine::new(Box::new(Opinionated));
        // Black to move after 1.e4, and the net says "side to move is better": from
        // White's view that is a loss, so the raw value must be flipped.
        let moves = vec!["e2e4".to_string()];
        let (policy, wdl) = e.raw_policy(START, &moves).unwrap();
        assert!(wdl[2] > 0.5, "raw value from White's view: {wdl:?}");
        assert_eq!(policy[0].0, "e7e5", "mirrored policy slot for Black");
        let r = AnalysisRequest {
            moves,
            ..req(SearchLimit::Nodes(50), 1)
        };
        let info = e.analyse(&r, &mut |_| {}).unwrap();
        let l = &info.lines[0];
        assert_eq!(
            l.cp_white.signum(),
            (l.wdl_white[0] - l.wdl_white[2]).signum() as i32
        );
    }

    #[test]
    fn phase5_stop_ends_infinite_analysis() {
        let mut e = engine();
        e.options.info_interval = Duration::from_millis(10);
        let handle = e.stop_handle();
        let mut infos = 0;
        let info = e
            .analyse(&req(SearchLimit::Infinite, 1), &mut |_| {
                infos += 1;
                if infos == 3 {
                    handle.stop();
                }
            })
            .unwrap();
        assert_eq!(infos, 3);
        assert!(info.nodes > 0);
        assert!(!handle.is_stopped(), "flag cleared when analyse returns");
    }

    #[test]
    fn phase5_stop_from_another_thread() {
        let mut e = engine();
        let handle = e.stop_handle();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            handle.stop();
        });
        let start = Instant::now();
        e.analyse(&req(SearchLimit::Infinite, 1), &mut |_| {})
            .unwrap();
        t.join().unwrap();
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn phase5_info_is_throttled() {
        let mut e = engine();
        let mut calls = Vec::new();
        let start = Instant::now();
        let info = e
            .analyse(&req(SearchLimit::TimeMs(1000), 1), &mut |i| {
                calls.push((start.elapsed(), i.nodes))
            })
            .unwrap();
        assert!(info.time_ms >= 1000);
        // 5 per second at most.
        assert!((3..=5).contains(&calls.len()), "{} updates", calls.len());
        for w in calls.windows(2) {
            assert!(w[1].0 - w[0].0 >= Duration::from_millis(195));
            assert!(w[1].1 >= w[0].1, "nodes never decrease");
        }
    }

    #[test]
    fn phase5_tree_is_reused_for_the_next_move() {
        let mut e = engine();
        let first = e
            .analyse(&req(SearchLimit::Nodes(300), 1), &mut |_| {})
            .unwrap();
        let next = AnalysisRequest {
            moves: vec![first.lines[0].moves[0].clone()],
            ..req(SearchLimit::Nodes(1), 1)
        };
        // The kept subtree already has visits, so this "search" needs no new nodes.
        let info = e.analyse(&next, &mut |_| {}).unwrap();
        assert!(info.nodes > 1, "reused {} visits", info.nodes);
        // A different game starts fresh.
        let other = AnalysisRequest {
            fen: "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1".into(),
            ..req(SearchLimit::Nodes(10), 1)
        };
        let info = e.analyse(&other, &mut |_| {}).unwrap();
        assert!(info.nodes <= 10);
    }

    #[test]
    fn phase5_finds_mate_in_one_and_stops() {
        let mut e = engine();
        let r = AnalysisRequest {
            fen: "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1".into(),
            ..req(SearchLimit::Infinite, 2)
        };
        // Infinite, yet it returns: the mate is proven, more search cannot change it.
        let info = e.analyse(&r, &mut |_| {}).unwrap();
        assert_eq!(info.lines[0].moves[0], "d1d8");
        assert_eq!(info.lines[0].wdl_white, [1.0, 0.0, 0.0]);
        assert_eq!(info.lines[0].cp_white, crate::eval::MAX_CP);
        assert_eq!(
            e.choose_move(1.0, &mut rand::rng()).as_deref(),
            Some("d1d8")
        );
    }

    #[test]
    fn phase5_finished_game_and_bad_input() {
        let mut e = engine();
        // Fool's mate: White is mated, nothing to search.
        let mated = AnalysisRequest {
            moves: ["f2f3", "e7e5", "g2g4", "d8h4"].map(String::from).to_vec(),
            ..req(SearchLimit::Nodes(100), 1)
        };
        let info = e.analyse(&mated, &mut |_| {}).unwrap();
        assert!(info.lines.is_empty() && info.raw_policy.is_empty());
        assert_eq!(e.choose_move(0.0, &mut rand::rng()), None);

        let illegal = AnalysisRequest {
            moves: vec!["e2e5".into()],
            ..req(SearchLimit::Nodes(10), 1)
        };
        assert!(matches!(
            e.analyse(&illegal, &mut |_| {}),
            Err(EngineError::BadPosition(m)) if m.contains("e2e5")
        ));
        let bad_fen = AnalysisRequest {
            fen: "not a fen".into(),
            ..req(SearchLimit::Nodes(10), 1)
        };
        assert!(e.analyse(&bad_fen, &mut |_| {}).is_err());
    }

    #[test]
    fn phase5_raw_policy_prefers_what_the_net_prefers() {
        let mut e = Engine::new(Box::new(Opinionated));
        let (policy, _) = e.raw_policy(START, &[]).unwrap();
        assert_eq!(policy.len(), 20);
        assert_eq!(policy[0].0, "e2e4");
        assert!(policy[0].1 > 0.9, "{:?}", &policy[..3]);
        let sum: f32 = policy.iter().map(|p| p.1).sum();
        assert!((sum - 1.0).abs() < 1e-4);
    }

    #[test]
    fn search_limit_json_shape() {
        let l: SearchLimit = serde_json::from_str(r#"{"nodes": 800}"#).unwrap();
        assert_eq!(l, SearchLimit::Nodes(800));
        let l: SearchLimit = serde_json::from_str(r#"{"time_ms": 100}"#).unwrap();
        assert_eq!(l, SearchLimit::TimeMs(100));
        let l: SearchLimit = serde_json::from_str(r#""infinite""#).unwrap();
        assert_eq!(l, SearchLimit::Infinite);
    }
}
