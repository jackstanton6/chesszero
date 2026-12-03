//! Analysis API: what the app's "thinking panel" shows.

use cz_infer::NetBackend;

/// When to stop searching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchLimit {
    Nodes(u64),
    TimeMs(u64),
    /// Until `Engine::stop` is called (analysis mode).
    Infinite,
}

/// "Analyse this position."
#[derive(Debug, Clone, PartialEq)]
pub struct AnalysisRequest {
    /// Start position (FEN) plus the moves played since (UCI), so repetitions are known.
    pub fen: String,
    pub moves: Vec<String>,
    pub limit: SearchLimit,
    /// Number of principal variations to report (1-5).
    pub multipv: u8,
}

/// One principal variation.
#[derive(Debug, Clone, PartialEq)]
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
#[derive(Debug, Clone, PartialEq)]
pub struct AnalysisInfo {
    pub lines: Vec<PvLine>,
    pub nodes: u64,
    pub nodes_per_sec: u64,
    /// MCTS has no fixed depth: report the average depth of the PV leaf and the maximum
    /// depth reached ("seldepth"), as Leela does.
    pub depth: u32,
    pub seldepth: u32,
    /// Raw network policy at the root (UCI move, probability), sorted descending; this
    /// feeds the policy heatmap / arrows overlay.
    pub raw_policy: Vec<(String, f32)>,
}

/// A loaded network plus search state, used for one game or analysis board.
pub struct Engine {
    backend: Box<dyn NetBackend>,
    // TODO(phase5): search tree, stop flag (Arc<AtomicBool>), timing.
}

impl Engine {
    pub fn new(backend: Box<dyn NetBackend>) -> Self {
        Self { backend }
    }

    /// Search until `req.limit`, calling `on_info` periodically. Returns the final info
    /// (its first line's first move is the best move).
    ///
    /// TODO(phase5): single-tree search with `max_leaves_per_tree > 1` and virtual loss
    /// so the GPU gets batches even though there is only one game.
    pub fn analyse(
        &mut self,
        req: &AnalysisRequest,
        on_info: &mut dyn FnMut(&AnalysisInfo),
    ) -> AnalysisInfo {
        let _ = &mut self.backend;
        todo!("phase5: analysis search")
    }

    /// Ask a running `analyse` to stop.
    ///
    /// TODO(phase5)
    pub fn stop(&self) {
        todo!("phase5: stop flag")
    }
}
