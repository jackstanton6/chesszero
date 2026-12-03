use cz_chess::Position;
use cz_mcts::{Evaluation, Evaluator};

use crate::NetBackend;

/// Adapts a [`NetBackend`] to the search's `Evaluator` trait: encode positions, run the
/// net once for the whole batch, convert logits to priors over legal moves + WDL.
pub struct NetEvaluator<B: NetBackend> {
    pub backend: B,
    pub policy_softmax_temp: f32,
    /// Reused input buffer (avoids an allocation per batch).
    planes: Vec<f32>,
}

impl<B: NetBackend> NetEvaluator<B> {
    pub fn new(backend: B, policy_softmax_temp: f32) -> Self {
        Self {
            backend,
            policy_softmax_temp,
            planes: Vec::new(),
        }
    }
}

impl<B: NetBackend> Evaluator<Position> for NetEvaluator<B> {
    /// TODO(phase2): fill `self.planes` with `EncodedPosition::write_planes` for each
    /// position, `backend.run`, then `policy_map::legal_move_priors` and a softmax over
    /// the 3 WDL logits.
    fn evaluate(&mut self, positions: &[Position]) -> Vec<Evaluation> {
        let _ = &mut self.planes;
        todo!("phase2: batch encode + run + decode")
    }
}
