use cz_chess::policy_map::{legal_move_priors, softmax_in_place};
use cz_chess::{EncodedPosition, NUM_PLANES, POLICY_SIZE, Position};
use cz_mcts::{Evaluation, Evaluator, Wdl};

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
    /// Encode every position, run the net once for the whole batch, then turn logits
    /// into priors over legal moves and a WDL distribution.
    ///
    /// Panics if the backend fails: the search has no way to continue without values.
    fn evaluate(&mut self, positions: &[Position]) -> Vec<Evaluation> {
        let per = NUM_PLANES * 64;
        self.planes.clear();
        self.planes.resize(positions.len() * per, 0.0);
        for (pos, out) in positions.iter().zip(self.planes.chunks_exact_mut(per)) {
            EncodedPosition::from_position(pos).write_planes(out);
        }
        let out = self
            .backend
            .run(&self.planes)
            .expect("network evaluation failed");
        positions
            .iter()
            .enumerate()
            .map(|(k, pos)| {
                let logits = &out.policy_logits[k * POLICY_SIZE..(k + 1) * POLICY_SIZE];
                let mut w = [
                    out.wdl_logits[k * 3],
                    out.wdl_logits[k * 3 + 1],
                    out.wdl_logits[k * 3 + 2],
                ];
                softmax_in_place(&mut w);
                Evaluation {
                    priors: legal_move_priors(pos, logits, self.policy_softmax_temp),
                    wdl: Wdl {
                        win: w[0],
                        draw: w[1],
                        loss: w[2],
                    },
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DummyBackend;

    #[test]
    fn phase2_dummy_backend_gives_uniform_priors_and_a_draw() {
        let mut ev = NetEvaluator::new(DummyBackend, 1.0);
        let positions = [Position::startpos(), Position::startpos()];
        let evals = ev.evaluate(&positions);
        assert_eq!(evals.len(), 2);
        for e in evals {
            assert_eq!(e.priors.len(), 20);
            assert!(e.priors.iter().all(|&p| (p - 0.05).abs() < 1e-6));
            assert!(e.wdl.draw > 0.99);
        }
    }
}
