//! Many concurrent self-play games with batched evaluation.

use cz_chess::{NUM_PLANES, POLICY_SIZE, Position};
use cz_mcts::{LeafRequest, Search, SearchConfig};
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::{GameRecord, SelfPlayConfig};

/// One game in progress.
#[allow(dead_code)] // TODO(phase2): fields are used once prepare/apply are implemented.
struct GameSlot {
    search: Search<Position>,
    /// Is the current move a full (recorded, noisy) search?
    full_search: bool,
    /// Simulations still to run for the current move.
    sims_left: u32,
    /// Leaf waiting for an evaluation in the current batch, if any.
    pending: Option<LeafRequest<Position>>,
    // TODO(phase2): moves so far, samples so far, resign state, random-opening plies.
}

/// Owns `concurrent_games` games and drives them in lock-step batches.
#[allow(dead_code)] // TODO(phase2)
pub struct SelfPlayManager {
    config: SelfPlayConfig,
    search_config: SearchConfig,
    slots: Vec<GameSlot>,
    finished: Vec<GameRecord>,
    rng: StdRng,
}

impl SelfPlayManager {
    /// Floats per position in `prepare_batch` output.
    pub const PLANES_PER_POSITION: usize = NUM_PLANES * 64;

    pub fn new(config: SelfPlayConfig, search_config: SearchConfig, seed: u64) -> Self {
        let slots = (0..config.concurrent_games)
            .map(|_| GameSlot {
                search: Search::new(Position::startpos(), search_config.clone()),
                full_search: false,
                sims_left: 0,
                pending: None,
            })
            .collect();
        Self {
            config,
            search_config,
            slots,
            finished: Vec::new(),
            rng: StdRng::seed_from_u64(seed),
        }
    }

    pub fn config(&self) -> &SelfPlayConfig {
        &self.config
    }

    /// Collect one leaf per game (skipping games whose leaf was terminal) and write
    /// their input planes into `planes` (cleared first; `n * NUM_PLANES * 64` floats).
    /// Returns `n`, the batch size.
    ///
    /// TODO(phase2): for each slot: if its move budget is spent, choose and play a move
    /// (record a sample if it was a full search; handle game end / resign / max plies;
    /// start the next search, deciding full vs fast by `p_full`); then `select_leaf()`
    /// and encode the leaf with `EncodedPosition::from_position(..).write_planes(..)`.
    // A Vec (not a slice) because the implementation will clear and grow it.
    // TODO(phase2): remove this allow once the body uses `planes.clear()` / `resize`.
    #[allow(clippy::ptr_arg)]
    pub fn prepare_batch(&mut self, planes: &mut Vec<f32>) -> usize {
        todo!("phase2: gather leaves")
    }

    /// Apply network outputs for the batch returned by the last `prepare_batch`, in the
    /// same order. `policy_logits` has `n * POLICY_SIZE` entries, `wdl_logits` `n * 3`.
    ///
    /// TODO(phase2): softmax WDL; `policy_map::legal_move_priors` for the policy;
    /// `search.apply`.
    pub fn apply_batch(&mut self, policy_logits: &[f32], wdl_logits: &[f32]) {
        debug_assert_eq!(policy_logits.len() % POLICY_SIZE, 0);
        todo!("phase2: apply evaluations")
    }

    /// Take all games finished since the last call.
    pub fn drain_finished(&mut self) -> Vec<GameRecord> {
        std::mem::take(&mut self.finished)
    }

    /// Number of game slots (constant).
    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manager_starts_with_configured_slots_and_no_finished_games() {
        let cfg = SelfPlayConfig {
            concurrent_games: 8,
            ..Default::default()
        };
        let mut m = SelfPlayManager::new(cfg, SearchConfig::default(), 42);
        assert_eq!(m.num_slots(), 8);
        assert!(m.drain_finished().is_empty());
    }
}
