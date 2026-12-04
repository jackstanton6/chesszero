//! Self-play settings. Python mirrors these in `chesszero.config.SelfPlayCfg`; the
//! meaning of each knob is explained in docs/ARCHITECTURE.md, "Self-play".

#[derive(Debug, Clone, PartialEq)]
pub struct SelfPlayConfig {
    /// Games played at the same time (= max batch size with one leaf per game).
    pub concurrent_games: usize,
    /// Playout cap randomisation (KataGo): with probability `p_full` a move gets a
    /// *full* search of `sims_full` simulations, with root noise, and is recorded as a
    /// training sample; otherwise a *fast* search of `sims_fast` without noise, not recorded.
    pub sims_full: u32,
    pub sims_fast: u32,
    pub p_full: f32,
    /// Sample moves proportionally to visits^(1/temperature) for the first
    /// `temperature_plies` plies (decaying linearly from `temperature` to
    /// `temperature_end`), then play the most-visited move.
    pub temperature: f32,
    pub temperature_end: f32,
    pub temperature_plies: u32,
    /// Exclude moves whose root Q trails the most-visited move's Q by more than this when
    /// sampling with temperature > 0 (applied from ply 6 onward to preserve opening
    /// variety while preventing middlegame blunders). 0 disables filtering.
    pub temperature_q_cutoff: f32,
    /// Play `0..=random_opening_plies` uniformly random legal moves at the start of each
    /// game for opening diversity (no human opening book: pure zero).
    pub random_opening_plies: u32,
    /// Lower bound for the random opening plies (matches use min = max, so every game
    /// starts from a distinct random position).
    pub random_opening_min_plies: u32,
    /// Matches: games `2k` and `2k + 1` start from the same random opening (the caller
    /// swaps colours between them), so neither network benefits from a lucky opening.
    pub paired_openings: bool,
    /// Stop starting new games after this many (0 = unlimited, the self-play default).
    pub max_games: u64,
    /// Keep batches near this size by taking several leaves from each search when few
    /// games are active (up to `SearchConfig::max_leaves_per_tree`, kept apart by
    /// virtual loss). 0 = always one leaf per game (self-play: slots are refilled, so
    /// batches stay full anyway). Matches need it: no new games start, and the last long
    /// games would otherwise crawl along in lock-step with tiny batches.
    pub target_batch: usize,
    /// Adjudicate a draw after this many plies.
    pub max_plies: u32,
    /// Resign when the root expected score `W - L` stays below `resign_threshold` for
    /// two consecutive moves of the same side.
    pub resign_enabled: bool,
    pub resign_threshold: f32,
    /// Fraction of games in which resignation is disabled, to measure false positives.
    pub resign_disabled_fraction: f32,
    /// Reuse the chosen move's subtree for the next search (`Search::advance`). Visit
    /// budgets then count reused visits too; full searches still run at least half
    /// their budget fresh, so root noise shapes a real share of the training target.
    /// Matches turn it off: the subtree after a move was built by the *other* network.
    pub tree_reuse: bool,
    /// Policy softmax temperature applied to network logits before search.
    pub policy_softmax_temp: f32,
}

impl Default for SelfPlayConfig {
    fn default() -> Self {
        Self {
            concurrent_games: 256,
            sims_full: 400,
            sims_fast: 80,
            p_full: 0.25,
            temperature: 1.0,
            temperature_end: 1.0,
            temperature_plies: 30,
            temperature_q_cutoff: 0.0,
            random_opening_plies: 4,
            random_opening_min_plies: 0,
            paired_openings: false,
            max_games: 0,
            target_batch: 0,
            max_plies: 450,
            resign_enabled: false,
            resign_threshold: -0.9,
            resign_disabled_fraction: 0.1,
            tree_reuse: true,
            policy_softmax_temp: 1.0,
        }
    }
}

impl SelfPlayConfig {
    /// Average simulations per move under playout cap randomisation.
    pub fn mean_sims_per_move(&self) -> f32 {
        self.p_full * self.sims_full as f32 + (1.0 - self.p_full) * self.sims_fast as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_mean_sims() {
        // 0.25 * 400 + 0.75 * 80 = 160
        assert!((SelfPlayConfig::default().mean_sims_per_move() - 160.0).abs() < 1e-3);
    }
}
