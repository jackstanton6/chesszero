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
    /// `temperature_plies` plies, then play the most-visited move.
    pub temperature: f32,
    pub temperature_plies: u32,
    /// Play `0..=random_opening_plies` uniformly random legal moves at the start of each
    /// game for opening diversity (no human opening book: pure zero).
    pub random_opening_plies: u32,
    /// Adjudicate a draw after this many plies.
    pub max_plies: u32,
    /// Resign when the root expected score `W - L` stays below `resign_threshold` for
    /// two consecutive moves of the same side.
    pub resign_enabled: bool,
    pub resign_threshold: f32,
    /// Fraction of games in which resignation is disabled, to measure false positives.
    pub resign_disabled_fraction: f32,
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
            temperature_plies: 30,
            random_opening_plies: 4,
            max_plies: 450,
            resign_enabled: false,
            resign_threshold: -0.9,
            resign_disabled_fraction: 0.1,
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
