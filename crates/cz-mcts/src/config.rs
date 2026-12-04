//! Search hyper-parameters. Defaults follow the AlphaZero paper (chess settings) where
//! one exists; see docs/ARCHITECTURE.md, "MCTS", for the formulas.

/// Search settings. Python mirrors these in `chesszero.config.SearchCfg`.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchConfig {
    /// PUCT exploration: `c(N) = ln((1 + N + c_base) / c_base) + c_init`.
    pub cpuct_init: f32,
    pub cpuct_base: f32,
    /// First-play urgency: unvisited children get `Q = parent_Q - fpu_reduction`
    /// (scaled by `sqrt(visited_policy_mass)` when `dynamic_fpu` is true).
    pub fpu_reduction: f32,
    /// FPU reduction used for the root's children only. Self-play sets this to 0: with
    /// a reduction, an untried root move looks worse than a tried one, so a small search
    /// piles every visit onto the first move it tried and temperature sampling has only
    /// one move to choose from. 0 lets the prior and the exploration term spread visits.
    pub root_fpu_reduction: f32,
    /// Scale FPU reduction by `sqrt(sum of priors of visited children)` (Leela/KataGo).
    pub dynamic_fpu: bool,
    /// Dirichlet noise at the root (self-play only): `P' = (1 - eps) P + eps * Dir(alpha)`.
    pub dirichlet_alpha: f32,
    pub dirichlet_epsilon: f32,
    /// Scale Dirichlet alpha dynamically by legal move count: `(10.83 / n).clamp(0.15, 1.0)`.
    pub dynamic_dirichlet_alpha: bool,
    /// KataGo forced playouts coefficient `k` at the noisy root: visited children get at
    /// least `floor(sqrt(k * P * N))` visits. 0 disables forced playouts.
    pub forced_playout_k: f32,
    /// KataGo policy target pruning: subtract forced playouts from non-best root moves
    /// before building the training policy target (active when `forced_playout_k > 0`).
    pub policy_target_pruning: bool,
    /// Visits added temporarily to a node while its evaluation is pending, so the next
    /// selection in the same tree explores elsewhere. Only matters when several leaves of
    /// one tree are in flight at once (the app's analysis mode); see ARCHITECTURE.md.
    pub virtual_loss: u32,
    /// Maximum leaves gathered from one tree per batch.
    pub max_leaves_per_tree: u32,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            cpuct_init: 1.25,
            cpuct_base: 19_652.0,
            fpu_reduction: 0.3,
            root_fpu_reduction: 0.3,
            dynamic_fpu: false,
            dirichlet_alpha: 0.3,
            dirichlet_epsilon: 0.25,
            dynamic_dirichlet_alpha: false,
            forced_playout_k: 0.0,
            policy_target_pruning: false,
            virtual_loss: 1,
            max_leaves_per_tree: 1,
        }
    }
}

impl SearchConfig {
    /// The AlphaZero exploration coefficient for a parent with `parent_visits` visits.
    pub fn cpuct(&self, parent_visits: u32) -> f32 {
        ((1.0 + parent_visits as f32 + self.cpuct_base) / self.cpuct_base).ln() + self.cpuct_init
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpuct_starts_at_c_init_and_grows() {
        let cfg = SearchConfig::default();
        assert!((cfg.cpuct(0) - 1.25).abs() < 1e-3);
        assert!(cfg.cpuct(100_000) > cfg.cpuct(100));
    }
}
