//! One search tree for one game, with a batching-friendly API.
//!
//! A classic MCTS loop runs `select -> evaluate -> backup` one simulation at a time. To
//! keep a GPU busy we split it in two halves so that *many* searches (one per game) can
//! hand their leaves to one batched network call:
//!
//! ```text
//! loop {
//!     for each game: search.select_leaf()      -> LeafRequest (position to evaluate)
//!     evaluator.evaluate(all requested positions)   // ONE batched call
//!     for each game: search.apply(leaf, evaluation) // expand + backup
//! }
//! ```
//!
//! Spec of every step (PUCT formula, FPU, noise, temperature, reuse): docs/ARCHITECTURE.md.

use crate::config::SearchConfig;
use crate::evaluator::{Evaluation, Evaluator};
use crate::game::Game;
use crate::tree::{NodeId, Tree};

/// A leaf that needs a network evaluation.
#[derive(Debug, Clone)]
pub struct LeafRequest<G: Game> {
    /// Leaf node id in the tree.
    pub node: NodeId,
    /// The game state at that node (what the evaluator sees).
    pub position: G,
}

/// Search state for one game.
pub struct Search<G: Game> {
    pub config: SearchConfig,
    /// Position at the root.
    pub root_position: G,
    pub tree: Tree<G::Move>,
}

impl<G: Game> Search<G> {
    pub fn new(root_position: G, config: SearchConfig) -> Self {
        Self {
            config,
            root_position,
            tree: Tree::new(),
        }
    }

    /// Walk from the root by PUCT to a leaf.
    ///
    /// * If the leaf is terminal, back up its exact result immediately and return `None`.
    /// * Otherwise add virtual loss along the path and return the leaf for evaluation.
    ///
    /// TODO(phase1): PUCT selection:
    /// `score(child) = Q(child) + c(N_parent) * P(child) * sqrt(N_parent) / (1 + N(child))`
    /// where unvisited children use `Q = Q(parent) - fpu_reduction`. Rebuild the leaf's
    /// position by replaying moves from `root_position`.
    pub fn select_leaf(&mut self) -> Option<LeafRequest<G>> {
        todo!("phase1: PUCT selection")
    }

    /// Expand `leaf` with the evaluator's priors and back its value up to the root,
    /// removing the virtual loss added by `select_leaf`.
    ///
    /// TODO(phase1): create one child per legal move (contiguous in the arena), then walk
    /// up the parents: add the value to each node's `wdl_sum`, flipping W/L at every
    /// level (see the perspective convention in `tree.rs`).
    pub fn apply(&mut self, leaf: &LeafRequest<G>, eval: &Evaluation) {
        todo!("phase1: expand + backup")
    }

    /// Mix Dirichlet noise into the root priors (self-play exploration).
    ///
    /// TODO(phase2): sample `Gamma(alpha, 1)` per child (`rand_distr::Gamma`) and
    /// normalise (that *is* a Dirichlet sample), then `P' = (1 - eps) * P + eps * noise`.
    pub fn add_root_noise(&mut self, rng: &mut impl rand::Rng) {
        todo!("phase2: Dirichlet noise")
    }

    /// Convenience driver for tests and the app: run `n` simulations with an evaluator,
    /// one leaf at a time.
    pub fn run(&mut self, evaluator: &mut impl Evaluator<G>, n: u32) {
        for _ in 0..n {
            if let Some(leaf) = self.select_leaf() {
                let eval = evaluator
                    .evaluate(std::slice::from_ref(&leaf.position))
                    .pop()
                    .expect("evaluator returned no result");
                self.apply(&leaf, &eval);
            }
        }
    }

    /// `(move, visits)` for every root child: the improved policy used as training target.
    ///
    /// TODO(phase1)
    pub fn root_visits(&self) -> Vec<(G::Move, u32)> {
        todo!("phase1: read root visit counts")
    }

    /// Choose the move to play. `temperature == 0` -> most visits (ties: higher prior);
    /// otherwise sample with probability proportional to `visits^(1/temperature)`.
    ///
    /// TODO(phase2)
    pub fn choose_move(&self, temperature: f32, rng: &mut impl rand::Rng) -> G::Move {
        todo!("phase2: temperature-based move choice")
    }

    /// Tree reuse: make the child reached by `mv` the new root and keep its subtree.
    ///
    /// TODO(phase3): copy the subtree into a fresh arena (simplest correct approach) and
    /// update `root_position`. Until implemented, callers may just build a new `Search`.
    pub fn advance(&mut self, mv: G::Move) {
        todo!("phase3: tree reuse")
    }
}
