//! Evaluators: "given positions, return priors over legal moves and a WDL value".
//!
//! In AlphaZero the evaluator is the neural network. Before we have one, two simple
//! evaluators let us test the search:
//! * [`UniformEvaluator`]: equal priors, value = draw. Search then reduces to plain UCT
//!   driven only by terminal positions.
//! * [`RolloutEvaluator`] (Phase 1): value = result of a random playout, which makes
//!   "pure MCTS", the pre-AlphaZero baseline.

use crate::game::{Game, Wdl};

/// The evaluator's answer for one position.
#[derive(Debug, Clone, PartialEq)]
pub struct Evaluation {
    /// One prior per legal move, in `Game::legal_moves()` order, summing to 1.
    pub priors: Vec<f32>,
    /// Value from the side-to-move's point of view.
    pub wdl: Wdl,
}

/// Anything that can evaluate a *batch* of positions. Batching is the whole point:
/// a GPU evaluates 512 positions almost as fast as 1.
pub trait Evaluator<G: Game> {
    fn evaluate(&mut self, positions: &[G]) -> Vec<Evaluation>;
}

/// Equal priors, draw value. Useful for tests.
#[derive(Debug, Default, Clone, Copy)]
pub struct UniformEvaluator;

impl<G: Game> Evaluator<G> for UniformEvaluator {
    fn evaluate(&mut self, positions: &[G]) -> Vec<Evaluation> {
        positions
            .iter()
            .map(|g| {
                let n = g.legal_moves().len().max(1);
                Evaluation {
                    priors: vec![1.0 / n as f32; n],
                    wdl: Wdl::DRAW,
                }
            })
            .collect()
    }
}

/// Pure-MCTS evaluator: uniform priors, value from one random playout per position.
pub struct RolloutEvaluator<R> {
    pub rng: R,
    /// Stop a playout after this many plies and call it a draw.
    pub max_plies: usize,
}

impl<G: Game, R: rand::Rng> Evaluator<G> for RolloutEvaluator<R> {
    /// For each position, play uniformly random moves until `terminal()` (or
    /// `max_plies`, scored as a draw), then convert the result back to the starting
    /// side-to-move's view: flip once per ply played.
    fn evaluate(&mut self, positions: &[G]) -> Vec<Evaluation> {
        positions
            .iter()
            .map(|start| {
                let n = start.legal_moves().len().max(1);
                let mut game = start.clone();
                let mut plies = 0;
                let result = loop {
                    if let Some(wdl) = game.terminal() {
                        break wdl;
                    }
                    if plies >= self.max_plies {
                        break Wdl::DRAW;
                    }
                    let moves = game.legal_moves();
                    game.play(moves[self.rng.random_range(0..moves.len())]);
                    plies += 1;
                };
                Evaluation {
                    priors: vec![1.0 / n as f32; n],
                    wdl: if plies % 2 == 0 {
                        result
                    } else {
                        result.flip()
                    },
                }
            })
            .collect()
    }
}
