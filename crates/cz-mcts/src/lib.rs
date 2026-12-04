//! # cz-mcts: Monte Carlo Tree Search with PUCT
//!
//! AlphaZero does not pick moves with the network alone. It runs a *search*: a tree of
//! possible continuations, grown one simulation at a time, where the network supplies
//! (a) a **prior** over moves at each new node (the policy) and (b) an estimate of who
//! is winning (the value). After N simulations, the visit counts at the root are a
//! *better* policy than the raw network, and that improved policy is what we train on.
//!
//! The search is generic over a [`Game`] so it can be tested on tic-tac-toe (tiny,
//! solvable) before chess. See `tests/tictactoe.rs`.
//!
//! Module map:
//! * [`game`]: the [`Game`] trait and [`Wdl`] values.
//! * [`tree`]: arena-allocated nodes (indices into a `Vec`, which is the idiomatic way
//!   to build trees in Rust without fighting the borrow checker).
//! * [`search`]: selection (PUCT), expansion, backup, root noise, move choice, tree
//!   reuse, and the split "select leaf / apply evaluation" API that makes batching work.
//! * [`evaluator`]: the [`Evaluator`] trait plus a uniform evaluator and (Phase 1) a
//!   random-rollout evaluator for "pure MCTS".
//!
//! Spec: docs/ARCHITECTURE.md, "MCTS".

// TODO(phase1): remove once the stubs below are implemented.
#![allow(unused_variables)]

pub mod config;
pub mod evaluator;
pub mod game;
pub mod search;
pub mod tree;

pub use config::SearchConfig;
pub use evaluator::{Evaluation, Evaluator, RolloutEvaluator, UniformEvaluator};
pub use game::{Game, Wdl};
pub use search::{LeafRequest, Search};
pub use tree::Proven;
