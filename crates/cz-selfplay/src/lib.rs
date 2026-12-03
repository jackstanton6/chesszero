//! # cz-selfplay: generating training data by playing against yourself
//!
//! A [`SelfPlayManager`] owns many games at once (e.g. 256). Each game has its own
//! search tree. The manager repeatedly:
//!
//! 1. asks every game's search for a leaf ([`SelfPlayManager::prepare_batch`]),
//! 2. hands all leaves to the network **in one batch** (Python/PyTorch in design A,
//!    ONNX Runtime in Rust in design B),
//! 3. feeds the results back ([`SelfPlayManager::apply_batch`]), and when a game's
//!    search budget is spent, picks a move, records a [`TrainingSample`], and starts a
//!    new search.
//!
//! Finished games come out of [`SelfPlayManager::drain_finished`] as [`GameRecord`]s.
//!
//! Why batch across games instead of within one tree? With 256 games and one leaf each,
//! the batch is already 256 positions and no two leaves share a tree, so virtual loss
//! is not needed at all. This is the simplest way to keep a GPU busy.

// TODO(phase2): remove once the stubs below are implemented.
#![allow(unused_variables)]

pub mod config;
pub mod manager;
pub mod record;

pub use config::SelfPlayConfig;
pub use manager::SelfPlayManager;
pub use record::{GameRecord, TrainingSample};
