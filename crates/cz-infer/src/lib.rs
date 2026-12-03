//! # cz-infer: running the network from Rust
//!
//! Training happens in PyTorch. To *use* a trained net from Rust (the desktop app, and
//! design B self-play), we export it to ONNX and run it with ONNX Runtime through the
//! [`ort`](https://ort.pyke.io) crate. Why ONNX Runtime (see docs/ARCHITECTURE.md,
//! "Decision record"): one file format, CUDA / TensorRT / DirectML / CPU backends behind
//! one API, and small enough to ship in an installer.
//!
//! * [`NetBackend`]: "planes in, logits out", the only thing search code needs.
//! * [`DummyBackend`]: uniform policy, draw value; for tests and app development before
//!   a real network exists.
//! * `OrtBackend` (feature `ort`): the real thing.
//! * [`NetEvaluator`]: adapts any backend to `cz_mcts::Evaluator<Position>`.

// TODO(phase5): remove once the stubs below are implemented.
#![allow(unused_variables)]

mod backend;
mod evaluator;
#[cfg(feature = "ort")]
mod ort_backend;

pub use backend::{Device, DummyBackend, InferError, NetBackend, NetOutput};
pub use evaluator::NetEvaluator;
#[cfg(feature = "ort")]
pub use ort_backend::OrtBackend;
