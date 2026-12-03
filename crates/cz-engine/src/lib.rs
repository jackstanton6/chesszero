//! # cz-engine: everything the desktop app asks the engine
//!
//! The Tauri backend (app/src-tauri, Phase 5) should be a *thin* layer of commands and
//! events. All logic lives here so it can be unit-tested with `cargo test`, no window
//! needed:
//!
//! * [`eval`]: WDL -> centipawns and display helpers.
//! * [`analysis`]: request/response types for "think about this position" with
//!   multi-PV lines, depth, nodes, nodes/sec and the raw-policy overlay.
//! * [`checkpoints`]: discover available generations on disk.

// TODO(phase5): remove once the stubs below are implemented.
#![allow(unused_variables)]

pub mod analysis;
pub mod checkpoints;
pub mod eval;

pub use analysis::{AnalysisInfo, AnalysisRequest, Engine, PvLine, SearchLimit};
pub use checkpoints::CheckpointInfo;
pub use eval::{centipawns_to_q, format_eval, q_to_centipawns};
