//! # cz-engine: everything the desktop app asks the engine
//!
//! The Tauri backend (app/src-tauri) is a *thin* layer of commands and events. All
//! logic lives here so it can be unit-tested with `cargo test`, no window needed:
//!
//! * [`eval`]: WDL -> centipawns and display helpers.
//! * [`analysis`]: "think about this position" with multi-PV lines, depth, nodes,
//!   nodes/sec and the raw-policy overlay; one batched search tree per [`Engine`].
//! * [`checkpoints`]: discover available generations on disk.
//! * [`matchplay`]: engine-vs-engine games and PGN.
//! * [`load_backend`] (feature `ort`): load a generation's ONNX model on a device.

pub mod analysis;
pub mod checkpoints;
pub mod eval;
pub mod matchplay;

pub use analysis::{
    AnalysisInfo, AnalysisRequest, Engine, EngineError, EngineOptions, PvLine, SearchLimit,
    StopHandle,
};
pub use checkpoints::CheckpointInfo;
pub use cz_infer::Device;
pub use eval::{centipawns_to_q, format_eval, q_to_centipawns};

use serde::{Deserialize, Serialize};

/// Where the user wants the network to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum DeviceChoice {
    /// The best GPU provider in this build, else the CPU.
    #[default]
    Auto,
    /// A GPU provider or an error (never a silent CPU fallback).
    Gpu,
    Cpu,
}

/// Leaves per network call. A GPU is barely slower on 64 positions than on 1, so wide
/// batches win; a CPU pays per position, so a narrower batch keeps the search sharp.
/// Measured in docs/FEASIBILITY.md ("Desktop app").
pub fn default_batch_size(gpu: bool) -> usize {
    if gpu { 32 } else { 16 }
}

/// Load the network in `model_dir` on the chosen device. Returns the backend and the
/// device actually used. On a GPU the session is compiled for a fixed batch of
/// `gpu_batch` positions (use the engine's `batch_size`; see `OrtBackend::load_fixed`)
/// and uses `model.fp16.onnx` when present.
#[cfg(feature = "ort")]
pub fn load_backend(
    model_dir: &std::path::Path,
    choice: DeviceChoice,
    gpu_batch: usize,
) -> Result<(Box<dyn cz_infer::NetBackend>, cz_infer::Device), cz_infer::InferError> {
    use cz_infer::{Device, OrtBackend};
    let fp32 = model_dir.join("model.onnx");
    let fp16 = model_dir.join("model.fp16.onnx");
    let gpu_file = if fp16.is_file() { &fp16 } else { &fp32 };
    let backend = match choice {
        DeviceChoice::Cpu => OrtBackend::load(&fp32, Device::Cpu)?,
        DeviceChoice::Gpu => OrtBackend::load_preferred(gpu_file, false, gpu_batch)?,
        DeviceChoice::Auto => match OrtBackend::load_preferred(gpu_file, false, gpu_batch) {
            Ok(b) => b,
            Err(_) => OrtBackend::load(&fp32, Device::Cpu)?,
        },
    };
    let device = backend.device;
    Ok((Box::new(backend), device))
}

#[cfg(all(test, feature = "ort"))]
mod ort_tests {
    //! Cross-language check: Rust's encoder + ONNX Runtime must reproduce what PyTorch
    //! computed at export time (`reference.json`). Needs an exported model:
    //!
    //! ```text
    //! CHESSZERO_TEST_MODEL=models/small-v2/gen_00016 cargo test -p cz-engine --features ort phase5_ort
    //! ```
    use super::*;
    use cz_chess::{EncodedPosition, NUM_PLANES, Position};
    use cz_infer::{Device, NetBackend, OrtBackend};

    fn model_dir() -> Option<std::path::PathBuf> {
        let dir = std::env::var_os("CHESSZERO_TEST_MODEL")?;
        Some(std::path::PathBuf::from(dir))
    }

    fn check(backend: &mut dyn NetBackend, reference: &serde_json::Value, tol: f32) {
        for p in reference["positions"].as_array().unwrap() {
            let pos = Position::from_fen(p["fen"].as_str().unwrap()).unwrap();
            let mut planes = vec![0.0; NUM_PLANES * 64];
            EncodedPosition::from_position(&pos).write_planes(&mut planes);
            let out = backend.run(&planes).unwrap();
            for (k, want) in p["wdl_logits"].as_array().unwrap().iter().enumerate() {
                let diff = (out.wdl_logits[k] - want.as_f64().unwrap() as f32).abs();
                assert!(diff < tol, "{}: wdl[{k}] off by {diff}", p["fen"]);
            }
            for pair in p["policy_top"].as_array().unwrap() {
                let idx = pair[0].as_u64().unwrap() as usize;
                let diff = (out.policy_logits[idx] - pair[1].as_f64().unwrap() as f32).abs();
                assert!(diff < tol, "{}: policy[{idx}] off by {diff}", p["fen"]);
            }
        }
    }

    #[test]
    fn phase5_ort_matches_pytorch_reference() {
        let Some(dir) = model_dir() else {
            eprintln!("skipped: set CHESSZERO_TEST_MODEL to an exported generation folder");
            return;
        };
        let reference: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
                .unwrap();
        let tol = reference["tolerance"].as_f64().unwrap() as f32;
        let mut cpu = OrtBackend::load(&dir.join("model.onnx"), Device::Cpu).unwrap();
        check(&mut cpu, &reference, tol);
        for device in cz_infer::gpu_devices() {
            if let Ok(mut gpu) = OrtBackend::load(&dir.join("model.onnx"), device) {
                // GPU kernels reorder floating-point sums: allow a little more.
                check(&mut gpu, &reference, tol * 10.0);
                eprintln!("{device}: matches");
            }
        }
        // A batch of several positions gives the same answer as one at a time.
        let fens = ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"; 3];
        let mut planes = vec![0.0; 3 * NUM_PLANES * 64];
        for (f, chunk) in fens.iter().zip(planes.chunks_mut(NUM_PLANES * 64)) {
            EncodedPosition::from_position(&Position::from_fen(f).unwrap()).write_planes(chunk);
        }
        let out = cpu.run(&planes).unwrap();
        assert_eq!(out.wdl_logits.len(), 9);
        assert!((out.wdl_logits[0] - out.wdl_logits[6]).abs() < 1e-4);
        // A fixed-batch session (here 2) splits 3 positions into 2 + (1 padded).
        let mut fixed = OrtBackend::load_fixed(&dir.join("model.onnx"), Device::Cpu, 2).unwrap();
        let out2 = fixed.run(&planes).unwrap();
        assert_eq!(out2.policy_logits.len(), out.policy_logits.len());
        let max_diff = out
            .policy_logits
            .iter()
            .zip(&out2.policy_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "fixed vs dynamic batch differ by {max_diff}"
        );
        assert_eq!(
            out2.moves_left.map(|m| m.len()),
            out.moves_left.map(|m| m.len())
        );
        check(&mut fixed, &reference, tol);
        let (_, device) = load_backend(&dir, DeviceChoice::Cpu, 8).unwrap();
        assert_eq!(device, Device::Cpu);
    }
}
