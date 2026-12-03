//! ONNX Runtime backend (feature `ort`).
//!
//! Blackwell (RTX 50xx, sm_120) note: use an ONNX Runtime build with CUDA 12.8+ and
//! cuDNN 9 for the CUDA execution provider. Verify in Phase 0 with
//! `python scripts/check_env.py --onnx`. For the desktop app, prefer loading the GPU
//! providers dynamically and falling back to CPU (docs/ARCHITECTURE.md, "Desktop app").

use std::path::Path;

use crate::{Device, InferError, NetBackend, NetOutput};

/// A loaded ONNX model.
pub struct OrtBackend {
    session: ort::session::Session,
    pub device: Device,
}

impl OrtBackend {
    /// Load `model.onnx` on `device`, falling back to CPU if the provider is missing.
    ///
    /// TODO(phase5): `Session::builder()?.with_execution_providers([...])?.commit_from_file(path)`.
    pub fn load(path: &Path, device: Device) -> Result<Self, InferError> {
        todo!("phase5: create ONNX Runtime session")
    }
}

impl NetBackend for OrtBackend {
    /// TODO(phase5): wrap `planes` as an `[n, 22, 8, 8]` tensor, run, copy outputs
    /// named `policy`, `wdl` (and optionally `moves_left`).
    fn run(&mut self, planes: &[f32]) -> Result<NetOutput, InferError> {
        let _ = &mut self.session;
        todo!("phase5: run ONNX model")
    }
}
