use cz_chess::{NUM_PLANES, POLICY_SIZE};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum InferError {
    #[error("model file not found or unreadable: {0}")]
    Load(String),
    #[error("inference failed: {0}")]
    Run(String),
    #[error("input has {got} floats, expected a multiple of {expected}")]
    BadInput { got: usize, expected: usize },
}

/// Where to run the network.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// NVIDIA GPU via ONNX Runtime's CUDA execution provider (needs CUDA 12.8+ for Blackwell).
    Cuda { device_id: i32 },
    /// Any DirectX 12 GPU on Windows (optional).
    DirectMl { device_id: i32 },
    /// Always available fallback.
    Cpu,
}

impl std::fmt::Display for Device {
    /// What the app shows as "running on".
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Device::Cuda { device_id } => write!(f, "CUDA (GPU {device_id})"),
            Device::DirectMl { device_id } => write!(f, "DirectML (GPU {device_id})"),
            Device::Cpu => f.write_str("CPU"),
        }
    }
}

impl Device {
    pub fn is_gpu(&self) -> bool {
        !matches!(self, Device::Cpu)
    }
}

/// Raw network outputs for a batch of `n` positions.
#[derive(Debug, Clone, PartialEq)]
pub struct NetOutput {
    /// `n * POLICY_SIZE` logits.
    pub policy_logits: Vec<f32>,
    /// `n * 3` logits for (win, draw, loss), side-to-move view.
    pub wdl_logits: Vec<f32>,
    /// `n` predicted plies until game end, if the net has a moves-left head.
    pub moves_left: Option<Vec<f32>>,
}

/// Planes in, logits out.
pub trait NetBackend: Send {
    /// `planes` holds `n * NUM_PLANES * 64` floats (plane-major per position).
    fn run(&mut self, planes: &[f32]) -> Result<NetOutput, InferError>;
}

/// A boxed backend is a backend, so code can pick one at run time (ONNX or dummy).
impl<B: NetBackend + ?Sized> NetBackend for Box<B> {
    fn run(&mut self, planes: &[f32]) -> Result<NetOutput, InferError> {
        (**self).run(planes)
    }
}

/// Uniform policy logits (all zero) and a certain draw. No model needed.
#[derive(Debug, Default, Clone, Copy)]
pub struct DummyBackend;

impl NetBackend for DummyBackend {
    fn run(&mut self, planes: &[f32]) -> Result<NetOutput, InferError> {
        let per = NUM_PLANES * 64;
        if planes.len() % per != 0 {
            return Err(InferError::BadInput {
                got: planes.len(),
                expected: per,
            });
        }
        let n = planes.len() / per;
        Ok(NetOutput {
            policy_logits: vec![0.0; n * POLICY_SIZE],
            wdl_logits: (0..n).flat_map(|_| [-10.0, 10.0, -10.0]).collect(),
            moves_left: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dummy_backend_shapes() {
        let mut b = DummyBackend;
        let out = b.run(&vec![0.0; 3 * NUM_PLANES * 64]).unwrap();
        assert_eq!(out.policy_logits.len(), 3 * POLICY_SIZE);
        assert_eq!(out.wdl_logits.len(), 9);
        assert!(b.run(&[0.0; 5]).is_err());
    }
}
