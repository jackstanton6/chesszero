//! ONNX Runtime backend (feature `ort`).
//!
//! Execution providers, tried in this order by [`OrtBackend::load_preferred`]:
//!
//! 1. **CUDA** (feature `cuda`): fastest on NVIDIA, but needs the CUDA 13 runtime and
//!    cuDNN 9 DLLs on `PATH`, so the app does not enable it by default.
//! 2. **DirectML** (feature `directml`, Windows): runs on any DirectX 12 GPU, including
//!    Blackwell (RTX 50xx, sm_120), with nothing to install; `DirectML.dll` ships next to
//!    the executable.
//! 3. **CPU**: always available.
//!
//! The model contract is in docs/ARCHITECTURE.md §13.5: input `planes`
//! [batch, 22, 8, 8] float32, outputs `policy` [batch, 1858] and `wdl` [batch, 3]
//! (logits), optionally `moves_left` [batch].

use std::fmt::Display;
use std::path::Path;
use std::sync::OnceLock;

use cz_chess::{NUM_PLANES, POLICY_SIZE};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::value::TensorRef;

use crate::{Device, InferError, NetBackend, NetOutput};

/// A loaded ONNX model.
pub struct OrtBackend {
    session: Session,
    /// The execution provider the session was created with.
    pub device: Device,
    /// If set, the session was compiled for exactly this many positions per call;
    /// `run` splits larger inputs and pads smaller ones (see [`OrtBackend::load_fixed`]).
    pub fixed_batch: Option<usize>,
    padded: Vec<f32>,
}

/// One ONNX Runtime environment per process (it owns the global thread pools).
fn environment() -> Result<&'static Environment, InferError> {
    static ENV: OnceLock<Environment> = OnceLock::new();
    if let Some(env) = ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .build()
        .map_err(|e| InferError::Load(format!("ONNX Runtime environment: {e}")))?;
    Ok(ENV.get_or_init(|| env))
}

fn load_err(path: &Path, e: impl Display) -> InferError {
    InferError::Load(format!("{}: {e}", path.display()))
}

fn run_err(e: impl Display) -> InferError {
    InferError::Run(e.to_string())
}

impl OrtBackend {
    /// Load `model.onnx` on exactly `device`. Fails (instead of silently using the CPU)
    /// if that execution provider is not compiled in or cannot start.
    pub fn load(path: &Path, device: Device) -> Result<Self, InferError> {
        Self::load_with(path, device, None)
    }

    /// Like [`OrtBackend::load`], but compile the graph for exactly `batch` positions
    /// per call (ONNX Runtime's "free dimension override" on the `batch` axis).
    ///
    /// GPU providers plan kernels and memory per input shape. With a dynamic batch,
    /// DirectML cannot do that ahead of time and runs 1.6-6x slower (measured in
    /// docs/FEASIBILITY.md, "Desktop app"), so the app fixes the batch to the search's
    /// batch size and pads the occasional smaller call (e.g. the root's first
    /// evaluation) with empty positions.
    pub fn load_fixed(path: &Path, device: Device, batch: usize) -> Result<Self, InferError> {
        Self::load_with(path, device, Some(batch.max(1)))
    }

    fn load_with(path: &Path, device: Device, batch: Option<usize>) -> Result<Self, InferError> {
        if !path.is_file() {
            return Err(load_err(path, "no such file"));
        }
        let mut builder = Session::builder(environment()?)
            .map_err(|e| load_err(path, e))?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| load_err(path, e))?;
        if let Some(b) = batch {
            builder = builder
                .with_dimension_override("batch", b as i64)
                .map_err(|e| load_err(path, e))?;
        }
        let mut builder = register(builder, device).map_err(|e| load_err(path, e))?;
        let session = builder
            .commit_from_file(path)
            .map_err(|e| load_err(path, e))?;
        Ok(Self {
            session,
            device,
            fixed_batch: batch,
            padded: Vec::new(),
        })
    }

    /// Load on the best available GPU provider (CUDA, then DirectML) with a fixed
    /// batch of `gpu_batch`; with `allow_cpu`, fall back to the CPU (dynamic batch).
    /// Returns the first error if nothing works.
    pub fn load_preferred(
        path: &Path,
        allow_cpu: bool,
        gpu_batch: usize,
    ) -> Result<Self, InferError> {
        let mut candidates = gpu_devices();
        if allow_cpu {
            candidates.push(Device::Cpu);
        }
        let mut first_err = None;
        for device in candidates {
            let batch = device.is_gpu().then_some(gpu_batch);
            match Self::load_with(path, device, batch) {
                Ok(backend) => return Ok(backend),
                Err(e) => {
                    first_err.get_or_insert(e);
                }
            }
        }
        Err(first_err.unwrap_or_else(|| {
            load_err(
                path,
                "this build has no GPU execution provider (features `cuda`, `directml`)",
            )
        }))
    }
}

/// GPU providers compiled into this build, fastest first.
pub fn gpu_devices() -> Vec<Device> {
    let mut v = Vec::new();
    if cfg!(feature = "cuda") {
        v.push(Device::Cuda { device_id: 0 });
    }
    if cfg!(feature = "directml") {
        v.push(Device::DirectMl { device_id: 0 });
    }
    v
}

fn register(builder: SessionBuilder, device: Device) -> Result<SessionBuilder, String> {
    match device {
        Device::Cpu => Ok(builder),
        #[cfg(feature = "cuda")]
        Device::Cuda { device_id } => builder
            .with_execution_providers([ort::ep::CUDA::default()
                .with_device_id(device_id)
                .build()
                .error_on_failure()])
            .map_err(|e| e.to_string()),
        #[cfg(feature = "directml")]
        Device::DirectMl { device_id } => builder
            // DirectML supports neither memory patterns nor parallel execution.
            .with_memory_pattern(false)
            .map_err(|e| e.to_string())?
            .with_parallel_execution(false)
            .map_err(|e| e.to_string())?
            .with_execution_providers([ort::ep::DirectML::default()
                .with_device_id(device_id)
                .build()
                .error_on_failure()])
            .map_err(|e| e.to_string()),
        #[allow(unreachable_patterns)] // every arm is reachable only with all features on
        other => Err(format!(
            "{other} support is not compiled into this build (cz-infer features `cuda`, `directml`)"
        )),
    }
}

impl NetBackend for OrtBackend {
    fn run(&mut self, planes: &[f32]) -> Result<NetOutput, InferError> {
        let per = NUM_PLANES * 64;
        if planes.is_empty() || planes.len() % per != 0 {
            return Err(InferError::BadInput {
                got: planes.len(),
                expected: per,
            });
        }
        let Some(b) = self.fixed_batch else {
            return self.run_exact(planes);
        };
        // Fixed-shape session: run in chunks of exactly `b` positions, padding the last.
        let n = planes.len() / per;
        let mut out = NetOutput {
            policy_logits: Vec::with_capacity(n * POLICY_SIZE),
            wdl_logits: Vec::with_capacity(n * 3),
            moves_left: None,
        };
        let mut padded = std::mem::take(&mut self.padded);
        for chunk in planes.chunks(b * per) {
            let rows = chunk.len() / per;
            let part = if rows == b {
                self.run_exact(chunk)?
            } else {
                padded.clear();
                padded.extend_from_slice(chunk);
                padded.resize(b * per, 0.0);
                self.run_exact(&padded)?
            };
            out.policy_logits
                .extend_from_slice(&part.policy_logits[..rows * POLICY_SIZE]);
            out.wdl_logits
                .extend_from_slice(&part.wdl_logits[..rows * 3]);
            if let Some(ml) = part.moves_left {
                out.moves_left
                    .get_or_insert_with(Vec::new)
                    .extend_from_slice(&ml[..rows]);
            }
        }
        self.padded = padded;
        Ok(out)
    }
}

impl OrtBackend {
    /// One session call on exactly the given positions.
    fn run_exact(&mut self, planes: &[f32]) -> Result<NetOutput, InferError> {
        let n = planes.len() / (NUM_PLANES * 64);
        let input = TensorRef::from_array_view(([n, NUM_PLANES, 8, 8], planes)).map_err(run_err)?;
        let outputs = self
            .session
            .run(ort::inputs!["planes" => input])
            .map_err(run_err)?;
        let extract = |name: &str, per_row: usize| -> Result<Vec<f32>, InferError> {
            let value = outputs
                .get(name)
                .ok_or_else(|| run_err(format!("model has no output `{name}`")))?;
            let (_, data) = value.try_extract_tensor::<f32>().map_err(run_err)?;
            if data.len() != n * per_row {
                return Err(run_err(format!(
                    "output `{name}` has {} values, expected {}",
                    data.len(),
                    n * per_row
                )));
            }
            Ok(data.to_vec())
        };
        Ok(NetOutput {
            policy_logits: extract("policy", POLICY_SIZE)?,
            wdl_logits: extract("wdl", 3)?,
            moves_left: match outputs.get("moves_left") {
                Some(_) => Some(extract("moves_left", 1)?),
                None => None,
            },
        })
    }
}
