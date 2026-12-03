//! `chesszero._core`: the Rust engine, seen from Python.
//!
//! Build and install into the active virtualenv with `uv pip install -e .` (or
//! `maturin develop --release`). The Python-side type hints live in
//! `python/chesszero/_core.pyi`; keep them in sync with this file.
//!
//! Design rule: **one Python call per batch, never per node.** Python never walks the
//! search tree; it only sees whole batches of planes going out and logits coming back.

use numpy::{IntoPyArray, PyArray4, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use cz_chess::{NUM_PLANES, POLICY_SIZE, Position};
use cz_mcts::SearchConfig;
use cz_selfplay::{SelfPlayConfig, SelfPlayManager};

/// Legal moves of a FEN position, in standard UCI notation.
#[pyfunction]
fn legal_moves(fen: &str) -> PyResult<Vec<String>> {
    let pos = Position::from_fen(fen).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(pos
        .legal_moves()
        .into_iter()
        .map(|m| pos.to_uci(m))
        .collect())
}

/// Perft node count (move-generator correctness test).
#[pyfunction]
fn perft(fen: &str, depth: u32) -> PyResult<u64> {
    let pos = Position::from_fen(fen).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(cz_chess::perft::perft(&pos, depth))
}

/// WDL expected score `Q = W - L` to centipawns (same formula as the app).
#[pyfunction]
fn q_to_centipawns(q: f32) -> i32 {
    cz_engine::q_to_centipawns(q)
}

/// Many concurrent self-play games; see `cz_selfplay::SelfPlayManager`.
#[pyclass(name = "SelfPlayManager", unsendable)]
struct PySelfPlayManager {
    inner: SelfPlayManager,
    planes: Vec<f32>,
}

#[pymethods]
impl PySelfPlayManager {
    #[new]
    #[pyo3(signature = (seed, concurrent_games=256, sims_full=400, sims_fast=80, p_full=0.25, max_plies=450))]
    fn new(
        seed: u64,
        concurrent_games: usize,
        sims_full: u32,
        sims_fast: u32,
        p_full: f32,
        max_plies: u32,
    ) -> Self {
        // TODO(phase2): accept every SelfPlayConfig / SearchConfig field (pass a dict
        // from chesszero.config) instead of this subset.
        let cfg = SelfPlayConfig {
            concurrent_games,
            sims_full,
            sims_fast,
            p_full,
            max_plies,
            ..Default::default()
        };
        Self {
            inner: SelfPlayManager::new(cfg, SearchConfig::default(), seed),
            planes: Vec::new(),
        }
    }

    /// Gather leaves; returns float32 planes of shape `(n, 22, 8, 8)`.
    ///
    /// TODO(phase3): release the GIL while Rust works, and avoid the copy by reusing a
    /// preallocated numpy buffer.
    fn prepare_batch<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray4<f32>>> {
        let n = self.inner.prepare_batch(&mut self.planes);
        let flat = std::mem::take(&mut self.planes).into_pyarray(py);
        flat.reshape([n, NUM_PLANES, 8, 8])
    }

    /// Feed back network outputs: `policy_logits (n, 1858)` and `wdl_logits (n, 3)`, float32.
    fn apply_batch(
        &mut self,
        policy_logits: PyReadonlyArray2<'_, f32>,
        wdl_logits: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<()> {
        if policy_logits.shape()[1] != POLICY_SIZE || wdl_logits.shape()[1] != 3 {
            return Err(PyValueError::new_err(
                "expected shapes (n, 1858) and (n, 3)",
            ));
        }
        self.inner
            .apply_batch(policy_logits.as_slice()?, wdl_logits.as_slice()?);
        Ok(())
    }

    /// Finished games as a list of dicts (fields: docs/ARCHITECTURE.md, "Training data format").
    ///
    /// TODO(phase2): convert each GameRecord into numpy arrays matching
    /// `chesszero.data.format.GameArrays`.
    fn drain_finished(&mut self) -> PyResult<Vec<Py<PyAny>>> {
        let finished = self.inner.drain_finished();
        if finished.is_empty() {
            return Ok(Vec::new());
        }
        Err(PyValueError::new_err(
            "drain_finished conversion not implemented yet (phase 2)",
        ))
    }

    #[getter]
    fn num_slots(&self) -> usize {
        self.inner.num_slots()
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("NUM_PLANES", NUM_PLANES)?;
    m.add("POLICY_SIZE", POLICY_SIZE)?;
    m.add("ENCODING_VERSION", cz_chess::ENCODING_VERSION)?;
    m.add(
        "POLICY_MAP_VERSION",
        cz_chess::policy_map::POLICY_MAP_VERSION,
    )?;
    m.add_function(wrap_pyfunction!(legal_moves, m)?)?;
    m.add_function(wrap_pyfunction!(perft, m)?)?;
    m.add_function(wrap_pyfunction!(q_to_centipawns, m)?)?;
    m.add_class::<PySelfPlayManager>()?;
    Ok(())
}
