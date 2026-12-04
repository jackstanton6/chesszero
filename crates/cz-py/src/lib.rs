//! `chesszero._core`: the Rust engine, seen from Python.
//!
//! Build and install into the active virtualenv with `uv pip install -e .` (or
//! `maturin develop --release`). The Python-side type hints live in
//! `python/chesszero/_core.pyi`; keep them in sync with this file.
//!
//! Design rule: **one Python call per batch, never per node.** Python never walks the
//! search tree; it only sees whole batches of planes going out and logits coming back.

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use cz_chess::policy_map::{legal_move_priors, softmax_in_place};
use cz_chess::{DrawReason, EncodedPosition, NUM_PLANES, Outcome, POLICY_SIZE, Position};
use cz_mcts::{Evaluation, LeafRequest, Search, SearchConfig, Wdl};
use cz_selfplay::{GameRecord, SelfPlayConfig, SelfPlayManager};
use rand::SeedableRng;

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

/// Network input planes of a FEN position: float32 array of shape `(22, 8, 8)`,
/// laid out as `planes[c, rank, file]` from the side-to-move's view.
#[pyfunction]
fn encode_fen<'py>(py: Python<'py>, fen: &str) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let pos = Position::from_fen(fen).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut planes = vec![0.0f32; NUM_PLANES * 64];
    EncodedPosition::from_position(&pos).write_planes(&mut planes);
    planes.into_pyarray(py).reshape([NUM_PLANES, 8, 8])
}

/// The policy move list as an int64 array of shape `(1858, 3)`: columns are `from`,
/// `to` (0-63, a1 = 0, side-to-move frame) and `promo` (-1 = none or queen,
/// 0 = knight, 1 = bishop, 2 = rook). Row `i` is policy index `i`. The network's
/// attention policy head uses it to gather logits, so Rust stays the only owner of
/// the ordering.
#[pyfunction]
fn policy_table<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
    use cz_chess::policy_map::{UnderPromotion, index_to_move};
    let mut flat = Vec::with_capacity(POLICY_SIZE * 3);
    for idx in 0..POLICY_SIZE {
        let mv = index_to_move(idx);
        let promo = match mv.promo {
            None => -1,
            Some(UnderPromotion::Knight) => 0,
            Some(UnderPromotion::Bishop) => 1,
            Some(UnderPromotion::Rook) => 2,
        };
        flat.extend_from_slice(&[mv.from as i64, mv.to as i64, promo]);
    }
    flat.into_pyarray(py).reshape([POLICY_SIZE, 3])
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
    batch: Vec<EncodedPosition>,
}

#[pymethods]
impl PySelfPlayManager {
    /// `SelfPlayManager(seed, **settings)`: any field of `cz_selfplay::SelfPlayConfig`
    /// (`concurrent_games`, `sims_full`, `temperature_plies`, `resign_enabled`, ...) or
    /// `cz_mcts::SearchConfig` (`cpuct_init`, `dirichlet_alpha`, ...). Unknown names
    /// raise `ValueError`, so a typo cannot silently fall back to a default.
    #[new]
    #[pyo3(signature = (seed, **settings))]
    fn new(seed: u64, settings: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut cfg = SelfPlayConfig::default();
        let mut search = SearchConfig::default();
        if let Some(settings) = settings {
            for (key, value) in settings.iter() {
                let key: String = key.extract()?;
                if set_search_field(&mut search, &key, &value)? {
                    continue;
                }
                match key.as_str() {
                    "concurrent_games" => cfg.concurrent_games = value.extract()?,
                    "sims_full" => cfg.sims_full = value.extract()?,
                    "sims_fast" => cfg.sims_fast = value.extract()?,
                    "p_full" => cfg.p_full = value.extract()?,
                    "temperature" => cfg.temperature = value.extract()?,
                    "temperature_end" => cfg.temperature_end = value.extract()?,
                    "temperature_plies" => cfg.temperature_plies = value.extract()?,
                    "temperature_q_cutoff" => cfg.temperature_q_cutoff = value.extract()?,
                    "random_opening_plies" => cfg.random_opening_plies = value.extract()?,
                    "random_opening_min_plies" => cfg.random_opening_min_plies = value.extract()?,
                    "paired_openings" => cfg.paired_openings = value.extract()?,
                    "max_games" => cfg.max_games = value.extract()?,
                    "target_batch" => cfg.target_batch = value.extract()?,
                    "max_plies" => cfg.max_plies = value.extract()?,
                    "resign_enabled" => cfg.resign_enabled = value.extract()?,
                    "resign_threshold" => cfg.resign_threshold = value.extract()?,
                    "resign_disabled_fraction" => cfg.resign_disabled_fraction = value.extract()?,
                    "policy_softmax_temp" => cfg.policy_softmax_temp = value.extract()?,
                    "tree_reuse" => cfg.tree_reuse = value.extract()?,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unknown SelfPlayManager setting {other:?}"
                        )));
                    }
                }
            }
        }
        if cfg.sims_full < 2 || cfg.sims_fast < 2 {
            return Err(PyValueError::new_err(
                "sims_full and sims_fast must be at least 2",
            ));
        }
        Ok(Self {
            inner: SelfPlayManager::new(cfg, search, seed),
            batch: Vec::new(),
        })
    }

    /// Gather one leaf per active game; returns the compact batch `(pieces, meta)`:
    /// `pieces` uint64 `(n, 12)` and `meta` uint8 `(n, 4)`, the same layout as training
    /// chunks (expand with `chesszero.data.format.unpack_planes_torch` on the GPU).
    /// Rust runs on all cores with the GIL released.
    fn prepare_batch<'py>(&mut self, py: Python<'py>) -> PyResult<CompactBatch<'py>> {
        let (inner, batch) = (&mut self.inner, &mut self.batch);
        py.detach(|| inner.prepare_batch(batch));
        compact_arrays(py, &self.batch)
    }

    /// Feed back network outputs: `policy_logits (n, 1858)` and `wdl_logits (n, 3)`, float32.
    fn apply_batch(
        &mut self,
        py: Python<'_>,
        policy_logits: PyReadonlyArray2<'_, f32>,
        wdl_logits: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<()> {
        // Check here, with the GIL held: a mismatch inside the parallel Rust code would
        // panic mid-batch and leave the manager's pending leaves half applied.
        let n = self.inner.batch_len();
        if policy_logits.shape() != [n, POLICY_SIZE] || wdl_logits.shape() != [n, 3] {
            return Err(PyValueError::new_err(format!(
                "expected shapes ({n}, 1858) and ({n}, 3)"
            )));
        }
        let (policy, wdl) = (policy_logits.as_slice()?, wdl_logits.as_slice()?);
        let inner = &mut self.inner;
        py.detach(|| inner.apply_batch(policy, wdl));
        Ok(())
    }

    /// Finished games as a list of dicts, one per game. Per-sample arrays follow
    /// docs/ARCHITECTURE.md section 13.1 (`pieces`, `meta`, `policy_offsets`,
    /// `policy_index`, `policy_prob` (float32 here), `result`, `root_wdl` (float32),
    /// `plies_left`); per-game fields are `moves_uci`, `moves_san`, `result_str`
    /// ("1-0" / "0-1" / "1/2-1/2"), `termination`, `resigned`, `resign_disabled`,
    /// `would_have_resigned` ("w" / "b" / None) and `random_opening_plies`.
    fn drain_finished<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .drain_finished()
            .into_iter()
            .map(|g| game_to_dict(py, g))
            .collect()
    }

    /// Change resignation settings between generations (from the next move on).
    fn set_resign(&mut self, enabled: bool, threshold: f32) {
        self.inner.set_resign(enabled, threshold);
    }

    /// `(game_index, white_to_move_at_root)` for each position of the current batch.
    /// In a match the player to move at a game's root owns that whole search.
    fn batch_roots(&self) -> Vec<(u64, bool)> {
        self.inner.batch_roots()
    }

    #[getter]
    fn num_slots(&self) -> usize {
        self.inner.num_slots()
    }

    /// Slots with a game in progress (drops below `num_slots` only with `max_games`).
    #[getter]
    fn active_games(&self) -> usize {
        self.inner.active_games()
    }
}

/// Set a `SearchConfig` field by name; `Ok(false)` if `key` is not a search field.
fn set_search_field(
    search: &mut SearchConfig,
    key: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    match key {
        "cpuct_init" => search.cpuct_init = value.extract()?,
        "cpuct_base" => search.cpuct_base = value.extract()?,
        "fpu_reduction" => search.fpu_reduction = value.extract()?,
        "root_fpu_reduction" => search.root_fpu_reduction = value.extract()?,
        "dynamic_fpu" => search.dynamic_fpu = value.extract()?,
        "dirichlet_alpha" => search.dirichlet_alpha = value.extract()?,
        "dirichlet_epsilon" => search.dirichlet_epsilon = value.extract()?,
        "dynamic_dirichlet_alpha" => search.dynamic_dirichlet_alpha = value.extract()?,
        "forced_playout_k" => search.forced_playout_k = value.extract()?,
        "policy_target_pruning" => search.policy_target_pruning = value.extract()?,
        "max_leaves_per_tree" => search.max_leaves_per_tree = value.extract()?,
        _ => return Ok(false),
    }
    Ok(true)
}

/// One independent search per given position, batched like `SelfPlayManager`: used for
/// test suites (mate-in-1) and analysis. No noise; each search runs `sims` simulations.
#[pyclass(name = "PositionSearch", unsendable)]
struct PyPositionSearch {
    searches: Vec<Search<Position>>,
    sims_done: Vec<u32>,
    sims: u32,
    policy_softmax_temp: f32,
    /// Leaves one search may add to each batch (kept apart by virtual loss).
    leaves_per_search: usize,
    batch: Vec<(usize, LeafRequest<Position>)>,
}

#[pymethods]
impl PyPositionSearch {
    /// `PositionSearch(fens, sims, policy_softmax_temp=1.0, leaves_per_search=1,
    /// moves=None, **search_settings)`. `moves[i]` (UCI) is played from `fens[i]` first, so
    /// the search knows the game's history (threefold repetition) instead of a bare FEN.
    #[new]
    #[pyo3(signature = (
        fens, sims, policy_softmax_temp=1.0, leaves_per_search=1, moves=None, **settings
    ))]
    fn new(
        fens: Vec<String>,
        sims: u32,
        policy_softmax_temp: f32,
        leaves_per_search: usize,
        moves: Option<Vec<Vec<String>>>,
        settings: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let mut search = SearchConfig::default();
        if let Some(settings) = settings {
            for (key, value) in settings.iter() {
                let key: String = key.extract()?;
                if !set_search_field(&mut search, &key, &value)? {
                    return Err(PyValueError::new_err(format!(
                        "unknown search setting {key:?}"
                    )));
                }
            }
        }
        if sims == 0 {
            return Err(PyValueError::new_err("sims must be at least 1"));
        }
        if let Some(m) = &moves
            && m.len() != fens.len()
        {
            return Err(PyValueError::new_err(format!(
                "moves has {} entries for {} fens",
                m.len(),
                fens.len()
            )));
        }
        let searches = fens
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let history = moves.as_ref().map_or(&[][..], |m| &m[i][..]);
                position_after(f, history).map(|p| Search::new(p, search.clone()))
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self {
            sims_done: vec![0; searches.len()],
            searches,
            sims,
            policy_softmax_temp,
            leaves_per_search: leaves_per_search.max(1),
            batch: Vec::new(),
        })
    }

    /// Compact batch `(pieces (n, 12) uint64, meta (n, 4) uint8)` with up to
    /// `leaves_per_search` leaves of every unfinished search; `n == 0` when all searches
    /// are done. More leaves per batch mean fewer network calls per search (each one is a
    /// GPU round trip), at the cost of choosing later leaves under virtual loss.
    fn prepare_batch<'py>(&mut self, py: Python<'py>) -> PyResult<CompactBatch<'py>> {
        if !self.batch.is_empty() {
            return Err(PyValueError::new_err(
                "prepare_batch called twice without apply_batch",
            ));
        }
        let mut encoded = Vec::new();
        for (i, search) in self.searches.iter_mut().enumerate() {
            let first = self.batch.len();
            loop {
                let gathered = self.batch.len() - first;
                if gathered >= self.leaves_per_search
                    || self.sims_done[i] + gathered as u32 >= self.sims
                {
                    break;
                }
                match search.select_leaf() {
                    Some(leaf) => {
                        // Collision: this leaf is already in the batch. Evaluating it twice
                        // would double-count one evaluation; stop gathering for this search.
                        if self.batch[first..].iter().any(|(_, l)| l.node == leaf.node) {
                            search.cancel(&leaf);
                            break;
                        }
                        encoded.push(EncodedPosition::from_position(&leaf.position));
                        self.batch.push((i, leaf));
                    }
                    None => self.sims_done[i] += 1,
                }
            }
        }
        compact_arrays(py, &encoded)
    }

    fn apply_batch(
        &mut self,
        policy_logits: PyReadonlyArray2<'_, f32>,
        wdl_logits: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<()> {
        let n = self.batch.len();
        if policy_logits.shape() != [n, POLICY_SIZE] || wdl_logits.shape() != [n, 3] {
            return Err(PyValueError::new_err(format!(
                "expected shapes ({n}, 1858) and ({n}, 3)"
            )));
        }
        let policy = policy_logits.as_slice()?;
        let wdl = wdl_logits.as_slice()?;
        for (k, (i, leaf)) in std::mem::take(&mut self.batch).into_iter().enumerate() {
            let priors = legal_move_priors(
                &leaf.position,
                &policy[k * POLICY_SIZE..(k + 1) * POLICY_SIZE],
                self.policy_softmax_temp,
            );
            let mut w = [wdl[k * 3], wdl[k * 3 + 1], wdl[k * 3 + 2]];
            softmax_in_place(&mut w);
            let eval = Evaluation {
                priors,
                wdl: Wdl {
                    win: w[0],
                    draw: w[1],
                    loss: w[2],
                },
            };
            self.searches[i].apply(&leaf, &eval);
            self.sims_done[i] += 1;
        }
        Ok(())
    }

    /// One dict per position: `best_move` (UCI, most visits; None if the position is
    /// terminal), `visits` {uci: n}, `q` (root W - L, side-to-move view).
    fn results<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut rng = rand::rngs::StdRng::seed_from_u64(0);
        self.searches
            .iter()
            .map(|s| {
                let d = PyDict::new(py);
                let pos = &s.root_position;
                let root = s.tree.root();
                let best = (!s.tree.children(0).is_empty())
                    .then(|| pos.to_uci(s.choose_move(0.0, &mut rng)));
                d.set_item("best_move", best)?;
                let visits = PyDict::new(py);
                for (mv, n) in s.root_visits() {
                    visits.set_item(pos.to_uci(mv), n)?;
                }
                d.set_item("visits", visits)?;
                // Root stats are from the opponent's view: flip.
                let q = root.q().map(|q| -q).unwrap_or(0.0);
                d.set_item("q", q)?;
                Ok(d)
            })
            .collect()
    }
}

/// `(pieces, meta)` numpy arrays of one compact position.
type CompactArrays<'py> = (Bound<'py, PyArray1<u64>>, Bound<'py, PyArray1<u8>>);

/// `(pieces (n, 12) uint64, meta (n, 4) uint8)` for a batch of compact positions.
type CompactBatch<'py> = (Bound<'py, PyArray2<u64>>, Bound<'py, PyArray2<u8>>);

fn compact_arrays<'py>(py: Python<'py>, batch: &[EncodedPosition]) -> PyResult<CompactBatch<'py>> {
    let n = batch.len();
    let mut pieces = Vec::with_capacity(n * 12);
    let mut meta = Vec::with_capacity(n * 4);
    for e in batch {
        pieces.extend_from_slice(&e.pieces);
        meta.extend_from_slice(&[e.flags, e.ep_square, e.rule50, 0]);
    }
    Ok((
        pieces.into_pyarray(py).reshape([n, 12])?,
        meta.into_pyarray(py).reshape([n, 4])?,
    ))
}

/// Compact encoding of a FEN position, as stored in training chunks: `(pieces, meta)`
/// with `pieces` uint64 (12,) and `meta` uint8 (4,) = [flags, ep_square, rule50, 0].
#[pyfunction]
fn encode_fen_compact<'py>(py: Python<'py>, fen: &str) -> PyResult<CompactArrays<'py>> {
    let pos = Position::from_fen(fen).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let e = EncodedPosition::from_position(&pos);
    Ok((
        e.pieces.to_vec().into_pyarray(py),
        vec![e.flags, e.ep_square, e.rule50, 0].into_pyarray(py),
    ))
}

/// FEN after playing `uci` (standard UCI) from `fen`.
#[pyfunction]
fn fen_after(fen: &str, uci: &str) -> PyResult<String> {
    let mut pos = Position::from_fen(fen).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mv = pos
        .parse_uci(uci)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    pos.play(mv)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(pos.fen())
}

/// `fen` with the UCI `moves` played in order, keeping the repetition history.
fn position_after(fen: &str, moves: &[String]) -> PyResult<Position> {
    let mut pos = Position::from_fen(fen).map_err(|e| PyValueError::new_err(e.to_string()))?;
    for uci in moves {
        let mv = pos
            .parse_uci(uci)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        pos.play(mv)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    }
    Ok(pos)
}

/// `None` if the game goes on, else "checkmate", "stalemate", "insufficient_material",
/// "fifty_move_rule" or "threefold_repetition". Repetition needs history: pass the game's
/// `moves` (UCI) from `fen`; a bare FEN never repeats.
#[pyfunction]
#[pyo3(signature = (fen, moves=None))]
fn game_outcome(fen: &str, moves: Option<Vec<String>>) -> PyResult<Option<&'static str>> {
    let pos = position_after(fen, moves.as_deref().unwrap_or(&[]))?;
    Ok(pos.outcome().map(outcome_name))
}

fn outcome_name(o: Outcome) -> &'static str {
    match o {
        Outcome::Decisive { .. } => "checkmate",
        Outcome::Draw(DrawReason::Stalemate) => "stalemate",
        Outcome::Draw(DrawReason::InsufficientMaterial) => "insufficient_material",
        Outcome::Draw(DrawReason::FiftyMoveRule) => "fifty_move_rule",
        Outcome::Draw(DrawReason::ThreefoldRepetition) => "threefold_repetition",
        Outcome::Draw(DrawReason::MaxPlies) => "max_plies",
    }
}

fn game_to_dict<'py>(py: Python<'py>, g: GameRecord) -> PyResult<Bound<'py, PyDict>> {
    let n = g.samples.len();
    let mut pieces = Vec::with_capacity(n * 12);
    let mut meta = Vec::with_capacity(n * 4);
    let mut offsets = Vec::with_capacity(n + 1);
    let mut index = Vec::new();
    let mut prob = Vec::new();
    let mut result = Vec::with_capacity(n);
    let mut root_wdl = Vec::with_capacity(n * 3);
    let mut plies_left = Vec::with_capacity(n);
    offsets.push(0u32);
    for s in &g.samples {
        pieces.extend_from_slice(&s.position.pieces);
        meta.extend_from_slice(&[s.position.flags, s.position.ep_square, s.position.rule50, 0]);
        for &(i, p) in &s.policy {
            index.push(i);
            prob.push(p);
        }
        offsets.push(index.len() as u32);
        result.push(s.result);
        root_wdl.extend_from_slice(&s.root_wdl);
        plies_left.push(s.plies_left);
    }

    let (result_str, termination) = match g.outcome {
        Outcome::Decisive { winner } => (
            if winner == cozy_chess::Color::White {
                "1-0"
            } else {
                "0-1"
            },
            if g.resigned { "resign" } else { "checkmate" },
        ),
        Outcome::Draw(_) => ("1/2-1/2", outcome_name(g.outcome)),
    };

    let d = PyDict::new(py);
    d.set_item("game_index", g.game_index)?;
    d.set_item("pieces", pieces.into_pyarray(py).reshape([n, 12])?)?;
    d.set_item("meta", meta.into_pyarray(py).reshape([n, 4])?)?;
    d.set_item("policy_offsets", offsets.into_pyarray(py))?;
    d.set_item("policy_index", index.into_pyarray(py))?;
    d.set_item("policy_prob", prob.into_pyarray(py))?;
    d.set_item("result", result.into_pyarray(py))?;
    d.set_item("root_wdl", root_wdl.into_pyarray(py).reshape([n, 3])?)?;
    d.set_item("plies_left", plies_left.into_pyarray(py))?;
    d.set_item("moves_uci", g.moves_uci)?;
    d.set_item("moves_san", g.moves_san)?;
    d.set_item("result_str", result_str)?;
    d.set_item("termination", termination)?;
    d.set_item("resigned", g.resigned)?;
    d.set_item("resign_disabled", g.resign_disabled)?;
    d.set_item(
        "would_have_resigned",
        g.would_have_resigned.map(|c| c.to_string()),
    )?;
    d.set_item("random_opening_plies", g.random_opening_plies)?;
    d.set_item("fresh_sims", g.fresh_sims)?;
    d.set_item("searches", g.searches)?;
    Ok(d)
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
    m.add_function(wrap_pyfunction!(encode_fen, m)?)?;
    m.add_function(wrap_pyfunction!(policy_table, m)?)?;
    m.add_function(wrap_pyfunction!(encode_fen_compact, m)?)?;
    m.add_function(wrap_pyfunction!(fen_after, m)?)?;
    m.add_function(wrap_pyfunction!(game_outcome, m)?)?;
    m.add_function(wrap_pyfunction!(q_to_centipawns, m)?)?;
    m.add_class::<PySelfPlayManager>()?;
    m.add_class::<PyPositionSearch>()?;
    Ok(())
}
