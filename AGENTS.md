# AGENTS.md

Notes for coding agents working in this repository. Humans: start with README.md.

## What this is

ChessZero: an AlphaZero-style chess AI that learns only from self-play. Rust does the
chess rules, MCTS and self-play (`crates/`); PyTorch trains the network (`python/chesszero/`);
the Rust core is exposed to Python as `chesszero._core` (PyO3, `crates/cz-py`).
It is a learning project: explain ML and chess-engine ideas, not language features.

- Plan and current phase: `docs/PLAN.md` (each phase has exit criteria and a results table).
- Design and interfaces: `docs/ARCHITECTURE.md`. Measured numbers: `docs/FEASIBILITY.md`.

## Commands (Windows; the venv is `.venv`, Python 3.13)

```
uv pip install -e ".[dev]"        # rebuild the Rust extension after any Rust change
uv pip install -e ".[compile]"    # triton-windows, so torch.compile works
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --exclude cz-py --release -- --include-ignored
.venv/Scripts/python -m ruff check python scripts
.venv/Scripts/python -m ruff format --check python scripts
CHESSZERO_PHASE=3 .venv/Scripts/python -m pytest -q python/tests
```

Tests marked `@pytest.mark.phase(n)` (Python) or named `phase<n>_*` (Rust) belong to phase
`n` and are skipped below `CHESSZERO_PHASE=n`. CI runs the current phase; raise it in
`.github/workflows/ci.yml` when a phase is done.

## Rules

- **Keep the Rust/Python boundary in sync in the same change:** `crates/cz-py/src/lib.rs`,
  `python/chesszero/_core.pyi` and the table in ARCHITECTURE §5.
- **Layouts are versioned.** Changing the board encoding, policy map or `.npz` chunk format
  means bumping `ENCODING_VERSION` / `POLICY_MAP_VERSION` / `DATA_FORMAT_VERSION`
  (Rust and `python/chesszero/constants.py`), or old data and checkpoints get misread.
- **Checkpoints must stay loadable, or be refused clearly:** the transformer's parameter
  names match `nn.TransformerEncoderLayer` on purpose; don't rename them. A change that
  renames parameters or adds a layer whose `ModelCfg` switch defaults to on must bump
  `ARCH_VERSION` (`python/chesszero/constants.py`), so old checkpoints fail with a clear
  error instead of loading into the wrong layers. Pre-Phase-4 runs (`tiny-v1`, the first
  `small-v1`) are version 1 and must be restarted under a new `run.name`.
- **Licences:** MIT project. No GPL dependencies (e.g. python-chess, Leela's tables);
  we write PGN, the policy table and UCI handling ourselves.
- **Measure before claiming speed-ups** (`scripts/bench_selfplay.py`), and record results
  in FEASIBILITY.md / PLAN.md rather than in chat only.
- **Don't commit `runs/`** (training output, gitignored). Commit only when asked.

## Running training

`chesszero loop --config configs/<name>.yaml` is resumable (`runs/<name>/state.json`); a
`PAUSE` file in the run directory stops it cleanly. A long run may be using the GPU: check
`nvidia-smi` before GPU benchmarks or GPU-heavy tests, and ask first. Progress:
`.venv\Scripts\tensorboard --logdir runs/<name>/tb`, `python scripts/elo_progress.py --config ...`.
