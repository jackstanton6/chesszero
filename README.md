# ChessZero

**A chess AI that teaches itself.** ChessZero starts from random weights and learns only by
playing against itself, in the style of DeepMind's AlphaZero. It sees no human games, no
opening books and no engine evaluations. The goal for v1 is **club strength (about
1800–2200 Elo)** on a single home GPU. It ships with a desktop app where you can play
against any stage of its training and watch it think.

> **Status: Phase 3 done; Phase 4 (the real run) next.** The self-play → train → gate loop
> learns (after 10 generations the `tiny` net beats its random start 197–3) and is fast: the
> `small` net plays ~11–17k self-play games an hour with the GPU 99% busy. Results and next
> steps: [docs/PLAN.md](docs/PLAN.md), measured numbers: [docs/FEASIBILITY.md](docs/FEASIBILITY.md).

**Why this project exists.** It is a learning project for someone already fluent in Rust and
Python. The point is to understand **machine learning** (self-play reinforcement learning,
transformers, training at scale) and **how chess engines work** (move generation, search,
rating), by building one end to end.

---

## How AlphaZero-style learning works

ChessZero has two parts that keep improving each other:

- **A neural network** that looks at a position and outputs two things:
  - a **policy**: how promising each legal move looks ("I'd probably play Nf3"), and
  - a **value**: who is winning, given as win/draw/loss probabilities (**WDL**).
- **A search** (Monte Carlo Tree Search with the **PUCT** rule) that uses the network to
  look ahead. It tries the moves the network likes, checks the network's opinion of the
  resulting positions, and focuses on lines that hold up. After a few hundred
  **simulations**, the moves the search visited most are a *better* policy than the raw
  network.

The training loop turns that gap into learning:

```mermaid
flowchart LR
    A["🎲 Self-play<br/>best net + MCTS plays<br/>thousands of games<br/>against itself"] -->|"positions,<br/>search move-probabilities,<br/>final results"| B[("Replay buffer<br/>sliding window of<br/>recent games")]
    B --> C["🧠 Train<br/>policy ← imitate the search<br/>value ← predict the result"]
    C -->|candidate net| D{"⚖️ Evaluate<br/>candidate vs best<br/>(gating match)"}
    D -->|"wins ≥ 55%:<br/>promote"| A
    D -->|"otherwise:<br/>keep the old best,<br/>gather more data"| A
    D -.->|every few generations| E["📈 Elo: ladder +<br/>Stockfish anchor"]
```

1. **Self-play.** The current best network plays games against itself. Each move comes
   from a search, with some randomness for exploration. Every position is saved along with
   what the search preferred.
2. **Train.** The network learns to (a) predict the search's preferences without
   searching and (b) predict the eventual game result.
3. **Evaluate.** The newly trained network plays the current best. If it is clearly
   stronger, it becomes the new best and plays the next round of games.

Each cycle is a **generation**. Generation 0 plays random moves. A better network makes
the search better, which makes the training data better, which makes the next network
better. Nobody tells it that a queen is worth more than a pawn; it learns that because
games where it loses its queen tend to end badly.

The plain-language glossary is in [docs/GLOSSARY.md](docs/GLOSSARY.md).

## What makes this version special

- **Small enough for one GPU.** A compact transformer (Leela Chess Zero "BT"-style, one
  token per square), plus the efficiency tricks that make zero-learning affordable: playout
  cap randomisation (KataGo), resignation, and optionally Gumbel search for low simulation counts.
- **Rust where speed matters.** Move generation, MCTS and self-play run in Rust. They are
  called from Python through PyO3, while PyTorch trains the network.
- **See its thinking.** The desktop app (Tauri) shows evaluation in centipawns and W/D/L %,
  an eval bar and an eval graph, the top lines (multi-PV) with depth, nodes and nodes/s, and
  a heatmap of the raw network's move preferences next to what the search chose.
- **Every version is playable.** Pick any generation as an opponent, watch two generations
  play each other, and see the Elo-over-generations chart.

## Repository layout

```
chesszero/
├── crates/                  Rust workspace
│   ├── cz-chess/            rules (wraps cozy-chess), board→tensor encoding, move↔index, perft
│   ├── cz-mcts/             generic MCTS with PUCT, batching API, tic-tac-toe tests
│   ├── cz-selfplay/         many concurrent self-play games sharing batched evaluations
│   ├── cz-infer/            ONNX Runtime inference in Rust (feature "ort")
│   ├── cz-engine/           engine API for the app: analysis, multi-PV, eval display
│   └── cz-py/               PyO3 bindings → Python module `chesszero._core`
├── python/chesszero/        Python package
│   ├── model/               transformer + ResNet fallback, one interface
│   ├── selfplay/            self-play driver (Rust games, PyTorch batches)
│   ├── train/               replay buffer, loss, trainer, checkpoints
│   ├── eval/                gating, Elo fits + ladder, Stockfish anchor, UCI, WDL→cp
│   ├── export/              safetensors, ONNX, Hugging Face model card
│   └── data/                training-data chunk format (.npz)
├── python/tests/            pytest (phase-gated)
├── configs/                 YAML experiment configs (debug, tiny, small, medium, resnet)
├── scripts/                 check_env.py (Phase 0), bench_selfplay.py (Phase 3)
├── app/                     Tauri 2 + Svelte desktop app (see app/README.md)
├── docs/                    PLAN, ARCHITECTURE, FEASIBILITY, GLOSSARY
└── .github/workflows/ci.yml Rust fmt/clippy/test + Python ruff/pytest
```

## Quick start

> Commands are for Windows PowerShell. On Linux or macOS use `source .venv/bin/activate`.
> Steps marked *(Phase n)* do nothing useful until that phase is built.

```powershell
# 1. Toolchain: Rust (rustup), uv, NVIDIA driver ≥ 570 with CUDA 12.8+ support
rustup update stable
uv --version

# 2. Python environment with a Blackwell-capable PyTorch (CUDA 12.8 or newer wheels)
uv venv --python 3.13
.venv\Scripts\activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -e ".[dev]"            # builds the Rust extension with maturin
uv pip install -e ".[compile]"        # Windows: Triton for torch.compile (~25% faster inference)

# 3. Check everything
python scripts/check_env.py           # GPU, sm_120 kernels, bf16, Rust extension
cargo test --workspace --exclude cz-py
pytest

# 4. Later phases
$env:CHESSZERO_PHASE=1; pytest                                            # (Phase 1) exit tests, Python
cargo test --workspace --exclude cz-py -- --include-ignored phase1        # (Phase 1) exit tests, Rust
chesszero loop --config configs/debug.yaml                                # (Phase 2) plumbing check, CPU
chesszero loop --config configs/tiny.yaml --generations 10                # (Phase 2) first real run, GPU
chesszero match --config configs/tiny.yaml --a 10 --b 0 --games 200       # (Phase 2) did it learn?
python scripts/mate_in_1.py --config configs/tiny.yaml --generation 10    # (Phase 2) search sanity check
python scripts/bench_selfplay.py                                          # (Phase 3) throughput table
chesszero loop --config configs/small.yaml                                # (Phase 4) the real run
tensorboard --logdir runs/small-v2/tb                                     # (Phase 4) live graphs, incl. elo/best
python scripts/elo_progress.py --config configs/small.yaml                # (Phase 4) Elo table + elo.svg
# Stockfish 19 (GPL, run as a separate program) goes in the gitignored tools/stockfish/:
#   gh release download sf_19 -R official-stockfish/Stockfish -p "stockfish-windows-x86-64-universal.zip"
chesszero anchor --config configs/small.yaml --generation 16              # (Phase 4) Elo on Stockfish's scale
chesszero loop --config configs/medium.yaml                               # (Phase 4) 400x14 net, anchors every 5 gens
# notebooks/colab_a100.ipynb: configs/large.yaml (768x15, 106 M params) on a Colab A100 80 GB

# 5. The desktop app (Phase 5): export generations to ONNX, then run it (needs Node.js)
uv pip install -e ".[export]"
chesszero export --config configs/small.yaml --all --fp16                 # -> models/small-v2/gen_*
cd app; npm install; $env:CHESSZERO_MODELS="$PWD\..\models\small-v2"; npm run tauri dev
```

## Hardware requirements

| | Minimum | Used for this project |
|---|---|---|
| **Training GPU** | NVIDIA, 8 GB VRAM, CUDA 12.x driver | RTX 5070 Ti, 16 GB (Blackwell, sm_120, needs CUDA ≥ 12.8) |
| **CPU** | 4 cores | 8+ cores (MCTS and move generation run on the CPU) |
| **RAM** | 16 GB | 32 GB (the replay window lives in RAM, about 0.5 GB) |
| **Disk** | 50 GB free | 200 GB SSD (training data, checkpoints; see FEASIBILITY.md) |
| **Desktop app** | Any 64-bit PC; runs on CPU | NVIDIA GPU optional (faster analysis) |

## Roadmap

| Phase | What you build | What you learn | Rough time (hobby pace) |
|---|---|---|---|
| 0 Foundations | toolchain, CI, environment check | the AlphaZero loop at a glance, CUDA on Blackwell | 1–2 weeks |
| 1 Chess core | perft-correct rules, encodings, PyO3, MCTS with random rollouts | bitboards, perft, move encoding, MCTS | 4–6 weeks |
| 2 Tiny loop | network, self-play, training, gating on a toy budget | PyTorch, the AlphaZero loop | 4–6 weeks |
| 3 Throughput | batched search, profiling, games/hour benchmark | batched MCTS, virtual loss, KataGo efficiency tricks | 2–4 weeks |
| 4 Real run | small transformer at scale, ladder, transformer-vs-ResNet decision | running RL experiments | 6–12 weeks (mostly GPU time) |
| 5 Desktop app | board, eval displays, thinking panel, versions, progress page | Tauri, Svelte, ONNX Runtime | 4–8 weeks (overlaps Phase 4) |
| 6 Release | safetensors/ONNX, Hugging Face card, installers, write-up | releasing ML artefacts | 1–2 weeks |

Details, exit criteria and risks: [docs/PLAN.md](docs/PLAN.md). Honest numbers:
[docs/FEASIBILITY.md](docs/FEASIBILITY.md). Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

**Out of scope for v1:** UCI engine binary, Lichess bot, pip package, alpha-beta search,
supervised pre-training, cloud or distributed training.

## Credits and references

ChessZero is an independent re-implementation of published ideas. It contains no code
from AlphaZero, Leela Chess Zero, KataGo or Stockfish.

- Silver et al., *A general reinforcement learning algorithm that masters chess, shogi, and
  Go through self-play*, Science 2018 ([arXiv:1712.01815](https://arxiv.org/abs/1712.01815)).
- Silver et al., *Mastering the game of Go without human knowledge*, Nature 2017 (AlphaGo Zero).
- [Leela Chess Zero](https://lczero.org): the open-source community reproduction of
  AlphaZero for chess, the source of the 1858-move policy idea, WDL heads and the
  transformer ("BT") architecture ([Transformer Progress](https://lczero.org/blog/2024/02/transformer-progress/),
  Monroe & Chalmers, [arXiv:2409.12272](https://arxiv.org/abs/2409.12272)).
- Wu, *Accelerating Self-Play Learning in Go* (KataGo), [arXiv:1902.10565](https://arxiv.org/abs/1902.10565):
  playout cap randomisation and the growing replay window.
- Danihelka et al., *Policy improvement by planning with Gumbel*, ICLR 2022
  ([conference page](https://iclr.cc/virtual/2022/poster/6418); reference code in
  [mctx](https://github.com/google-deepmind/mctx)).
- [Chess Programming Wiki](https://www.chessprogramming.org): perft, bitboards, everything else.
- Libraries: [cozy-chess](https://github.com/analog-hors/cozy-chess) (MIT),
  [PyO3](https://pyo3.rs), [maturin](https://www.maturin.rs), [PyTorch](https://pytorch.org),
  [ort](https://ort.pyke.io) / ONNX Runtime, [Tauri](https://tauri.app),
  [cm-chessboard](https://github.com/shaack/cm-chessboard), [chess.js](https://github.com/jhlywa/chess.js),
  [Stockfish](https://stockfishchess.org) (the Elo anchor; run as an external program).

## Licence

[MIT](LICENSE) for code and released weights. All dependencies are MIT, Apache-2.0 or
BSD-licensed. **Do not copy code from GPL projects** (Leela Chess Zero, Stockfish,
shakmaty, python-chess, chessground): that would force the whole project to GPL. Reading
their documentation and papers, and running GPL engines as separate programs for
measurement, is fine.
