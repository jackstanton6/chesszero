# Learning path

What to read, watch and practise **before** each phase. Each phase introduces one main new
idea; the reading is matched so you are never learning two hard things at once.

Legend: 📄 paper · 📘 book/guide · 🎥 video · 🛠️ hands-on · ⭐ read this one even if you skip the rest.

---

## Phase 0: Foundations (tools)

| | Resource | Why now |
|---|---|---|
| ⭐📘 | [The Rust Programming Language](https://doc.rust-lang.org/book/) ("the Rust Book"), ch. 1–10 | Ownership, structs, enums, traits, error handling: everything Phase 1 uses |
| 🛠️ | [Rustlings](https://github.com/rust-lang/rustlings) | Small exercises; do them alongside the book |
| 📘 | [PyO3 user guide](https://pyo3.rs), "Getting started", "Python modules", "Python classes" | How `crates/cz-py` works |
| 📘 | [maturin user guide](https://www.maturin.rs) | How `uv pip install -e .` builds the extension |
| 📘 | [PyTorch "Get started" (local install selector)](https://pytorch.org/get-started/locally/) | Pick the CUDA 12.8+ wheel |
| 📘 | [uv documentation](https://docs.astral.sh/uv/) | Virtual environments and installs |
| 🎥 | Any 20-minute "What is AlphaZero?" explainer, then the README of this repo | The big picture before the details |

**Checkpoint:** you can explain ownership vs borrowing, and what `#[pyfunction]` generates.

## Phase 1: Chess core (chess programming + MCTS)

| | Resource | Why now |
|---|---|---|
| ⭐📘 | [Chess Programming Wiki](https://www.chessprogramming.org/Main_Page): [Bitboards](https://www.chessprogramming.org/Bitboards), [Perft](https://www.chessprogramming.org/Perft), [Perft Results](https://www.chessprogramming.org/Perft_Results), [Zobrist Hashing](https://www.chessprogramming.org/Zobrist_Hashing), [Repetitions](https://www.chessprogramming.org/Repetitions) | Exactly the concepts in `cz-chess` |
| 📘 | [cozy-chess docs](https://docs.rs/cozy-chess) | The library we wrap (note: castling is king-takes-rook) |
| 📘 | Rust Book ch. 13 (iterators, closures), ch. 15 (smart pointers: to see why we *avoid* them for trees) | Idiomatic Rust for Phase 1 |
| 📘 | [Learn Rust With Entirely Too Many Linked Lists](https://rust-unofficial.github.io/too-many-lists/) (skim) | Why pointer-based trees are painful in Rust and arenas are not |
| ⭐📄 | Browne et al., *A Survey of Monte Carlo Tree Search Methods* (IEEE TCIAIG, 2012), sections 1–3 | MCTS and UCT from first principles |
| 📄 | Kocsis & Szepesvári, *Bandit based Monte-Carlo Planning* (ECML 2006) | Where UCT comes from (optional depth) |
| 📘 | [Chess Programming Wiki: UCT](https://www.chessprogramming.org/UCT) and [Leela Chess Zero](https://www.chessprogramming.org/Leela_Chess_Zero) | Context for PUCT |
| ⭐📘 | Surag Nair, [*A Simple Alpha(Go) Zero Tutorial*](https://suragnair.github.io/posts/alphazero.html) | The clearest short explanation of the whole algorithm; read before 1.5 |

**Checkpoint:** you can derive by hand why a tic-tac-toe backup must flip the sign at every level.

## Phase 2: The AlphaZero loop (PyTorch + RL)

| | Resource | Why now |
|---|---|---|
| ⭐📘 | [PyTorch tutorials: "Learn the Basics"](https://pytorch.org/tutorials/beginner/basics/intro.html) | Tensors, autograd, `nn.Module`, training loops |
| ⭐🎥 | Andrej Karpathy, [*Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY) | The clearest way to understand a transformer by building one |
| 📘 | [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) | Line-by-line attention; reference while writing `transformer.py` |
| 📄 | Vaswani et al., *Attention Is All You Need* ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762)) | The original; skim after the video |
| ⭐📄 | Silver et al., *Mastering the game of Go without human knowledge* (Nature 2017, AlphaGo Zero) | The self-play loop, gating, resignation false positives |
| ⭐📄 | Silver et al., *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play* (Science 2018; preprint [arXiv:1712.01815](https://arxiv.org/abs/1712.01815)), **including the supplementary pseudocode** | The exact algorithm and hyper-parameters (PUCT constants, Dirichlet α = 0.3, 30 sampling moves) |
| 📘 | Sutton & Barto, [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html), ch. 1, 8 (planning), 16.6 (AlphaGo) | RL vocabulary; optional |
| 📘 | Aditya Prasad, [*Lessons From Implementing AlphaZero*](https://medium.com/oracledevs/lessons-from-implementing-alphazero-7e36e9054191) (Connect Four series) | Practical pitfalls on a small game: useful for milestone 2.2 |
| 📘 | [PyTorch AMP docs](https://pytorch.org/docs/stable/amp.html) | bf16 autocast |

**Checkpoint:** you can explain why training on MCTS visit counts improves the policy, and
why the value target is the *game result* rather than the network's own prediction.

## Phase 3: Throughput (performance engineering)

| | Resource | Why now |
|---|---|---|
| ⭐📘 | [The Rust Performance Book](https://nnethercote.github.io/perf-book/) | Allocation, inlining, profiling in Rust |
| 🛠️ | [samply](https://github.com/mstange/samply) or [cargo-flamegraph](https://github.com/flamegraph-rs/flamegraph); [py-spy](https://github.com/benfred/py-spy) | Profilers for Rust and Python (both work on Windows) |
| 📘 | [PyTorch performance tuning guide](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html) | Pinned memory, `non_blocking`, CUDA graphs, `torch.compile` |
| 📘 | [Rayon](https://docs.rs/rayon) docs | Data-parallel loops over game slots |
| 📘 | PyO3 guide, "Parallelism" (releasing the GIL) | Overlapping Rust work with Python |
| ⭐📄 | Wu, *Accelerating Self-Play Learning in Go* (KataGo, [arXiv:1902.10565](https://arxiv.org/abs/1902.10565)), and [KataGo Methods](https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md) | Playout cap randomisation, forced playouts, window schedule: the efficiency tricks we use |

**Checkpoint:** you can point at a flamegraph and say what fraction of time is search, encoding, Python and GPU.

## Phase 4: The real run (RL at scale, transformers for chess, rating)

| | Resource | Why now |
|---|---|---|
| ⭐📘 | [Leela Chess Zero blog](https://lczero.org/blog/), especially [*Transformer Progress*](https://lczero.org/blog/2024/02/transformer-progress/) (2024) | How Leela moved from ResNets to "BT" transformers; smolgen |
| 📄 | Monroe & Chalmers, *Mastering Chess with a Transformer Model* ([arXiv:2409.12272](https://arxiv.org/abs/2409.12272)) | The ChessFormer paper behind Leela's transformers: position encodings, attention policy |
| 📘 | [Leela Chess Zero dev wiki](https://lczero.org/dev/wiki/) | WDL heads, moves-left head, training-run lore (draw rates, resign, LR drops) |
| 📄 | He et al., *Deep Residual Learning for Image Recognition* ([arXiv:1512.03385](https://arxiv.org/abs/1512.03385)) | For the ResNet fallback |
| 📄 | Danihelka et al., *Policy improvement by planning with Gumbel* (ICLR 2022, [conference page](https://iclr.cc/virtual/2022/poster/6418)); code: [google-deepmind/mctx](https://github.com/google-deepmind/mctx) | Optional experiment 4.6: low-simulation policy improvement |
| 📄 | Schrittwieser et al., *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model* (MuZero, [arXiv:1911.08265](https://arxiv.org/abs/1911.08265)) | Background for Gumbel MuZero; not needed to build ChessZero |
| 📘 | [Ordo](https://github.com/michiguel/Ordo) README; [Bayesian Elo](https://www.remi-coulom.fr/Bayesian-Elo/) | How ladders are rated; anchors; error bars |
| 📘 | [Chess Programming Wiki: Match Statistics](https://www.chessprogramming.org/Match_Statistics) and [Elo](https://www.chessprogramming.org/Match_Statistics#Elo-Rating) | Score ↔ Elo, error bars, LOS |
| 📘 | [Stockfish UCI options](https://official-stockfish.github.io/docs/stockfish-wiki/UCI-&-Commands.html) (`UCI_LimitStrength`, `UCI_Elo`) | Anchoring |

**Checkpoint:** looking at the dashboard, you can say whether the run is healthy, and why.

## Phase 5: Desktop app

| | Resource | Why now |
|---|---|---|
| ⭐📘 | [Svelte tutorial](https://svelte.dev/tutorial) | Components, runes, events: the whole frontend |
| ⭐📘 | [Tauri 2 docs](https://tauri.app/start/): "Calling Rust from the frontend", "Calling the frontend from Rust" (events), "State management" | Commands and events (ARCHITECTURE §5) |
| 📘 | [ort documentation](https://ort.pyke.io) and [ONNX Runtime execution providers](https://onnxruntime.ai/docs/execution-providers/) | Loading models, CUDA/DirectML/CPU fallback |
| 📘 | [PyTorch ONNX export](https://pytorch.org/docs/stable/onnx.html) | `torch.onnx.export(..., dynamo=True)` and dynamic batch axes |
| 📘 | [cm-chessboard](https://github.com/shaack/cm-chessboard) README and examples (markers, arrows extension); [chess.js](https://github.com/jhlywa/chess.js) README | The board and the rules in the UI |
| 📘 | [Lichess accuracy page](https://lichess.org/page/accuracy) | The win-probability ↔ centipawn formula we display |
| 📘 | Rust Book ch. 16 (fearless concurrency) | Engine threads, channels, stop flags |

## Phase 6: Release

| | Resource | Why now |
|---|---|---|
| 📘 | [safetensors docs](https://huggingface.co/docs/safetensors) | The weight format and why it is safe |
| ⭐📘 | [Hugging Face model cards](https://huggingface.co/docs/hub/model-cards) | What a good card contains |
| 📘 | [Hub repositories: uploading, tags/branches](https://huggingface.co/docs/hub/repositories-getting-started) | One subfolder or tag per generation |
| 📘 | [Hugging Face datasets: uploading](https://huggingface.co/docs/hub/datasets-adding) | Optional self-play dataset |
| 📘 | [tauri-action](https://github.com/tauri-apps/tauri-action) | Cross-platform installers in GitHub Actions |
| 📘 | [Choose a License: MIT](https://choosealicense.com/licenses/mit/) and the GPL FAQ on [aggregation vs combined works](https://www.gnu.org/licenses/gpl-faq.html#MereAggregation) | Why running Stockfish/Ordo as separate programs is fine |

---

## A note on reading Leela Chess Zero's code

Leela is GPL-3.0. **Reading** its documentation, blog and papers to understand ideas is fine,
and encouraged. **Copying** code or tables (such as its 1858-move list) into ChessZero would
make ChessZero GPL. When you need a detail, take it from the papers or wiki and write your own
implementation; ChessZero's move-table ordering intentionally differs.
