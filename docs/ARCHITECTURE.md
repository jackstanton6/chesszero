# ChessZero architecture

This document is the **specification**: the code in `crates/` and `python/` must match it.
When you change a format or an interface, change this file in the same commit.

Terms in **bold** are defined in [GLOSSARY.md](GLOSSARY.md).

- [1. The big picture](#1-the-big-picture)
- [2. Decision record](#2-decision-record)
- [3. Components](#3-components)
- [4. Self-play data flow (design A vs B)](#4-self-play-data-flow-design-a-vs-b)
- [5. Interfaces between Rust, Python and the app](#5-interfaces-between-rust-python-and-the-app)
- [6. Board encoding](#6-board-encoding)
- [7. Move encoding](#7-move-encoding)
- [8. Network](#8-network)
- [9. MCTS](#9-mcts)
- [10. Self-play settings and efficiency techniques](#10-self-play-settings-and-efficiency-techniques)
- [11. Training](#11-training)
- [12. Evaluation: gating, ladder, anchor](#12-evaluation-gating-ladder-anchor)
- [13. File formats](#13-file-formats)
- [14. Desktop app](#14-desktop-app)
- [15. Monitoring](#15-monitoring)
- [16. Licences](#16-licences)

---

## 1. The big picture

```mermaid
flowchart TB
    subgraph Rust["Rust (crates/)"]
        chess["cz-chess<br/>rules · encoding · move index · perft"]
        mcts["cz-mcts<br/>PUCT search, batching API"]
        sp["cz-selfplay<br/>N concurrent games"]
        infer["cz-infer<br/>ONNX Runtime (feature)"]
        engine["cz-engine<br/>analysis API for the app"]
        py["cz-py<br/>PyO3 → chesszero._core"]
        chess --> mcts
        chess --> sp
        mcts --> sp
        chess --> infer
        mcts --> infer
        infer --> engine
        sp --> py
        engine --> py
    end
    subgraph Python["Python (python/chesszero)"]
        driver["selfplay.driver<br/>batches → PyTorch → back"]
        model["model<br/>transformer / ResNet"]
        train["train<br/>buffer · loss · trainer · checkpoints"]
        evals["eval<br/>gating · ladder · anchor (Stockfish, UCI)"]
        export["export<br/>safetensors · ONNX · model card"]
    end
    subgraph Disk["runs/&lt;name&gt;/"]
        data[("selfplay/gen_*/chunk_*.npz<br/>+ games.pgn")]
        ckpt[("checkpoints/gen_*/<br/>model.safetensors · config.json · meta.json")]
        ladder[("ladder/progress.json")]
    end
    subgraph App["Desktop app (Tauri)"]
        ui["Svelte UI<br/>board · eval bar/graph · thinking panel · progress"]
        backend["src-tauri (thin)<br/>commands & events"]
    end
    py <--> driver
    model --> driver
    driver --> data
    data --> train
    train --> ckpt
    ckpt --> evals
    evals --> ladder
    ckpt --> export
    export -->|model.onnx| backend
    ladder --> backend
    backend --> engine
    ui <--> backend
```

**The rule of thumb:** Rust does everything that runs per *position* (millions of times per
second). Python does everything that runs per *batch* or per *generation*. The app never
imports Python: it runs exported ONNX models natively.

## 2. Decision record

| # | Decision | Choice | Why | Revisit if |
|---|---|---|---|---|
| D1 | Move generation | **cozy-chess (MIT)** behind our `Position` wrapper; hand-written bitboards optional | Fast, correct, permissive licence. `shakmaty` is GPL-3.0. Writing a movegen teaches bitboards but doesn't make the AI stronger. | — |
| D2 | Policy encoding | **1858-move flat index** (Leela-style, our own generator) | Compact, every entry is a possible move, maps naturally onto an attention policy head (from-square × to-square). See §7. | — |
| D3 | Rust inference | **ort** (ONNX Runtime) | One model format; CUDA/TensorRT/DirectML/CPU providers; small enough to ship. `tch-rs` needs about 2 GB of libtorch tied to one version; `candle` needs nvcc builds for sm_120 and is less tuned. | ORT lacks sm_120 support at Phase 5 (then: CPU first, or candle). **Phase 5:** ORT 1.31 + DirectML runs on the 5070 Ti (sm_120) and matches PyTorch; CUDA EP not needed |
| D4 | Self-play design | **A first** (Rust games, PyTorch batches), B optional | One copy of the model, easy debugging; batching keeps Python overhead small. | Phase 3 profiling shows > 15% time in Python glue |
| D5 | Input history | **Current position only** (22 planes) | Simpler; FEN-started games need no fake history; repetitions and en passant are explicit planes. | A Phase 4 experiment shows history gives > 30 Elo |
| D6 | Network | **Small transformer**, ResNet fallback | Leela's experience: attention beats convolution per parameter in chess. Fallback reduces the risk of data hunger. | Decision point in PLAN Phase 4 |
| D7 | Value head | **WDL** (3-way softmax) | Separates "drawish" from "unclear", which gives better draw handling and the W/D/L display. | — |
| D8 | Frontend | **Svelte 5 + TypeScript**, cm-chessboard (MIT), chess.js (BSD-2) | Least boilerplate. `chessground` is GPL-3.0. | — |
| D9 | Logging | **TensorBoard** behind `MetricLogger` | Offline, no account, robust for runs lasting weeks. | You want hosted dashboards (Trackio/W&B adapter) |
| D10 | Licence | **MIT** | Your choice; compatible with all dependencies. | — |
| D11 | Strength measurement | Gating + ladder fitted by our own maximum-likelihood Elo (`eval.rating`, replaced Ordo on 2026-12-04) + Stockfish anchor | Stockfish runs as an external program over UCI, which raises no licence issue. | — |
| D12 | Data format | `.npz` chunks, compact bitboards, sparse policy | numpy-native, compressed, atomic; Rust can write it later with `ndarray-npy`. | Loading becomes a bottleneck (then: memory-mapped `.npy`) |

## 3. Components

| Component | Lives in | Responsibility | Phase |
|---|---|---|---|
| `cz-chess` | `crates/cz-chess` | `Position` (FEN, legal moves, play, repetitions, outcome, UCI), `EncodedPosition` (22 planes), 1858 policy map, perft | 1 |
| `cz-mcts` | `crates/cz-mcts` | `Game` trait, arena `Tree`, `Search` (select/apply split for batching), noise, temperature, tree reuse, `Evaluator` trait, uniform + rollout evaluators | 1–3 |
| `cz-selfplay` | `crates/cz-selfplay` | `SelfPlayManager`: N games in lock-step, PCR, resign, random openings, `GameRecord`s | 2–3 |
| `cz-infer` | `crates/cz-infer` | `NetBackend` trait, `DummyBackend`, `OrtBackend` (feature `ort`), `NetEvaluator` adapter | 3/5 |
| `cz-engine` | `crates/cz-engine` | App-facing API: `Engine::analyse` (multi-PV, info stream), checkpoint discovery, WDL→cp | 5 |
| `cz-py` | `crates/cz-py` | PyO3 module `chesszero._core` | 1–2 |
| `chesszero.model` | python | `ChessNet` interface, `ChessTransformer`, `ChessResNet`, `build_model` | 2, 4 |
| `chesszero.selfplay` | python | Design-A driver: batches ⇄ PyTorch, writes chunks | 2 |
| `chesszero.train` | python | `ReplayBuffer` (KataGo window), loss, trainer, checkpoints | 2 |
| `chesszero.eval` | python | matches, gating, ladder, Stockfish anchor, UCI client, Elo maths and fits, WDL→cp | 2, 4 |
| `chesszero.export` | python | safetensors + config.json, ONNX, HF model card | 5–6 |
| `app/` | Tauri | UI + thin Rust backend over `cz-engine` | 5 |

## 4. Self-play data flow (design A vs B)

### Design A (build this first)

```mermaid
sequenceDiagram
    participant Py as Python driver
    participant Rs as Rust SelfPlayManager (256–512 games)
    participant GPU as PyTorch model (GPU)
    participant Disk as runs/…/selfplay/gen_G/
    loop until games_per_generation reached
        Py->>Rs: prepare_batch()
        Note over Rs: for each game: if move budget spent → pick move,<br/>record sample, maybe end game; then PUCT-select one leaf,<br/>encode it (22×8×8)
        Rs-->>Py: planes (n, 22, 8, 8) float32
        Py->>GPU: model(planes) under bf16 autocast
        GPU-->>Py: policy (n, 1858), wdl (n, 3)
        Py->>Rs: apply_batch(policy, wdl)
        Note over Rs: softmax over legal moves → priors;<br/>expand leaf; back up WDL to root
        Py->>Rs: drain_finished()
        Rs-->>Py: finished GameRecords (numpy arrays)
        Py->>Disk: write chunk_*.npz + games.pgn (atomic)
    end
```

**Why batching across games works:** with 512 games and one leaf per game, every batch has
up to 512 positions and no two leaves share a tree. Virtual loss is not even needed for
self-play. That makes this the simplest design that keeps a GPU busy.

**Overhead budget:** one Python→Rust call per batch, not per node. At around 30 batches/s
the glue costs a few milliseconds per batch (estimate; measured in Phase 3).

**Throughput techniques (implemented, measured on the RTX 5070 Ti with `tiny`):**

| Step | What | evals/s |
|---|---|---|
| baseline | one manager, autocast, float planes, single-threaded Rust | 48k |
| bf16 inference copy | `chesszero.inference.InferenceNet` casts a copy of the weights to bf16: no per-matmul casts, LayerNorm in bf16, 2× faster forward | |
| compact inputs | Rust sends 100 B/position (bitboards + flags); planes are expanded on the GPU (`unpack_planes_torch`), 56× less PCIe traffic | |
| pipelining | two managers alternate (`chesszero.inference.pipelined`): the GPU evaluates one batch while Rust applies/prepares the other; pinned buffers + CUDA events | |
| multithreaded Rust | `prepare_batch`/`apply_batch` run per game on all cores (rayon), GIL released; per-game RNGs keep runs reproducible | 145k |
| `torch.compile` | hand-written pre-LN encoder block (same parameter names as `nn.TransformerEncoderLayer`) so the compiler can fuse LayerNorms; batches padded to multiples of 256 | **181–188k** |

GPU utilisation during self-play is now ~90–95%.

**Self-play continues across generations** (`selfplay.driver.SelfPlaySession`). Ending each
generation by discarding the ~`concurrent_games` games still in progress wasted about 20% of
self-play (on average they are half played; `small-v1` gen 0: ~3 of 17 minutes) and made each
generation start with no game finishing for minutes. The loop now keeps the managers, the
compiled inference copy (weights updated in place, no recompiling) and any finished games
beyond the target from one generation to the next. Games in progress simply continue with
the new best net, as in KataGo. A restart loses only the games in memory. `selfplay.concurrent_games` is the total
number of games in flight (split over the two managers); 2048 saturates the GPU for `tiny`.
Matches add **multi-leaf batching**: no new games start in a match, so as games end the
batches would shrink and the last long games would crawl along in lock-step. With
`target_batch`, each search contributes up to `search.max_leaves_per_tree` (8) leaves per
batch, kept apart by virtual loss (a second pick of the same unexpanded leaf is cancelled,
not double-counted). A 200-game, 200-simulation gating match went from ~800 s to 150 s.

### Design B (optional, Phase 3+)

Rust runs the whole loop itself through `cz-infer::OrtBackend`, and Python only trains.
The `SelfPlayManager` is identical; only the thing between `prepare_batch` and `apply_batch`
changes.

| | A: Python drives | B: Rust drives |
|---|---|---|
| Model copies | one (PyTorch) | PyTorch for training + ONNX for self-play |
| Per generation | nothing extra | export ONNX, verify, reload |
| Debugging | everything inspectable in Python | needs Rust-side logging |
| Speed ceiling | Python glue + PyTorch eager | ORT/TensorRT kernels, no GIL |
| Learner load | lower | higher (ORT, threading) |

**Switch to B only if** the Phase 3 benchmark shows the GPU under 70% busy *and* more than 15%
of wall time in Python glue after the A upgrades. The app needs `OrtBackend` anyway
(Phase 5), so B becomes cheap after Phase 5.

**Phase 3 decision: stay with design A.** `scripts/bench_selfplay.py` measures GPU busy time
with CUDA events around every batch: **99–100% for `small`** and 89% for `tiny`. For `small`
the whole self-play pipeline (51–54k evals/s) runs at the speed of the compiled network
alone (51.5k positions/s): Python, Rust and transfers add nothing, so design B could not
help. CUDA graphs (`torch.compile(mode="reduce-overhead")`) were tried too: +5% for `small`,
−20% for `tiny`, not worth the complexity.

## 5. Interfaces between Rust, Python and the app

### Rust → Python: `chesszero._core` (crates/cz-py, hints in `_core.pyi`)

| Name | Signature | Notes |
|---|---|---|
| `NUM_PLANES`, `POLICY_SIZE`, `ENCODING_VERSION`, `POLICY_MAP_VERSION`, `__version__` | constants | tested against `chesszero.constants` |
| `legal_moves(fen)` | `-> list[str]` | standard UCI (`e1g1`, `e7e8q`) |
| `perft(fen, depth)` | `-> int` | |
| `encode_fen(fen)` | `-> ndarray[float32] (22,8,8)` | the input planes of §6; used to test Python's `unpack_planes` |
| `policy_table()` | `-> ndarray[int64] (1858,3)` | `from, to, promo` per policy index (promo −1 = none/queen, 0 N, 1 B, 2 R); the attention policy head gathers with it |
| `encode_fen_compact(fen)` | `-> (ndarray[uint64] (12,), ndarray[uint8] (4,))` | the §13.1 `pieces`/`meta` of one position; `unpack_planes` must reproduce `encode_fen` from it |
| `fen_after(fen, uci)`, `game_outcome(fen)` | `-> str`, `-> str \| None` | small rules helpers (mate-in-1 suite) |
| `q_to_centipawns(q)` | `-> int` | same formula as the app |
| `SelfPlayManager(seed, **settings)` | class | any `SelfPlayConfig` (`concurrent_games`, `sims_full`, `sims_fast`, `p_full`, `temperature`, `temperature_end`, `temperature_plies`, `temperature_q_cutoff`, `random_opening_plies`, `random_opening_min_plies`, `paired_openings`, `max_games`, `target_batch`, `max_plies`, `tree_reuse`, `policy_softmax_temp`, `resign_*`) or `SearchConfig` (`cpuct_*`, `fpu_reduction`, `root_fpu_reduction`, `dynamic_fpu`, `dirichlet_*`, `dynamic_dirichlet_alpha`, `forced_playout_k`, `policy_target_pruning`, `max_leaves_per_tree`) field by name; unknown names raise |
| `.prepare_batch()` | `-> (ndarray[uint64] (n,12), ndarray[uint8] (n,4))` | compact leaves (one per active game, more with `target_batch`); `n == 0` once a `max_games` manager is done; GIL released, all cores |
| `.batch_roots()` | `-> list[(game_index, white_to_move)]` | who owns each leaf's search (matches split batches by it) |
| `.apply_batch(policy_logits, wdl_logits)` | `(n,1858) f32, (n,3) f32` | C-contiguous float32; `n` must match the last `prepare_batch` (checked, `ValueError`) |
| `.set_resign(enabled, threshold)` | `-> None` | resignation settings between generations, from the next move on; resets live games' low-value streaks |
| `.num_slots`, `.active_games` | properties `-> int` | game slots, and slots with a game in progress (below `num_slots` only with `max_games`) |
| `.drain_finished()` | `-> list[dict]` | each dict holds the arrays of §13.1 for one game, plus `moves_uci`, `moves_san`, `result_str`, `termination`, `resigned`, `resign_disabled`, `would_have_resigned`, `random_opening_plies`, `game_index`, `fresh_sims`, `searches` |
| `PositionSearch(fens, sims, policy_softmax_temp=1.0, leaves_per_search=1, **search)` | class | one noise-free search per FEN; `prepare_batch` (compact, up to `leaves_per_search` leaves per search under virtual loss) / `apply_batch` / `results()` (best move, visits, q) |

Rules: no Python call per node; numpy arrays in and out; panics in Rust surface as Python
exceptions (PyO3 converts them), so a `todo!()` fails loudly instead of corrupting data.

### Python → app: files

The app never talks to Python. It reads one run's export folder, `models/<run>/` (written
by `chesszero export --config ... --all`; the app's Settings page points at it):
- `gen_XXXXX/model.onnx` (+ `model.fp16.onnx` with `--fp16`) + `config.json` + `meta.json`
  + `reference.json` (PyTorch outputs on fixed FENs, for the Rust ORT test)
- `progress.json` (`runs/<run>/progress.json`, rebuilt after every gating, ladder and anchor
  run; copied by `export` when it exists)

### App frontend ⇄ Tauri backend (Phase 5)

Commands (`invoke`) and events (`listen`). Payloads are JSON (serde); typed on the
frontend in `app/src/lib/api.ts`, implemented in `app/src-tauri/src/lib.rs`.

| Command | Arguments | Returns |
|---|---|---|
| `get_settings` / `set_settings` | — / `settings { models_dir, device }` | `Settings` (saved as `settings.json` in the app config folder) |
| `list_checkpoints` | — | `CheckpointInfo[]` (generation, arch, elo?, games_total?, gating?, has_fp16, error?) |
| `engine_status` | — | `[LoadedEngine \| null, LoadedEngine \| null]` (slots a, b) |
| `load_engine` | `slot: "a" \| "b"`, `generation`, `device?: "auto" \| "gpu" \| "cpu"` (default: settings) | `LoadedEngine { generation, device, gpu, batch_size }` |
| `start_analysis` | `slot`, `fen`, `moves[]`, `limit {nodes} \| {time_ms} \| "infinite"`, `multipv` | final `AnalysisInfo` when the search ends (emits `analysis-info` meanwhile) |
| `stop_analysis` | `slot` | — (stops the running and any queued search of that slot) |
| `engine_move` | `slot`, `fen`, `moves[]`, `limit` | `{ uci \| null, info: AnalysisInfo }` |
| `raw_policy` | `slot`, `fen`, `moves[]` | `{ policy: [uci, prob][], wdl_white }` |
| `start_match` | `request { gen_a, gen_b, limit, games, delay_ms, opening_plies? }` | `MatchSummary { games, a_wins, b_wins, draws, pgn, stopped }` when done |
| `stop_match` | — | — |
| `get_progress` | — | contents of `progress.json`, or `null` |

| Event | Payload |
|---|---|
| `analysis-info` | `{ slot, info: AnalysisInfo }`, at most 5 per second |
| `match-move` | `{ game, ply, uci, san, white, black, cp_white?, wdl_white?, nodes, nodes_per_sec }` |
| `match-end` | `{ game, white, black, result, termination, pgn }` |

`AnalysisInfo` = `{ lines: [{ moves[], visits, wdl_white[3], cp_white }], nodes, nodes_per_sec, depth, seldepth, time_ms, raw_policy: [uci, prob][] }`
(Rust type: `cz_engine::AnalysisInfo`).

## 6. Board encoding

The network input is **22 planes of 8×8** (`ENCODING_VERSION = 1`), always from the
**side-to-move's point of view**. When Black is to move, the board is mirrored vertically
(`square ^ 56`: a1↔a8). The network therefore only ever learns to play "upwards", which
halves what it must learn. We mirror instead of rotating because castling is not
left-right symmetric.

| Plane | Content | Values |
|---|---|---|
| 0–5 | our P, N, B, R, Q, K | 1 where the piece is |
| 6–11 | their P, N, B, R, Q, K | 1 where the piece is |
| 12 | current position occurred before (≥ 1 time) | all 0 / all 1 |
| 13 | current position occurred ≥ 2 times before | all 0 / all 1 |
| 14, 15 | we can castle king-side / queen-side | all 0 / all 1 |
| 16, 17 | they can castle king-side / queen-side | all 0 / all 1 |
| 18 | en-passant target square, only if an en-passant capture is legal | one-hot |
| 19 | rule-50 halfmove clock / 100 | constant in [0, 1+] |
| 20 | side to move is Black | all 0 / all 1 |
| 21 | ones | all 1 (lets convolutions detect the board edge) |

Square numbering: a1 = 0, b1 = 1, …, h8 = 63. Tensor layout: `planes[c, rank, file]`
where `square = rank * 8 + file`.

**Compact form** (`EncodedPosition`, what training data stores): 12 × `u64` bitboards for
planes 0–11, plus `flags: u8` (bits: us-OO, us-OOO, them-OO, them-OOO, black-to-move, rep≥1,
rep≥2), `ep_square: u8` (255 = none) and `rule50: u8`. That is 99 bytes. Planes 12–21 are
reconstructed from these.

**Why no move history (D5)?** AlphaZero fed the last 8 positions (119 planes). History
mostly tells the network about repetitions and en passant, which we encode explicitly.
Without history, a position set up from a FEN (in the app) looks exactly like one reached in
play, and training samples are about 8× smaller. History can be added later as an experiment
(`ENCODING_VERSION = 2`).

## 7. Move encoding

The policy head outputs **1858 logits** (`POLICY_MAP_VERSION = 1`). Moves are expressed in
the same mirrored side-to-move frame as the input:

| Range | Moves | Count |
|---|---|---|
| from→to pairs | every (from, to) reachable by a queen move (1456) or a knight move (336) on an empty board | 1792 |
| under-promotions | each rank-7 → rank-8 pawn move (8 straight + 14 diagonal) × {N, B, R} | 66 |
| | **total** | **1858** |

- A queen promotion uses the plain from→to entry (`e7e8` = `e7e8q`).
- Castling is encoded as the king's two-square move (`e1g1`), not cozy-chess's internal
  king-takes-rook form.
- Order: for `from` in 0..64, queen-direction moves (N, NE, E, SE, S, SW, W, NW; distance
  1..7) then knight moves (fixed order), then the 66 under-promotions. The order is frozen by
  tests; changing it means bumping `POLICY_MAP_VERSION`.
- The table is **generated by our own code**. We do not copy Leela's GPL table, and our
  ordering differs, so Leela weights are not compatible (by design).

**Trade-off vs AlphaZero's 8×8×73 = 4672 layout:** AlphaZero's layout ("from-square ×
move-type") fits a convolutional policy head, but about 60% of its entries can never be
legal (moves off the board). The 1858 list has no impossible entries and maps directly onto
an attention policy (from-token × to-token). The ResNet fallback uses a fully connected
layer to 1858, so both architectures share one output format, one data format and one
search.

**Illegal moves:** the search only reads logits of legal moves (softmax over legal moves);
training masks illegal moves to −∞.

## 8. Network

### Interface (all architectures)

| | Name | Shape | dtype |
|---|---|---|---|
| input | `planes` | (B, 22, 8, 8) | float32 (bf16 inside autocast) |
| output | `policy` | (B, 1858) | logits |
| output | `wdl` | (B, 3) | logits (win, draw, loss), side-to-move view |
| output (optional) | `moves_left` | (B,) | predicted plies to game end |

### Transformer (default)

```
planes (B,22,8,8) → tokens (B,64,22) → Linear(22,d) + pos-emb(64,d)
→ L × [ LN → MHSA(h heads) → +res → LN → FFN(d→f→d, GELU) → +res ] → LN
→ policy head:  Q = W_q·x, K = W_k·x  →  logits[from,to] = Q_from·K_to/√d_k   (B,64,64)
                 gather 1792 from→to entries; under-promo: Linear on rank-7 tokens → 66
→ value head:   Linear(d,32) per token → flatten 2048 → Linear(2048,128) → ReLU → Linear(128,3)
→ moves-left:   same shape as value head, 1 output (optional)
```

| Size | d | layers | heads | FFN | Params (≈) | FLOPs/position (≈) |
|---|---|---|---|---|---|---|
| tiny | 128 | 6 | 4 | 256 | 1.1 M | 0.11 GFLOP |
| **small (v1 default)** | 256 | 10 | 8 | 512 | 5.7 M (Phase 4: 11.1 M) | 0.71 GFLOP |
| medium | 384 | 12 | 12 | 768 | 15 M (Phase 4: 23.7 M) | 1.9 GFLOP |

(Parameter counts: 4d² attention + 2·d·f FFN per layer, plus heads. FLOPs = 2 × trunk
weights × 64 tokens + attention. These are estimates; `model.num_parameters()` is the truth.
The Phase 4 figures are counted from `configs/*.yaml` with SwiGLU, the input MLP, the extra
heads and smolgen 128 × 64; smolgen is 3.6 M of `small`'s 11.1 M. Throughput: FEASIBILITY §2.)

Optional improvements, only after the baseline works: Leela's *smolgen* (dynamic,
position-dependent attention bias), relative position encodings, Mish activation.

### ResNet fallback (10 × 128)

Input conv 3×3 → 10 residual blocks (two 3×3 convs + BatchNorm, optional squeeze-excitation)
→ policy head (1×1 conv → 32 ch → Linear 2048→1858) → value head (1×1 conv → 32 →
Linear 2048→128→3). Trunk ≈ 3 M params, about 0.4 GFLOP per position.

### Precision and compilation

- **bf16 autocast** for training and inference. Blackwell has native bf16, which has the same
  range as fp32, so no `GradScaler` is needed. Keep the loss and softmax in fp32 (autocast
  does this).
- **`torch.compile`** is optional. Measure it in Phase 3 and enable it only if it is ≥ 15%
  faster. On Windows it needs Triton (`triton-windows`). If it fails, skip it rather than
  spending a weekend on it.
- Inference batch sizes: pad to a fixed size (e.g. 512) so compiled graphs and CUDA graphs
  can be reused.

## 9. MCTS

One tree per game, stored as an arena (`Vec<Node>`, children contiguous, `u32` indices).

**Perspective convention:** each node's statistics are from the point of view of the player
who *made the move into it*. A parent can therefore pick the child with the highest Q
directly. During backup, W and L swap at every level.

**Selection (PUCT, AlphaZero):**

```
score(a) = Q(a) + c(N) · P(a) · √N / (1 + n(a))
c(N)     = ln((1 + N + c_base) / c_base) + c_init        c_base = 19652, c_init = 1.25
Q(a)     = (W − L) / n(a) over the child's backed-up WDL  ∈ [−1, 1]
unvisited child: Q = Q(parent) − fpu_reduction (0.3)      "first-play urgency"
                 at the root: root_fpu_reduction (0 in self-play, configs' default)
```

**Why root FPU 0 in self-play (measured in Phase 2).** With a reduction at the root, an untried
move looks worse than a tried one, so a small search piles its visits onto the first move it
tries and "sample proportionally to visits" has only one move to choose from. Generation-0
games then shuffle pieces into threefold repetitions, which teaches the next net that
everything is a draw. Measured on a fresh `debug`-size net at 200/40 simulations, 48 games:
root FPU 0.3 gave 26 repetitions / 19 mates; root FPU 0 gave 14 repetitions / 33 mates. (The
policy and value heads' last layers are also zero-initialised, so an untrained net is
exactly neutral instead of slightly preferring repetitions; that alone took repetitions from
28/32 to 17/32.)

**Proven wins (mate in one).** When a position is expanded, every legal move is checked for
immediate checkmate (`Game::is_winning_move`; for chess a copy of the bare board, one `play`,
and a move-generation probe only if the move gives check). Such a child is flagged `wins_now`:
selection always picks it, and `choose_move` always plays it, whatever the temperature. This
fixed a Phase 2 exit-criterion failure: at 200 simulations the gen-10 `tiny` net found only
42/50 mates in one, because a trained policy gives an unusual mating move a tiny prior (never
visited in 5 misses) and a mate visited late can still lose the most-visits vote (3 misses).
With the shortcut: 50/50 at 200 simulations (and even at 2), at no measurable throughput
cost. One level up it works through the values: a move that allows a mate in one is refuted
on every visit, so it quickly looks lost. Deeper proofs (Leela's certainty propagation, an
MCTS-solver) are a possible Phase 4 experiment.

**Expansion and backup:** the leaf's position is encoded; the network's logits over legal
moves are softmaxed (optionally with a policy temperature) into priors `P`; one child is
created per legal move; the WDL value is added to every node on the path, flipped at each
level. Terminal positions (mate, stalemate, draw rules) are scored exactly without a
network call.

**Virtual loss:** when several leaves from *the same tree* are in flight (the app's
single-game analysis), each selected node temporarily counts as `virtual_loss` extra lost
visits, so the next selection explores elsewhere. Self-play uses one leaf per tree and
does not need it.

**Root noise (self-play, full searches only):** `P'(a) = (1 − ε) P(a) + ε η_a`,
`η ~ Dirichlet(α)`, α = 0.3, ε = 0.25 (AlphaZero's chess values). A Dirichlet sample is a
set of independent `Gamma(α, 1)` draws, normalised.

**Move choice:** for the first `temperature_plies` (30) plies, sample a move with
probability ∝ `n(a)^(1/τ)` (τ = 1). After that, play the most-visited move. Matches and the
app always use the most-visited move.

**Tree reuse:** after a move, the chosen child's subtree becomes the new root (copied
breadth-first into a fresh arena, the simplest correct approach; `Search::advance`). Visit
budgets count the reused visits (Leela's convention), so a fast search following a full one
often needs few or no new simulations. A **full search always runs at least half its budget
fresh**, and its root noise is applied to the reused root at once, so the noise still shapes
a real share of the visits that become the training target. Matches do not reuse trees: the
subtree after a player's move was built by that player's network, not the opponent's.
Measured saving (Phase 3): simulations per move fell from 80 to ~68 for `tiny` (200/40) and
from 160 to ~125–130 for `small` (400/80), i.e. 15–20% fewer network evaluations per game.

**Training target:** the root visit distribution `π(a) = n(a) / Σn` from full searches.

**Optional, Phase 4b (Gumbel AlphaZero):** at very low simulation counts (16–64), replace
root PUCT and noise with Gumbel-top-k sampling plus sequential halving, and train on
`softmax(logits + σ(completed Q))`. This guarantees policy improvement even when not all
moves are visited. Try it only if you want to cut `sims_full` well below 200.

## 10. Self-play settings and efficiency techniques

Ordered by priority. P1 is required for a sane run, P2 for an efficient one, and P3 is an
optional experiment.

| Pri | Technique | What it does | Default |
|---|---|---|---|
| P1 | **Temperature schedule** | Sample moves early (diverse openings), then play the best move (accurate results) | τ = 1 for 30 plies, then 0 |
| P1 | **Dirichlet root noise** | Makes the search try moves the network dismisses, so it can discover they are good | α = 0.3, ε = 0.25 |
| P1 | **Max game length** | Stops games that shuffle forever; adjudicated as a draw | 450 plies |
| P1 | **Resignation + disabled fraction** | End hopeless games early (often 20–40% of plies saved). 10% of games never resign; if those show that resigning would have been wrong in > 5% of cases (at least 20 checks), the threshold moves halfway to −1 (−0.9 → −0.95 → −0.975). Once false positives stay below 1% over at least 100 checks it relaxes 25% of the way back toward the configured value (`resign.relax_*`), so an early strict threshold does not handicap the whole run. The current threshold lives in `state.json`. | enabled from gen 10, threshold Q < −0.9 twice, 10% disabled |
| P2 | **Playout cap randomisation** (KataGo) | 25% of moves get a full 400-simulation search (recorded, noisy); 75% get a fast 80-simulation search (not recorded). About 2.5× fewer simulations per game, with the same number of good training targets per unit of compute. | p = 0.25, 400 / 80 |
| P2 | **Random opening plies** | 0–4 uniformly random moves at game start, for diversity without human books. Counters draw collapse. | 0..=4 |
| P3 | **Gumbel AlphaZero** | Policy improvement that stays valid at 16–64 simulations (see §9) | off |
| P3 | **Moves-left head** | Predicts game length. In won positions, prefer shorter wins, so games end sooner. | off |
| P3 | **Value target mixing** | Train value on `(1−λ)·z + λ·q_root`: less noise from lucky results | λ = 0 |
| P3 | **KataGo forced playouts + policy target pruning** | Better exploration at the root without polluting the policy target | off |

## 11. Training

- **Generation** = `games_per_generation` new self-play games (5000 at scale, about 160k
  samples with PCR) → train → candidate checkpoint → gating.
- **Replay window** (KataGo): `window(N) = c·(1 + β·((N/c)^α − 1)/α)`, with c = 250k,
  α = 0.75, β = 0.4, clamped to [100k, 2M] samples and never more than N. Held in RAM.
- **Steps per generation** = `new_samples × target_sample_reuse / batch_size` (reuse 4, batch
  1024 → about 625 steps for 160k samples).
- **Loss** = `CE(π, softmax(policy masked to legal))` + `1.0 · CE(z_wdl, softmax(wdl))`
  (+ `0.1 · Huber(moves_left)`), with AdamW weight decay 0.01 (ResNet: 1e-4).
- **Optimiser and LR:** AdamW, LR 5e-4 for the transformer (1e-3 for the ResNet), linear
  warm-up for 1000 steps, then constant. Drop the LR ×0.3 by editing the config when the
  ladder flattens (Leela-style manual drops). Gradient clipping at 1.0.
- **Checkpointing:** every generation, plus every ~10 minutes during long training. Files are
  written atomically. `state.json` records the loop stage, so `chesszero loop` resumes after
  a crash or reboot.
- **Determinism:** seeds for Python, numpy, torch and each `SelfPlayManager` are derived from
  `run.seed` and the generation number. Results won't be bit-exact on GPU, but runs are
  reproducible in distribution.

## 12. Evaluation: gating, ladder, anchor

### Gating (each generation)

| Mode | Rule | Pros | Cons |
|---|---|---|---|
| `gate` (AlphaGo Zero, **v1 default**) | Promote if the candidate scores ≥ 55% over 400 games at 400 sims | Never regresses; catches bugs | Costs about 10–15% of GPU time; small real gains can be rejected, so progress stalls |
| `latest` (AlphaZero, Leela) | Always promote unless score < 45% | Faster progress, simpler | Noisy generations can temporarily regress |

**Early stopping (rounds).** The match is played in rounds of `gating.round_games` (100).
After each *complete* round (inside a round the short, decisive games finish first, so a
running score would be biased) it stops if the 99% confidence interval of the score is
entirely above the bar (promote) or entirely below it (reject); otherwise it plays on, up to
`gating.games`, where the usual rule decides. Close calls are judged exactly as before; only
lopsided matches get shorter, which is most of them early in a run (`small-v1` gen 1 scored
80%: decided after 100 of 400 games). Matches never reuse search trees.

**Refilled rounds (2026-12-05).** A round's wall time is set by its *longest* game (about 250
plies against an average of 118), during which only a few games keep the GPU busy. Rounds are
therefore no longer barriers: as games finish, their slots start the next round's games, and
a round counts once every game *numbered* below its end has finished (choosing by number,
never by finishing time, keeps the sample unbiased). Games still running when the match
stops are discarded. The longest game stays the critical path, so the two other levers
shorten its moves: fewer simulations, and more leaves per game per batch
(`gating.max_leaves_per_tree`, matches only; with 8 a 200-sim move is 25 GPU round trips,
with 32 about 7, at the cost of a little search sharpness for *both* nets). Measured on
`small-v2` gen 16 vs 15, 200 games at 200 sims: old barrier code 303 s, refilled rounds 244 s,
plus 32 leaves 151 s; the old setting (100 games at 400 sims) took 275 s. `medium.yaml` uses
200 sims, 200 games in rounds of 100, 32 leaves. `gating.resign_threshold` can also
adjudicate hopeless games; it saved little (151 → 149 s) and is off by default.

**Regression rollback.** A rejected candidate is still trained further (AlphaGo Zero), but
one scoring below `gating.regression_floor` (45%) has regressed, usually from a bad step
rather than noise. The next train stage then starts again from the best net's weights and
optimiser state (`state.json` `"train_from"`; `meta.json` of the result records
`"rolled_back_from"`), and `gating/rollback` is logged.

Matches: no noise, τ = 0 after exactly `gating.opening_plies` (8) seeded random plies, each
opening played twice with colours swapped (`SelfPlayManager` in match mode; each batch is split
by `batch_roots()` because the player to move at a game's root owns that whole search). The
55% threshold over 400 games is about 2 standard errors above 50%.

**Policy:** run Phases 2–3 with `gate` (it is the best bug detector). In Phase 4, if 3
consecutive candidates are rejected while the ladder shows them not weaker (within error
bars), switch to `latest` with the 45% floor.

### Rating ladder (every 5 generations)

The new checkpoint plays 100 games against each of 6 existing members (nearest in
generation, plus gen 0); results go to `ladder/pairs.json`. This is an incremental gauntlet
rather than a full round-robin, so the cost grows linearly.

**Self-play Elo** (`eval.rating`, `eval.progress`). All gating and ladder games are fitted
together by maximum likelihood under the Elo model (draws as half points, a BayesElo-style
prior of one virtual draw per pairing so 100% scores stay finite, standard errors from the
curvature of the log-likelihood), with the run's first generation fixed at 0. With gating
alone every net met one opponent, so the fit equals the old chained gating Elo; ladder games
add cross-links that tighten it. Either way it is a **private, inflated scale**: nets that
only meet their own family learn to beat each other's habits, and every promotion passed a
noisy filter. `small-v2` gen 16 is "+2700" on it, which says nothing about human ratings.

### Anchor (occasional, measurement only)

To say "about 1700" we need opponents with known ratings. `eval.anchor` plays the net
(800 nodes per move, the app's default; no noise, best move) against Stockfish with
`UCI_LimitStrength=true` at a fixed movetime, in rounds of 100 games (colour-swapped pairs
from random 8-ply openings). Each round is played at the `UCI_Elo` level nearest the current
estimate (a 50% score carries the most information), and all rounds are fitted together with
every level as a fixed anchor. Stockfish 16+ fits `UCI_Elo` (1320–3190) to the **CCRL Blitz**
engine rating list, not to FIDE, Lichess or Chess.com, so report "≈ X on Stockfish's UCI_Elo
scale at 800 nodes". `chesszero anchor` rates any checkpoint; `chesszero loop` anchors the
best net every `ladder.anchor.every_n_generations` and at the end. Results go to
`anchor/results.json` (games in `anchor/gen_*.jsonl`), and the app's engine picker shows this
number. **These games are never used for training** (pure zero). Stockfish (GPL) is
downloaded to the gitignored `tools/` and only ever run as a separate process.

## 13. File formats

### 13.1 Training data chunk (`.npz`, `DATA_FORMAT_VERSION = 1`)

Path: `runs/<run>/selfplay/gen_<G:05d>/chunk_<K:06d>.npz`, written atomically by
`chesszero.data.format.write_chunk`. N samples, M policy entries:

| Array | dtype | Shape | Meaning |
|---|---|---|---|
| `pieces` | uint64 | (N, 12) | bitboards, planes 0–11, side-to-move view |
| `meta` | uint8 | (N, 4) | flags, ep_square (255 = none), rule50, reserved |
| `policy_offsets` | uint32 | (N+1) | sample i → entries `[off[i], off[i+1])` |
| `policy_index` | uint16 | (M) | policy index (0..1857) of **every legal move** |
| `policy_prob` | float16 | (M) | search probability (0 = legal but unvisited) |
| `result` | int8 | (N) | +1 / 0 / −1, side-to-move view |
| `root_wdl` | float16 | (N, 3) | search W/D/L at the root |
| `plies_left` | uint16 | (N) | plies until game end |
| `game_id` | uint32 | (N) | game index within the chunk |
| `format_version` | uint16 | (1) | 1 |
| `generation` | uint32 | (1) | generation of the net that played |

Alongside each chunk: `games_<K:06d>.pgn` with headers `[Generation]`, `[Sims]`,
`[Result]`, `[Termination]` (`checkmate`, `resign`, `stalemate`, `insufficient_material`,
`fifty_move_rule`, `threefold_repetition`, `max_plies`), `[ResignDisabled]`. Chunks hold
64 games each; the `.npz` is written after its PGN and marks the chunk as complete.

### 13.2 Checkpoint

```
runs/<run>/checkpoints/gen_00042/
  model.safetensors  fp32 weights (the EMA weights when train.ema_decay > 0)
  config.json        {"arch": "transformer", "d_model": 256, ..., "encoding_version": 1,
                      "policy_map_version": 1, "arch_version": 2, "num_planes": 22,
                      "policy_size": 1858, "chesszero_version": "0.1.0"}
  meta.json          {"generation": 42, "parent": 41, "games_total": 210000,
                      "samples_total": 6.7e6, "train_steps_total": 26000,
                      "gating": {"opponent": 41, "w": 130, "d": 190, "l": 80, "promoted": true},
                      "created": "2026-12-03T12:00:00Z"}
  train_state.pt     {"optimizer": AdamW state, "step": int, "raw_model", "ema_model"}
                     (kept for the newest 3 generations and the current best)
runs/<run>/state.json  {"generation": 42, "best_generation": 42, "stage": "selfplay"}
                       (+ "train_from": B after a regression, until the next train stage)
```

`meta.json` is written last, so a checkpoint directory without it is incomplete and ignored.
`arch_version` (``chesszero.constants.ARCH_VERSION``) names the network layout: a checkpoint
with another version (or none: pre-Phase-4 checkpoints are version 1) is refused with a
clear error rather than loaded into the wrong layers. Bump it with any change that renames
parameters or adds layers whose switch defaults to on.
`state.json` stages: `selfplay` (best net plays `selfplay/gen_G`) → `train` (checkpoint G →
G + 1 on the window) → `gate` (G + 1 vs best) → next generation. A crash repeats at most the
current stage (self-play resumes chunk by chunk). The LR schedule is a function of
`train_steps_total`, so editing `train.lr` in the config and restarting is how LR drops work.

### 13.3 Run directory

```
runs/<run>/
  config.yaml            copy of the config used (edits are recorded per generation in meta.json)
  state.json
  selfplay/gen_*/        chunks + PGNs
  checkpoints/gen_*/
  gating/gen_*.pgn
  ladder/games.pgn, pairs.json
  anchor/results.json, gen_*.jsonl
  progress.json          self-play + anchored Elo (§13.4)
  tb/                    TensorBoard logs
  PAUSE                  create this file to stop cleanly at the next safe point
```

### 13.4 `progress.json` (ratings → app)

```json
{"version": 2, "updated": "2026-12-04T12:00:00Z", "anchor": "gen_00000 = 0",
 "entries": [{"generation": 0, "elo": 0.0, "ci95": 0.0, "games_seen": 0}],
 "anchored_scale": "Stockfish UCI_Elo (CCRL Blitz)",
 "anchored": [{"generation": 16, "elo": 1650.0, "ci95": 70.0, "games": 200, "nodes": 800,
               "movetime_ms": 100, "levels": [{"elo": 1650, "wins": 40, "draws": 20, "losses": 40}]}]}
```

`entries` is the self-play Elo (relative, inflated); `anchored` the Stockfish-scale Elo of the
generations that were anchored. The app's engine picker shows only `anchored`.

### 13.5 Release artefacts (Hugging Face model repo)

```
README.md                       model card
gen_00120/model.safetensors     + config.json + model.onnx (fp32) + model.fp16.onnx
gen_00060/...                   selected earlier generations (or git tags gen-60, gen-120)
progress.json
```

ONNX contract: input `planes` float32 [batch, 22, 8, 8] (dynamic batch); outputs `policy`
[batch, 1858], `wdl` [batch, 3], optional `moves_left` [batch]. Every export is verified
against PyTorch on 100 positions (max abs diff < 1e-3 in fp32, < 0.1 in fp16; measured on
`small-v2` gen 16: 9e-6 and 6e-3). Exported with the dynamo exporter at opset 18; the
exporter's `Reshape(allowzero=1)` nodes are rewritten to `allowzero=0` when their target
shape is a constant without zeros (identical semantics), because DirectML rejects
`allowzero=1`. The fp16 model casts inside the graph, so inputs and outputs stay float32.

## 14. Desktop app

```mermaid
flowchart LR
    subgraph Frontend["Svelte UI"]
        board["Board (cm-chessboard)<br/>drag & drop · legal-move dots · arrows"]
        evalbar["Eval bar + eval graph"]
        think["Thinking panel<br/>multi-PV · depth · nodes · nps<br/>policy heatmap toggle"]
        pick["Opponent picker<br/>generation + nodes/time"]
        prog["Progress page<br/>Elo vs generation · sample games"]
    end
    subgraph Backend["src-tauri (Rust)"]
        cmds["commands / events"]
        slotA["engine thread A"]
        slotB["engine thread B<br/>(engine-vs-engine)"]
    end
    eng["cz-engine + cz-infer (ort)<br/>DirectML → CPU fallback"]
    Frontend <--> cmds
    cmds --> slotA --> eng
    cmds --> slotB --> eng
```

- **Threads:** each engine slot runs on its own `std::thread` and takes jobs from a
  channel; a shared `AtomicBool` stops searches, and job ids make sure a stop meant for an
  old search never ends a newer one (`app/src-tauri/src/slot.rs`). Matches run on a
  blocking worker with their own two engines. Info events are throttled to 5/s.
- **One tree, batched:** the app has one position, so `Engine::analyse` gathers up to
  `batch_size` leaves from the same tree per network call, kept apart by virtual loss; a
  collision (a leaf already in the batch) ends the batch early. Batch 32 on a GPU, 16 on
  the CPU (`cz_engine::default_batch_size`). The tree is reused when the next request
  continues the same game.
- **Devices:** DirectML on Windows (any DX12 GPU, Blackwell included; `DirectML.dll` ships
  with the app), else CPU; the CUDA provider is an opt-in cargo feature (`cuda`, needs the
  CUDA 13 + cuDNN 9 DLLs, not measured). GPU sessions are compiled for a **fixed batch**
  (ONNX Runtime's free-dimension override) and smaller calls are padded: with a dynamic
  batch DirectML ran 1.6-6× slower (FEASIBILITY §10). The UI shows the device in use. Measured with `small`
  (FEASIBILITY §10): about 8,700 nodes/s on DirectML, 130-170 nodes/s on the CPU (a 10-layer
  transformer costs ~1 GFLOP per position, so the earlier "few thousand on CPU" estimate was
  wrong; 800 nodes still takes ~6 s per move on the CPU).
- **Eval display (always from White's view):** if Black is to move, swap W and L first.
  - W/D/L %: shown directly.
  - Eval bar height = White's expected score `E = W + D/2` (no centipawns needed).
  - Centipawns: `cp = ln((1+Q)/(1−Q)) / 0.00368208`, with `Q = W − L`, clamped to ±20.00
    (`cz_engine::eval`). +1.00 ≈ 59% expected score, +3.00 ≈ 75%. This is a display
    convention, not Stockfish-comparable.
  - Eval graph: winning chances `Q = W − L` per ply (the inverse of the cp formula, as on
    Lichess). A linear ±10.00 cp axis drew typical games as a flat line.
- **"Depth" in MCTS:** reported as the average depth of the evaluated leaves, with
  `seldepth` = the deepest leaf (Leela convention).
- **Policy overlay:** red arrows for the raw network's top 3 moves next to the blue arrow
  of the search's best move, plus the policy's top 5 in the thinking panel. This shows
  *intuition vs calculation*.
- **Rules:** chess.js (BSD-2) gives the UI legal targets, SAN and PGN; Rust is the authority
  for engine moves, and every engine move is replayed through chess.js, so a disagreement
  between the two rule engines shows up as an error instead of a silent desync.
- **Packaging:** `tauri-action` in GitHub Actions builds Windows (.msi/.exe), macOS (.dmg) and
  Linux (.AppImage/.deb) installers. Models are downloaded from Hugging Face on first run
  (optional) or placed in the models folder.

## 15. Monitoring

TensorBoard scalars (`runs/<run>/tb`), grouped by prefix:

| Group | Metrics | Healthy looks like |
|---|---|---|
| `train/` | loss_policy, loss_value, loss_mlh, lr, grad_norm, policy_entropy, kl(π‖p), value_accuracy | losses fall then flatten; entropy falls slowly, not to ~0 |
| `selfplay/` | games_per_hour, evals_per_sec, avg_plies, draw_rate, decisive_rate, max_plies_rate, resign_rate, resign_false_positive_rate, white_score | draw rate rises gradually (not to > 90% early); FP rate < 5% |
| `gating/` | score, elo_diff, promoted | mostly promoted early, fewer later |
| `elo/` | best, candidate: chained gating Elo vs gen 0 (`eval.elo.chained_elo`) | rising; inflated, use for trend only |
| `time/` | selfplay_seconds, train_seconds, gate_seconds per generation | self-play the largest share |
| `ladder/` | elo, ci95 *(Phase 4)* | rising curve, flattening over time |
| `system/` | gpu_util, gpu_mem, gpu_temp, cpu_util, disk_free_gb *(not logged yet; `scripts/bench_selfplay.py` measures them)* | GPU > 80% during self-play |

**Elo table and graph at any time:** `python scripts/elo_progress.py --config configs/small.yaml`
rebuilds `progress.json` and prints every generation's self-play Elo (±2 SE, W-D-L,
promoted/rejected) next to its anchored Elo, and writes `runs/<run>/elo.csv` and `elo.svg`.
The self-play scale has no real-world meaning and is inflated: on `tiny-v1` the chain said
gen 10 = +1404 while gen 10 vs gen 0 directly measured +727, and `small-v2` gen 16 reads
+2700 although it loses to 2000-rated Chess.com bots. Only the anchored column (§12) is
comparable with other engines. TensorBoard: `elo/best` (self-play), `elo/anchored`.

## 16. Licences

| Item | Licence | Use |
|---|---|---|
| ChessZero | MIT | — |
| cozy-chess, PyO3, rust-numpy, ort, Tauri, thiserror, rand | MIT and/or Apache-2.0 | linked |
| PyTorch, numpy, safetensors, PyYAML, TensorBoard | BSD / Apache-2.0 / MIT | imported |
| Svelte, cm-chessboard | MIT | bundled in the app |
| chess.js | BSD-2-Clause | bundled in the app |
| ONNX Runtime | MIT | loaded by `ort` |
| Stockfish | GPL-3.0 | **external program only** (anchor matches) |
| Leela Chess Zero, shakmaty, python-chess, chessground | GPL-3.0 | **not used**: read docs and papers, copy no code |

Copying or linking GPL code would make ChessZero a derivative work under the GPL. Running a
GPL program as a separate process and exchanging text (UCI, PGN) does not.
