# Feasibility: can one RTX 5070 Ti teach itself club-level chess?

**Short answer: yes, probably, in a few months of mostly-unattended GPU time. But the
numbers below are estimates with wide error bars, and Phase 3 exists to replace them with
measurements.**

> 🔶 **Every number marked *(est.)* is a back-of-envelope estimate.** Phase 3 measures the
> real values and fills the *Measured* columns. Update this file when you do.
>
> ✅ **Phase 3 measurements (2026-12-04, RTX 5070 Ti + Ryzen 9 5900X):** self-play is 2–4×
> faster than estimated. `small` makes **~11–17k games/hour** (estimate: 3,500), and the GPU
> is 99–100% busy. Reproduce with `python scripts/bench_selfplay.py`.

---

## 1. The compute gap, and why club level is still realistic

| | AlphaZero (2018) | Leela Chess Zero | ChessZero v1 |
|---|---|---|---|
| Self-play hardware | 5,000 first-generation TPUs | thousands of volunteer GPUs, for years | 1 × RTX 5070 Ti, part-time |
| Training games | ~44 million | hundreds of millions per main run | ~1–5 million *(est.)* |
| Network | 20-block × 256 ResNet (~ tens of M params) | up to ~190 M-param transformers (BT4) | 1–15 M params |
| Target | superhuman | superhuman | **club level, 1800–2200** |

The gap is about 3–4 orders of magnitude. Club level is still within reach because:

1. **The target is far lower.** AlphaZero passed Stockfish 8 (about 3400 on computer rating
   lists). 1800–2200 human-ish strength needs a far less refined value function. In
   published self-play curves, the bottom of the curve rises steeply: most Elo per game
   comes early.
2. **Search does much of the work.** Even a mediocre network with a few hundred simulations
   plays much stronger than the network alone. The search fixes tactics the network misses.
3. **Small networks learn faster per game.** They saturate sooner, but our target should sit
   below where a 5 M-parameter net saturates: small Leela-family nets played far above club
   level, though they were trained on much more data than we will generate *(est.)*.
4. **Efficiency techniques that came after AlphaZero.** KataGo reported about a 50× reduction
   in compute to reach a given strength in Go (playout cap randomisation, better targets,
   window schedule, and more). We use the cheapest of these (ARCHITECTURE §10).

**Realistic ceiling on this hardware:** roughly 2200–2500 on the Stockfish `UCI_Elo` scale
with `small`/`medium` nets and a few million games *(est.)*. Going beyond that needs bigger
networks *and* an order of magnitude more games, which is out of reach for a hobby schedule.

## 2. Self-play throughput (the bottleneck)

### GPU budget

The RTX 5070 Ti peaks at roughly **90 TFLOPS dense bf16 with fp32 accumulation**
*(est. from spec sheets; `check_env.py` prints a measured large-matmul figure)*. Small-batch
inference of small networks reaches perhaps **15–35%** of that. We assume about 20 TFLOPS effective.

### Evaluations per second

| Model | Params | FLOPs/eval | Theoretical evals/s at 20 TFLOPS | Realistic evals/s *(est.)* | **Measured (Phase 3)** |
|---|---|---|---|---|---|
| tiny transformer | 1.0 M | 0.11 G | ~180k | 30–60k (CPU/MCTS-bound) | **160–185k** (bf16, compiled, pipelined; 48k before) |
| **small transformer** | 5.7 M | 0.71 G | ~28k | **10–25k** | **51–54k** (≈ 38 TFLOPS effective) |
| medium transformer | 15 M | 1.9 G | ~10k | 4–9k | **26k** |
| ResNet 10×128 | ~6 M | 0.4 G | ~50k | 15–40k | _ (built in Phase 4) |

Measured with `scripts/bench_selfplay.py` (random nets, after warm-up), per-manager batch
256 / 512 / 1024 (`concurrent_games` = 2 × batch):

| Model | batch 256 | batch 512 | batch 1024 | GPU busy (CUDA events) | sims/move (tree reuse) |
|---|---|---|---|---|---|
| tiny | 59k | 101–109k | 162–183k | 81–89% | 68 (of 80) |
| small | 44k | 52–54k | 51–54k | 99–100% | 123–134 (of 160) |
| medium | 26k | 26k | 26k | 94–96% (nvidia-smi) | 103–133 (of 160) |

`small` and `medium` saturate the GPU from batch 512 on; `tiny` keeps gaining up to 1024 and is
then partly limited by the CPU side (Rust ~37% of wall time). The GPU budget assumption below
(20 TFLOPS effective) was pessimistic: `small` reaches about 38.

**Phase 4 network (measured 2026-12-04).** Phase 4 added RMSNorm, QK-norm, SwiGLU, a
relative-position bias, an input MLP and Leela-style *smolgen* (a per-position attention
bias computed in every layer). Same benchmark, `small`, batch 512, random nets; every row is
100% GPU-busy, so evals/s compares the networks directly (the games/h and sims/move columns
of these runs used the early-generation 200/40 budget and are not comparable):

| `small` variant | Params | evals/s | vs Phase 3 net |
|---|---|---|---|
| Phase 3 net (no Phase 4 layers) | 5.7 M | 51–54k | — |
| Phase 4, smolgen off | 7.5 M | 47.6k | −10% |
| Phase 4, smolgen hidden 256 × per-head 256 (first version) | 19.2 M | 37.5k | −29% |
| Phase 4, smolgen 256 × 64 | 14.4 M | 40.4k | −24% |
| **Phase 4, smolgen 128 × 64 (`configs/small.yaml`)** | **11.1 M** | **40.9k** | **−23%** |

Most of smolgen's cost is computing a 64 × 64 bias per head in every layer (and the float
attention mask it needs), not its parameter count: shrinking it from 11.7 M to 3.6 M
parameters gains only 9%. Whether smolgen earns its 14% (vs. off) in playing strength is an
open Phase 4.6 experiment; Leela reports it as one of its larger gains per FLOP.

**Choosing the network size (measured 2026-12-04).** Same benchmark, batch 512, Phase 4
layers (smolgen 128 × 64) on every size, random nets, all 100% GPU-busy:

| Config | Shape | Params | evals/s | vs `small` | Games/h at small-v2's game mix *(est.)* | Games per 10 h |
|---|---|---|---|---|---|---|
| `small` | 256 × 10 | 11.1 M | 40.8k | 1.00 | ~14k (measured: 5,000 games in ~1,280 s) | ~140k |
| `medium` | 384 × 12 | 23.7 M | 18.7k | 0.46 | ~6.4k | ~64k |
| "large" (not a config) | 512 × 12 | 38.4 M | 12.0k | 0.29 | ~4.1k | ~41k |

Self-play inference is the whole cost: training a generation takes ~50 s for `small` against
~21 min of self-play. FP8 inference (`selfplay.fp8_inference`, needs `torchao`) gave `small`
41.7k evals/s (+2%, noise level); the `medium` FP8 graph took over 10 minutes to compile
without finishing, so it was not measured. A bigger net learns more per game but gets fewer
games: `large` would see ~41k games overnight, less than `small-v2` has played in total,
while its value head already overfits on `small`'s data (val value loss 0.88 vs train 0.75
at gen 16). `medium` is the largest size that still roughly doubles the data overnight, and
`chesszero bootstrap` starts it from `small-v2`'s 64k games instead of from random.

Slightly bigger `medium` shapes, measured in one session (medium read 17.0k there against 18.7k
above: about ±9% between sessions, so compare within the table):

| Shape | Params | evals/s | vs 384 × 12 | Peak training memory, batch 1024 (1 / 2 micro-batches) |
|---|---|---|---|---|
| 384 × 12 (`medium-v1`, bootstrapped) | 23.7 M | 17.0k | — | 13.2 / 6.8 GiB reserved |
| 384 × 14 (`medium-v2`, bootstrapped) | 27.4 M | 15.0k | −11% | 15.0 GiB (OOM) / 7.9 GiB |
| **400 × 14, 10 heads of 40 (`configs/medium.yaml`, `medium400-v1`)** | 29.0 M | 14.4k | −16% | — / 8.1 GiB |
| 448 × 12 | 30.5 M | 14.0k | −17% | — |
| 448 × 14 | 35.4 M | 12.3k | −27% | — |

384 × 14 was tried first (depth: the smallest slowdown, and each layer is one more round of
every square attending to every other square). Bootstrapped the same way on `small-v2`'s
games, its gen 17 scored +53 =73 −74 (44.8%, −37 ± 39 Elo) against 384 × 12's gen 17 at 200
sims, with the same final training loss: on 65k games both nets learn what the data holds,
so the extra capacity buys nothing *on that data*. The final choice (2026-12-05, the user's
call) is a fresh run from scratch at 400 × 14 (`configs/medium.yaml`, run `medium400-v1`):
capacity for when the data grows, at 16% fewer games than 384 × 12. 398 was the first
request, but a width must split evenly over the heads (398 = 2 × 199); 400 with 10 heads of
40 keeps the head size a multiple of 8 for the fast attention kernels. **Training memory, not inference, is the
limit on 16 GB:** at batch 1024 the 384 × 12 trainer alone reserves 13.2 GiB, too much next to
the loop's cached self-play and gating nets, so `train.micro_batches: 2` (gradient
accumulation, the identical update) is on for `medium`.

**`large` on a Colab A100 80 GB (2026-12-05, not yet measured).** `configs/large.yaml` is
768 × 15, 24 heads of 32, smolgen 256 × 64: 105.8 M params, 3.6× `medium`. It runs through
`notebooks/colab_a100.ipynb`, which clones the repo, builds the Rust core, mirrors the run to
Google Drive and resumes after a disconnect. *(est.)* If evals/s scale with work per position,
it would reach ~4k evals/s on the 5070 Ti; the A100 has ~2.2× its memory bandwidth, so roughly
medium's games/h is the hope, not a measurement. 80 GB lets it train at batch 1024 without
micro-batches (~35 GiB estimated) and run 1024-position self-play batches. Record the
notebook's benchmark cell here before trusting any games/h figure.

**Inference compile mode (2026-12-05).** `max-autotune-no-cudagraphs` (`inference.COMPILE_MODE`)
lifts 400 × 14 from 13.7k to 15.7–15.9k evals/s at batch 512 (+14–16%, identical logits):
autotuning picks faster matrix-multiply kernels for the 400/800-wide layers. It costs ~2 min
of tuning per new batch shape (~6 min before the first gating), cached on disk. CUDA graphs
gave +2%, dropping the unused heads nothing, and other head counts were slower (5 × 80: 13.2k;
8 × 50: 10.7k, since 50 is not a multiple of 8). Batches now pad to the next of
`inference.BUCKETS` instead of a multiple of 256, which cut gating from 130 s to 110 s.

### Games per day

Assumptions *(est.)*: average game 130 plies once play is sensible (early random-ish games
run longer, up to the 450-ply cap); PCR p = 0.25 with 400/80 sims → 160 sims/move; tree reuse
saves about 25% → **~120 new evaluations per move → ~15,600 per game**. Resignation would cut
this further and is not counted here.

| Model | Evals/s (mid) | Games/hour | Games / 24 h of self-play | Samples/game | **Measured games/h** |
|---|---|---|---|---|---|
| tiny | 45k | ~10,400 | ~250k | ~32 | **~60k** (early gens: ~80 plies, ~19 samples/game) |
| **small** | 15k | **~3,500** | **~83k** | ~32 | **~11–17k** (projected, see below) |
| medium | 6k | ~1,400 | ~33k | ~32 | **~5–10k** |

Measured games/hour need a trained net (random nets play odd, long games), so the `small`
and `medium` figures are projected: measured evals/s ÷ (measured sims/move × game length),
for 90 plies (what `tiny` gen 10 plays) to 130 plies (the estimate above).
| ResNet 10×128 | 25k | ~5,800 | ~140k | ~32 | _ |

**Hobby reality factor:** the GPU is also your daily machine. Plan for about **50% effective
availability** (overnight, workdays while you're out), so `small` gives **~40k games/day**
*(est.)*.

Training is cheap in comparison: `small` trains at roughly 10–15k samples/s *(est.)*; measured
**10.6k samples/s** (96 ms per 1024-sample step, of which 6 ms is sampling on the CPU). A day of
self-play (~1.3M samples) × reuse 4 takes about 7 minutes of training. Gating (400 games at 400
sims) costs about 20 min per generation *(est.)*; with multi-leaf match batching it is about
14M evaluations, **~5 min** at the measured rate. The ladder adds about 15 min per 5
generations. Self-play stays at ≥ 70% of GPU time.

**Measured per generation, `small` (5,000 games):** `small-v1` gen 0 took 23.2 min: self-play
17.2 (steady rate ~20k games/h), training 0.6, gating 5.4, stage switches ~0.6. Since then
self-play keeps its games in progress across generations (saves the ~3 min of discarded,
half-played games) and gating stops early when the result is clear (lopsided matches:
~1.5 min instead of 5.4), so expect **~17–19 min** per generation early in a run and
~20–22 min once gating results get close *(est. from the gen-0 measurements)*. The earlier
projection was **~25–32 minutes**, so about **9,000–12,000 games per GPU-hour** including all
overheads, or **~110–145k games per day** at 50% availability (estimate: 40k).

**Measured (Phase 2, `tiny`, 2000 games/generation):** self-play ~2 min, training ~10 s,
gating (200 games at 200 sims) ~2.5 min, so roughly **5 minutes per generation**. Gating is
now about half of each generation; at Phase 4 scale, `gating.games` / `gating.sims` or the
`latest` mode are the levers if it dominates.

## 3. How many games to reach each Elo band?

> ⚠️ **This is the least certain table in the project.** Published small-scale chess-zero
> results are sparse, and results vary with settings. Treat the ranges as order-of-magnitude
> guides and replace them with your own ladder data.

| Band (anchored, see ARCHITECTURE §12) | Typical behaviour | Games, `small` net *(est.)* | Days at ~40k games/day *(est.)* | **Days at ~125k/day (Phase 3 measured rate)** |
|---|---|---|---|---|
| beats random 100% | captures free pieces, finds mate-in-1 sometimes | 10k–50k | < 1–2 | < 1 (seen: `tiny` gen 1, 2,000 games) |
| ~1000 | stops hanging pieces | 50k–200k | 2–5 | 0.5–2 |
| ~1400 | basic tactics, sensible development | 200k–600k | 5–15 | 2–5 |
| **~1800** | solid club tactics, simple endgames | **0.6M–2M** | **15–50** | **5–16** |
| **~2200** | strong club; may need `medium` | **2M–6M** | **50–150** | **16–48** |

So the v1 goal (1800) was estimated at **2–7 weeks of GPU time**; at the measured throughput
it is **about 1–2.5 weeks**, and the stretch goal (2200) about **2–7 weeks** instead of 2–5
months. The games-per-band column is still an estimate (only Phase 4's ladder can replace
it), so treat the new days as "3× faster than planned", not as a promise.

## 4. Pure zero at small scale: problems and mitigations

| Problem | What you see | Mitigations (in order) |
|---|---|---|
| **Slow early learning** | First generations look identical; no decisive games | Smaller `games_per_generation` early (1,000); short games via `max_plies`; measure how often random-vs-random games end in checkmate (roughly 1 in 6 or 7 *(est.)*: there is signal from the start); tiny net first |
| **Endless games** | `max_plies_rate` high, games of 450 plies | `max_plies` cap; the rule-50 plane lets the net learn the 50-move rule; resignation once the value head is reliable; optional moves-left head |
| **Draw collapse** | `draw_rate` → 90%+, entropy falls, Elo stalls | Random opening plies (0–4), Dirichlet noise, temperature for the first 30 plies; don't lower noise; check that white_score isn't stuck at 0.5 because of a bug |
| **Value-head overfitting** | value loss on fresh data ≫ training value loss | KataGo window (don't train on too little data); PCR (fewer, better samples per game); weight decay; `value_q_mix` 0.25; lower `target_sample_reuse` |
| **Resign false positives** | wins thrown away; FP rate > 5% | 10% resign-disabled games; enable resign only from gen 10; auto-adjust threshold |
| **Policy collapse** | policy entropy → ~0, one opening every game | more noise / temperature plies; check the Dirichlet code (a common silent bug) |

## 5. Transformer from scratch

- **Data hunger:** transformers have weaker built-in assumptions (inductive bias) than
  convolutions, so they can need more data early on. Leela's BT nets were trained on huge
  amounts of data. *Mitigation:* the Phase 4.3 bake-off and the stall rule (PLAN.md).
- **Inference cost:** 64 tokens × 10 layers is cheap, but attention and LayerNorm kernels are
  less optimised than convolutions for tiny batches. *Mitigation:* batch ≥ 256, bf16,
  optional `torch.compile`; measure in Phase 3.
- **Switching criteria:** see PLAN.md, "The transformer vs ResNet decision point". In short:
  ResNet wins if it is ≥ 50 Elo stronger at equal time with an equal-or-better trend.

## 6. Hobby pace: long runs on a shared PC

- **Resumable by design:** atomic chunk and checkpoint writes; `state.json` stage
  machine; `chesszero loop` resumes after crashes, reboots and Windows updates.
- **Stopping cleanly:** create `runs/<run>/PAUSE`; the loop finishes the current chunk and
  exits. Use this before gaming or video calls.
- **Scheduling:** Windows Task Scheduler starts `chesszero loop` at 23:00 and creates `PAUSE` at
  07:30; it runs all day on workdays while you're out. Set Windows Update "active hours" to
  avoid surprise reboots.
- **Power, heat, noise:** cap the board's power with `nvidia-smi -pl 220` (admin; the
  5070 Ti defaults to about 300 W). Expect roughly 5–10% less throughput for about 25% less
  power, heat and noise *(est.; measure)*. Set a quieter fan curve overnight. 220 W × 12 h is
  about 2.6 kWh/day, so check your electricity price.
- **Monitoring:** a 2-minute daily look at TensorBoard (`selfplay/games_per_hour`,
  `draw_rate`, `train/loss_value`, `ladder/elo`), plus a log line when a generation is
  promoted or rejected.

## 7. Storage

| Item | Size *(est.)* | Per | Notes |
|---|---|---|---|
| Training sample (raw) | ~250 B (**measured ~210 B**) | sample | 99 B position + ~35 legal moves × 4 B + targets (measured: 24 legal moves/sample) |
| Training sample (`.npz` compressed) | ~120 B (**measured 56 B**) | sample | bitboards compress well (3.8×) |
| Per game (~32 samples) + PGN | ~5 KB (**measured 2.0 KB**: 1.2 KB `.npz` + 0.8 KB PGN) | game | `tiny`, ~21 samples/game |
| Chunk (64 games) | **measured 72 KiB** | chunk | |
| Per generation (5,000 games) | ~25 MB (**~10 MB**) | generation | |
| **1M games** | **~5 GB (~2 GB measured rate)** | | |
| 5M games | ~25 GB (~10 GB) | | |
| Checkpoint, `small`, weights only (fp32) | ~23 MB | generation | keep all: 300 gens ≈ 7 GB |
| `train_state.pt` (AdamW moments) | ~70 MB | | keep newest 3 |
| ONNX export | ~23 MB (fp32), ~12 MB (fp16) | selected gens | |

**Retention policy:**
1. Keep every chunk inside the current replay window plus a margin (last ~3M samples ≈ 0.5 GB).
2. Older chunks: move to a second disk, or delete. Keep every 10th generation's chunks if you
   plan to publish a dataset.
3. Keep **all** PGNs (small) and all weights-only checkpoints (the app and ladder need them).
4. Reserve **200 GB** on an SSD; you will probably use < 50 GB.

## 8. Blackwell (RTX 5070 Ti, sm_120) compatibility

| Component | Requirement | Status on this PC (2026-12-03) |
|---|---|---|
| NVIDIA driver | ≥ 570 (CUDA 12.8 support) | 616.92 ✓ |
| CUDA toolkit (only to compile GPU code) | 12.8+ | 12.8 ✓ |
| PyTorch | ≥ 2.7 built with CUDA ≥ 12.8 (`cu128` or newer wheel index) | install in Phase 0; `check_env.py` checks for sm_120 kernels |
| bf16 | native on Blackwell | `check_env.py` |
| ONNX Runtime (Rust `ort` / Python `onnxruntime-gpu`) | a build with CUDA 12.x + cuDNN 9 that includes sm_120 kernels or compatible PTX | **2026-12-04:** `ort` 2.0.0-rc.15 (ONNX Runtime 1.31) with **DirectML** runs on the 5070 Ti and matches PyTorch (§10); the CUDA provider was not needed and is untested |
| TensorRT (optional, via ORT) | 10.8+ | optional |
| `torch.compile` on Windows | Triton for Windows | optional; skip if troublesome |

**Typical symptom of a mismatch:** `CUDA error: no kernel image is available for execution on
the device`. Fix it by installing the right wheel or ORT build, never by downgrading the driver.

## 9. Complexity for a learner: the hard parts

| Difficulty | Part | Why it's hard | Where to simplify |
|---|---|---|---|
| 🔴 | MCTS correctness | Sign/perspective bugs give plausible-looking nonsense | Tic-tac-toe tests first; one leaf per tree (no virtual loss) in self-play |
| 🔴 | Debugging "not learning" | No error, just a flat curve | Overfit-one-batch; mate-in-1 check; tic-tac-toe loop; read PGNs |
| 🟠 | PyO3 + numpy + GIL | Lifetimes, dtypes, contiguity | One call per batch; float32 C-contiguous only; copy rather than borrow at first |
| 🟠 | Throughput engineering | CPU/GPU overlap, profiling in two languages | Stop at "good enough" (Phase 3 exit); design B is optional |
| 🟠 | Long-run operations | Crashes, disk, reboots | Atomic writes + resume from day one (Phase 2) |
| 🟡 | Transformer details | Attention policy head mapping | Start from `nn.TransformerEncoderLayer`; ResNet fallback |
| 🟡 | Tauri + Svelte + ORT | Three new technologies at once | It's Phase 5; build the CPU-only path first |
| 🟢 | Rules / perft | Well-trodden | cozy-chess does the heavy lifting |

**If something has to go,** drop features in this order: Gumbel → moves-left head → design B
→ engine-vs-engine mode → DirectML/CUDA in the app (keep CPU) → custom movegen. The core
(rules → MCTS → loop → ladder → minimal app) is what makes ChessZero.

## 10. Desktop app: engine speed (measured 2026-12-04)

`small-v2` gen 16 (transformer 10 × 256, smolgen, 11.1 M parameters) exported to ONNX
(`chesszero export`, fp32 and fp16), run from Rust through `ort` 2.0.0-rc.15 / ONNX
Runtime 1.31. Measured with
`cargo run --release -p cz-engine --features directml --example bench_analyse -- models/small-v2/gen_00016 <gpu|cpu> 3000`,
nothing else on the GPU. Search numbers are the mean of the start position and a
middlegame, 3 s each.

**Export accuracy** (100 random positions vs PyTorch): fp32 max abs diff 9.1e-6, fp16 6.1e-3.
Rust's encoder + ORT reproduce PyTorch's logits on the reference FENs within 1e-3 (CPU) and
1e-2 (DirectML) (`phase5_ort_matches_pytorch_reference`).

**Raw network, positions/s**

| Batch | CPU (5900X, fp32) | DirectML, dynamic batch (first try, see note) | DirectML, fixed batch (fp16) |
|---|---|---|---|
| 1 | 109 | 100 | 641 |
| 8 | 184 | 61 | 3,954 |
| 32 | 154 | 216 | 8,353 |
| 64 | 156 | 466 | 10,822 |
| 256 | 156 | 1,648 | 12,957 |

Two lessons: (1) DirectML needs **fixed input shapes**. In a clean A/B on the same fp32
model (Python `onnxruntime-directml` 1.24), a dynamic batch axis ran 1.6-6× slower than a
fixed one (batch 1: 75 vs 473/s; 32: 1,916 vs 6,027; 256: 5,641 vs 9,194). The "first
try" column is worse still because it also used a different graph-optimisation level and
ran while an export kept the CPU busy. So GPU sessions are compiled for one batch size
(ONNX Runtime's free-dimension override) and smaller calls are padded. (2) A 10-layer transformer costs about 1 GFLOP per
position: the CPU tops out near 150 positions/s, not the "few thousand" first estimated
(ARCHITECTURE §14). For comparison, PyTorch + CUDA does about 41k positions/s at batch 512
in self-play (§2); DirectML at batch 256 reaches about a third of that, which is plenty for
one board.

**Search (`Engine::analyse`, one tree, virtual loss), nodes/s**

| Leaves per batch | DirectML | CPU |
|---|---|---|
| 1 | 710 | 81 |
| 8 | 4,160 | 110 |
| 16 | 6,930 | 133 |
| **32 (GPU default)** | **8,660** | 148 |
| 64 | 11,540 | 153 |

Defaults: batch 32 on a GPU (64 is 33% faster, but every extra leaf in a batch is chosen with
staler statistics) and 16 on the CPU. In the running app: about 8,200 nodes/s on DirectML
(depth 7/14 after 2.6 s in a middlegame) and 172 nodes/s on the CPU; an 800-node move takes
about 0.1 s on the GPU and 5-6 s on the CPU. A 2-game match at 64 nodes/move takes 3 s.
