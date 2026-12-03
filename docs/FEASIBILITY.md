# Feasibility: can one RTX 5070 Ti teach itself club-level chess?

**Short answer: yes, probably, in a few months of mostly-unattended GPU time. But the
numbers below are estimates with wide error bars, and Phase 3 exists to replace them with
measurements.**

> 🔶 **Every number marked *(est.)* is a back-of-envelope estimate.** Phase 3 measures the
> real values and fills the *Measured* columns. Update this file when you do.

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
| tiny transformer | 1.0 M | 0.11 G | ~180k | 30–60k (CPU/MCTS-bound) | **181–188k** (bf16, compiled, pipelined; 48k before) |
| **small transformer** | 5.7 M | 0.71 G | ~28k | **10–25k** | _ |
| medium transformer | 15 M | 1.9 G | ~10k | 4–9k | _ |
| ResNet 10×128 | ~6 M | 0.4 G | ~50k | 15–40k | _ |

### Games per day

Assumptions *(est.)*: average game 130 plies once play is sensible (early random-ish games
run longer, up to the 450-ply cap); PCR p = 0.25 with 400/80 sims → 160 sims/move; tree reuse
saves about 25% → **~120 new evaluations per move → ~15,600 per game**. Resignation would cut
this further and is not counted here.

| Model | Evals/s (mid) | Games/hour | Games / 24 h of self-play | Samples/game | **Measured games/h** |
|---|---|---|---|---|---|
| tiny | 45k | ~10,400 | ~250k | ~32 | **~60k** (early gens: ~80 plies, ~19 samples/game) |
| **small** | 15k | **~3,500** | **~83k** | ~32 | _ |
| medium | 6k | ~1,400 | ~33k | ~32 | _ |
| ResNet 10×128 | 25k | ~5,800 | ~140k | ~32 | _ |

**Hobby reality factor:** the GPU is also your daily machine. Plan for about **50% effective
availability** (overnight, workdays while you're out), so `small` gives **~40k games/day**
*(est.)*.

Training is cheap in comparison: `small` trains at roughly 10–15k samples/s *(est.)*. A day of
self-play (~1.3M samples) × reuse 4 takes about 7 minutes of training. Gating (400 games at 400
sims) costs about 20 min per generation, and the ladder about 15 min per 5 generations.
Self-play stays at ≥ 80% of GPU time.

**Measured (Phase 2, `tiny`, 2000 games/generation):** self-play ~2 min, training ~10 s,
gating (200 games at 200 sims) ~2.5 min, so roughly **5 minutes per generation**. Gating is
now about half of each generation; at Phase 4 scale, `gating.games` / `gating.sims` or the
`latest` mode are the levers if it dominates.

## 3. How many games to reach each Elo band?

> ⚠️ **This is the least certain table in the project.** Published small-scale chess-zero
> results are sparse, and results vary with settings. Treat the ranges as order-of-magnitude
> guides and replace them with your own ladder data.

| Band (anchored, see ARCHITECTURE §12) | Typical behaviour | Games, `small` net *(est.)* | Days at ~40k games/day *(est.)* |
|---|---|---|---|
| beats random 100% | captures free pieces, finds mate-in-1 sometimes | 10k–50k | < 1–2 |
| ~1000 | stops hanging pieces | 50k–200k | 2–5 |
| ~1400 | basic tactics, sensible development | 200k–600k | 5–15 |
| **~1800** | solid club tactics, simple endgames | **0.6M–2M** | **15–50** |
| **~2200** | strong club; may need `medium` | **2M–6M** | **50–150** |

So the v1 goal (1800) is about **2–7 weeks of GPU time**, and the stretch goal (2200) is
about **2–5 months** *(est.)*. That matches a "several months, hobby pace" plan, and leaves
time for one restart.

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
| Training sample (raw) | ~250 B | sample | 99 B position + ~35 legal moves × 4 B + targets |
| Training sample (`.npz` compressed) | ~120 B | sample | bitboards compress well |
| Per game (~32 samples) + PGN | ~5 KB | game | |
| Per generation (5,000 games) | ~25 MB | generation | |
| **1M games** | **~5 GB** | | |
| 5M games | ~25 GB | | |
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
| ONNX Runtime (Rust `ort` / Python `onnxruntime-gpu`) | a build with CUDA 12.x + cuDNN 9 that includes sm_120 kernels or compatible PTX | **verify in Phase 0/5** with `check_env.py --onnx`; CPU fallback is always available |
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
