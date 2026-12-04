# ChessZero development plan

A phased roadmap for one person working evenings and weekends (about **6–10 hours a week**).
Each phase is split into **milestones that each teach one new thing** before the next
builds on it. Every phase ends with **exit criteria you can test**, mostly by switching on
tests that already exist in the repository.

**Learning focus.** You already write Rust and Python fluently, so the "Teaches" and "You will
learn" sections below name the **machine-learning and chess-engine** ideas each milestone
covers, not language features. Coding is the means; understanding self-play RL, network
design and engine search is the goal. Time estimates assume the hours go into experiments and
reading, not into learning the languages.

| Phase | Theme | One-line goal | Your time | Calendar (est.) |
|---|---|---|---|---|
| 0 | Foundations | Tools work, CI is green, you can read the code | 6–12 h | 1–2 weeks |
| 1 | Chess core in Rust | Correct rules, encodings, bindings, a pure-MCTS player | 30–50 h | 4–6 weeks |
| 2 | Tiny end-to-end loop | The full AlphaZero loop runs and learns *something* | 30–50 h | 4–6 weeks |
| 3 | Throughput | Self-play fast enough for a real run; real numbers in FEASIBILITY.md | 15–30 h | 2–4 weeks |
| 4 | The real run | A small transformer reaches club level; Elo ladder | 20–40 h (+ weeks of GPU) | 6–12 weeks |
| 5 | Desktop app | Play, analyse and compare generations natively | 30–60 h | 4–8 weeks (overlaps Phase 4) |
| 6 | Release | Weights on Hugging Face, installers on GitHub, a write-up | 8–16 h | 1–2 weeks |

**Total: roughly 5–9 months.** Phase 5 overlaps Phase 4 because the GPU trains unattended
while you build the app.

```mermaid
gantt
    dateFormat  YYYY-MM-DD
    axisFormat  %b
    section Build
    Phase 0 Foundations      :p0, 2026-12-07, 10d
    Phase 1 Chess core       :p1, after p0, 35d
    Phase 2 Tiny loop        :p2, after p1, 35d
    Phase 3 Throughput       :p3, after p2, 21d
    section Run
    Phase 4 Real run (GPU)   :p4, after p3, 70d
    section App and release
    Phase 5 Desktop app      :p5, after p3, 50d
    Phase 6 Release          :p6, after p4, 10d
```

(The dates are illustrative; slip them freely. This is a hobby.)

### How to use this plan

- Work one milestone at a time.
- **"Phase n is done"** means: `CHESSZERO_PHASE=n pytest` passes, `cargo test --workspace --exclude cz-py -- --include-ignored phase<n>` passes (and all earlier phases'
  tests still pass), and the exit criteria below are ticked.
- Keep a `docs/JOURNAL.md` with a dated line per session: what you did, what broke, what you
  measured. It is the best debugging tool for RL and the raw material for the write-up.
- When stuck for more than two sessions on one thing, use the simplification ladder at the
  end of this document.

---

## Phase 0: Foundations

**Goal:** a working toolchain on Windows with the RTX 5070 Ti, green CI, and a mental model
of the repository.

### Milestones

| # | Milestone | Teaches |
|---|---|---|
| 0.1 | Toolchain installed and verified | CUDA on Blackwell (sm_120, bf16), PyTorch wheels |
| 0.2 | The repo builds and tests pass locally and in CI | the PyO3/maturin bridge between search and training |
| 0.3 | Code-reading checkpoint | How the AlphaZero pieces map onto this codebase |

### Tasks

- [x] Update the NVIDIA driver (this machine has 616.92 ✓; Blackwell needs ≥ 570) and keep
      the CUDA 12.8 toolkit (installed ✓; only needed for building GPU code, since PyTorch
      wheels bundle their own CUDA runtime).
- [x] `rustup update stable`; confirm `cargo clippy` and `cargo fmt` work.
- [x] `uv venv --python 3.13`, install PyTorch from the **cu128 (or newer) index**, then
      `uv pip install -e ".[dev]"`.
- [x] `python scripts/check_env.py`: all `[ok]`, including "sm_120 kernels present".
- [x] `cargo test --workspace --exclude cz-py` and `pytest`: green.
- [x] Create a GitHub repository, push, and confirm the CI workflow is green. Replace
      `YOUR-GITHUB-USER` in `Cargo.toml`.
- [x] Read README → ARCHITECTURE §1–§5 → the `lib.rs` of every crate → `selfplay/driver.py`.
      Write a half-page summary in your own words in `docs/JOURNAL.md`.
- [x] Learning checkpoint: AlphaZero explainer + Surag Nair's tutorial.

### You will learn
The shape of the AlphaZero loop and where each part lives (Rust search and self-play, PyTorch
training, Python orchestration); how CUDA versions interact (driver ≥ runtime; Blackwell =
sm_120 = CUDA 12.8+); and what bf16 throughput the GPU actually gives you, which bounds every
later estimate.

### Exit criteria
- `check_env.py` passes, with a bf16 matmul throughput figure noted in the JOURNAL.
- CI green on GitHub for a trivial commit.
- You can explain, without notes, what `prepare_batch` and `apply_batch` do.

### Risks
| Risk | Mitigation |
|---|---|
| A CPU-only or old-CUDA PyTorch wheel gets installed ("no kernel image is available") | Always install torch from the `cu128`+ index; `check_env.py` checks for sm_120 |
| maturin build fails on Windows (MSVC missing) | Install the "Desktop development with C++" workload of Visual Studio Build Tools |
| Python 3.14 is too new for some wheel | Use 3.13 for the venv (uv downloads it) |

**Time:** 6–12 h.

---

## Phase 1: Chess core in Rust

**Goal:** correct chess rules, the encodings the network will see, Python bindings, and two
sanity-check players: random and pure MCTS with random rollouts.

### Milestones

| # | Milestone | Teaches | Code |
|---|---|---|---|
| 1.1 | Rules wrapper + perft | What perft is and why it is the ground truth for move generation | `board.rs`, `perft.rs`, `tests/perft.rs` |
| 1.2 | Repetitions, outcomes, UCI conversion | Zobrist hashing, draw rules, castling edge cases | `board.rs` |
| 1.3 | Board → planes encoding | Bitboards, bit tricks, the mirrored perspective | `encode.rs` |
| 1.4 | Move ↔ policy index | How a policy head represents chess moves (the 1858-move space) | `policy_map.rs` |
| 1.5 | MCTS on tic-tac-toe | UCT/PUCT, exploration vs exploitation, perspective flipping | `cz-mcts/search.rs`, `tests/tictactoe.rs` |
| 1.6 | Pure MCTS for chess + PyO3 | Why random rollouts are weak in chess, and what a value network replaces | `evaluator.rs`, `cz-py` |

### Tasks
- [x] 1.1 Implement `perft`. Run `cargo test -p cz-chess --release -- --include-ignored phase1_perft`.
- [x] 1.2 Implement `repetitions`, `outcome`, `to_uci`, `parse_uci` (watch cozy-chess's
      king-takes-rook castling).
- [x] 1.3 Implement `EncodedPosition::from_position` and `write_planes`. Add a test that
      the all-ones plane is all ones and that piece planes contain exactly 32 bits at startpos.
- [x] 1.4 Generate the 1858 table. Tests: bijection; every legal move in perft positions up to
      depth 3 maps to `Some(index)`; side-to-move mirroring round-trips.
- [x] 1.5 Implement `select_leaf`, `apply`, `root_visits`; make both tic-tac-toe tests pass;
      add "MCTS never loses to random over 200 tic-tac-toe games".
- [x] 1.6 Implement `RolloutEvaluator`; write `scripts/play_pure_mcts.py` (or a Rust example)
      in which pure MCTS (1000 rollouts/move) plays a random mover for 100 games.
      (Done as `cargo run --release -p cz-chess --example pure_mcts`: +99 =1 -0, 99.5%.)
- [x] Expose `legal_moves`, `perft` and an `encode_fen` helper in `_core`;
      `CHESSZERO_PHASE=1 pytest` passes.
- [ ] *Optional side quest:* write your own magic- or PEXT-bitboard move generator in a
      `cz-movegen` crate and check it against cozy-chess with the same perft suite.

### You will learn
How chess engines represent boards (bitboards) and verify move generation (perft); the
repetition and draw rules an engine must get exactly right; how moves become a fixed-size
policy vector; MCTS from first principles, before any neural network is involved.

### Exit criteria
- The perft suite (6 positions, depth 4–5) passes in release mode, in < 10 s.
- `cargo test --workspace --exclude cz-py -- --include-ignored phase1` passes.
- `CHESSZERO_PHASE=1 pytest` passes.
- Pure MCTS beats the random mover by ≥ 95% score over 100 games (it should be about 100%).
- The policy-map tests prove that every legal move in the test positions is representable.

### Risks
| Risk | Mitigation |
|---|---|
| Borrow checker fights with trees | Arena + indices (already designed); never hold `&mut Node` across calls |
| Sign/perspective bug in backup | Tic-tac-toe tests catch it; write the convention on a sticky note |
| Castling/en-passant encoding mistakes | Mirror-symmetry test (already in `encode.rs`) plus perft positions 2–5 |
| Spending months on a custom movegen | It is optional; timebox it to 2 weekends |

**Time:** 30–50 h.

---

## Phase 2: Tiny end-to-end loop

**Goal:** the full self-play → train → evaluate loop runs and demonstrably learns. This phase
is about **correctness, not strength**.

### Milestones

| # | Milestone | Teaches |
|---|---|---|
| 2.1 | Tiny transformer forward/backward on random data | attention, policy/value heads, autocast, optimisers, overfitting as a test |
| 2.2 | *(Optional, recommended)* AlphaZero on tic-tac-toe | the loop on a game that trains in minutes |
| 2.3 | Self-play driver for chess (design A) | batching across games, the data format |
| 2.4 | Replay buffer + loss + trainer + checkpoints | supervised learning from self-generated data |
| 2.5 | Matches and gating | measuring strength statistically |
| 2.6 | `chesszero loop` with resume | the generation lifecycle and what state an RL run must keep |

### Tasks
- [x] 2.1 Implement `ChessTransformer` (start with `nn.TransformerEncoderLayer`,
      `norm_first=True`), then `test_transformer_shapes`. Overfit a single batch of 64
      random targets to near-zero loss (this proves the gradients flow).
- [ ] 2.2 *(Skipped: went straight to chess.)* Optional: add a `Game` impl for tic-tac-toe in Python-callable form (or a small
      pure-Python loop) with a 2-layer MLP; train until it never loses to perfect play.
      Half a weekend, and it de-risks everything after it.
- [x] 2.3 Implement `SelfPlayManager::prepare_batch / apply_batch / drain_finished`, Dirichlet
      noise, temperature, `legal_move_priors`, `max_plies`, PGN writing, and the Python driver.
- [x] 2.4 Implement `unpack_planes` (test it against Rust `write_planes` via `encode_fen`),
      `ReplayBuffer`, `chesszero_loss`, `train_generation`, `save/load_checkpoint`.
- [x] 2.5 Implement `play_match`; gating with `mode: gate`.
- [x] 2.6 Wire up `chesszero loop` with `state.json` and a `PAUSE` file; kill the process in
      the middle of training and confirm it resumes.
- [x] Run `configs/debug.yaml` for a few generations (CPU OK), then `configs/tiny.yaml` on
      the GPU for ~10 generations (one or two evenings of GPU time).
      (After the throughput work a `tiny` generation takes about 5 minutes; see FEASIBILITY.md.)

### You will learn
PyTorch and transformers from the ground up, the AlphaZero algorithm end to end, and how to
tell whether an RL system is learning (loss curves are not enough: matches are).

### Exit criteria
- `CHESSZERO_PHASE=2 pytest` passes, including `unpack_planes` vs Rust consistency.
- The tiny run produces ≥ 10 generations without manual intervention, and resumes after a
  forced kill.
- **Learning is visible:** gen 10 scores ≥ 90% against gen 0 (random) over 200 games, and
  the policy loss on a held-out chunk is clearly below its gen-1 value.
- Mate-in-1 sanity check: on 50 mate-in-1 positions you set up by hand (written as FEN, no
  engine needed), the 200-simulation search finds the mate in ≥ 90%.

**Results (2026-12-04, run `tiny-v1`): all met.**

| Criterion | Result |
|---|---|
| `CHESSZERO_PHASE=2 pytest` | passes (CI runs phase 2) |
| ≥ 10 generations, resume after a forced kill | 10 generations; killed mid-training (`taskkill /F /T`) in gen 0, restarted, the train stage was redone from checkpoint 0 and the run carried on |
| gen 10 vs gen 0, 200 games at 200 sims | **+197 =0 −3 (98.5% ± 1.7%)** |
| Held-out policy loss (gen-10 games) | gen 1: 2.937 (KL 0.587) → gen 10: 2.775 (KL 0.425); value loss 1.125 → 0.793, value accuracy 35% → 63% |
| Mate-in-1, 200 sims | 42/50 at first (a trained policy gives unusual mates tiny priors). Fixed by the mate-in-one shortcut (ARCHITECTURE §9): **50/50** |

Other observations: gating promoted 8 of 10 candidates (gens 7 and 9 rejected at 53% and
50.5%); per-generation gains shrank from 95% to 55–58% as expected; draw rate stayed at
23–31% with no colour bias; sample games are legal but weak (gen 10 still hangs its queen).
`scripts/mate_in_1.py` and `scripts/heldout_loss.py` reproduce the checks; the suite is
generated from seeded random games by `scripts/make_mate_in_1.py`.

### Risks
| Risk | Mitigation |
|---|---|
| "It trains but doesn't improve" (silent bug) | Overfit-one-batch test; the tic-tac-toe loop; the mate-in-1 check; inspect a PGN per generation |
| Policy target / legal-mask mismatch | The `unpack_planes` vs Rust test; assert that targets sum to 1 |
| Value perspective bug (learns to lose) | Check `white_score` ≈ balanced; gen 1 vs gen 0 must win |
| Python/Rust interface churn | Keep `_core.pyi` and ARCHITECTURE §5 updated in the same commit |

**Time:** 30–50 h.

---

## Phase 3: Throughput

**Goal:** make self-play fast enough for Phase 4, and replace the estimates in
[FEASIBILITY.md](FEASIBILITY.md) with measured numbers.

### Milestones

| # | Milestone | Teaches |
|---|---|---|
| 3.1 | Benchmark harness (`scripts/bench_selfplay.py`) | measuring before optimising |
| 3.2 | Profiling: Rust (`cargo flamegraph`/`samply`), Python (`py-spy`), GPU (`nsys`, `nvidia-smi`) | finding the real bottleneck |
| 3.3 | Pipeline: double-buffered managers, fixed batch size, pinned memory, GIL release | overlapping CPU and GPU work |
| 3.4 | Tree reuse, PCR, resign, random openings | the algorithmic speed-ups of §10 |
| 3.5 | (Optional) `torch.compile` / CUDA graphs; design B via `OrtBackend` | when the easy wins are gone |

### Tasks
- [x] Benchmark evals/s and games/hour for tiny, small and ResNet at batch sizes 256, 512 and 1024.
      (Done for tiny, small and medium with `scripts/bench_selfplay.py`; the ResNet is built in
      Phase 4 and benchmarked there.)
- [x] Profile and fix the top bottleneck, re-measure, repeat 2–3 times.
- [x] Implement `Search::advance` (tree reuse), resign with disabled fraction, and PCR.
- [x] Measure storage per game and the real chunk size.
- [x] **Update FEASIBILITY.md** "Measured" columns and the time-to-target estimates.

### You will learn
Where the time goes in self-play RL (search vs inference vs glue); batched leaf evaluation and
virtual loss; why "GPU 100% busy" is the goal; and how KataGo's tricks (PCR, resign, tree
reuse) buy training signal per GPU-hour.

### Exit criteria
- The benchmark table is filled in FEASIBILITY.md with measured numbers for ≥ 2 model sizes.
- GPU utilisation ≥ 80% during self-play with the `small` config (or a written explanation of
  what limits it).
- `small` config: ≥ 1,500 games/hour (about the 50% mark of the estimate). If you are below
  that, revisit the model size before Phase 4.
- `CHESSZERO_PHASE=3 pytest` passes (add tests for tree reuse and PCR bookkeeping).

**Results (2026-12-04): all met.**

| Criterion | Result |
|---|---|
| Benchmark table, ≥ 2 sizes | tiny 160–185k, small 51–54k, medium 26k evals/s (FEASIBILITY §2) |
| GPU ≥ 80% busy, `small` | **99–100%** by CUDA events (87–93% by nvidia-smi sampling) |
| `small` ≥ 1,500 games/hour | **~11–17k games/hour** projected (measured evals/s ÷ measured sims/move × 90–130 plies) |
| `CHESSZERO_PHASE=3 pytest` | passes; Rust `phase3_*` tests cover `Search::advance` and PCR bookkeeping |

The bottleneck chain, one fix at a time (evals/s for `tiny` unless noted):

| Step | Bottleneck found | Fix | Result |
|---|---|---|---|
| 1 | GPU idle during Rust work; one CPU core | two pipelined managers; rayon; GIL released | 48k → 78k |
| 2 | autocast: fp32 LayerNorm, casts, no fused path | bf16 inference copy; compact inputs unpacked on the GPU | → 145k |
| 3 | LayerNorm 32% of GPU time | compile-friendly encoder block + `torch.compile` | → 181–188k |
| 4 | gating tail: tiny batches, 85% of each generation | multi-leaf match batching (virtual loss) | gating 800 s → 150 s |
| 5 | wasted search: subtree thrown away every move | tree reuse | 15–20% fewer evals per game |
| 6 | (`small`) is anything left besides the network? | CUDA events: pipeline speed = compiled forward speed | nothing left; CUDA graphs tried, rejected |

Also in this phase: resignation's false-positive check now adjusts the threshold
automatically (ARCHITECTURE §10), and storage is measured at ~2 KB per game (FEASIBILITY §7).

### Risks
| Risk | Mitigation |
|---|---|
| Optimising the wrong thing | Profile first; one change at a time; keep a table of measurements |
| CPU-bound MCTS (GPU idle) | Rayon over game slots; fewer allocations per node; bigger batches |
| `torch.compile` on Windows breaks | Skip it; it is optional |

**Time:** 15–30 h.

---

## Phase 4: The real run

**Goal:** train the `small` transformer from zero to club level, with gating, a rating
ladder, and a monitoring dashboard. Include the **transformer-vs-ResNet decision point**.

### Milestones

| # | Milestone | Teaches |
|---|---|---|
| 4.1 | Monitoring: TensorBoard groups from ARCHITECTURE §15; a daily 2-minute health check | reading RL training curves |
| 4.2 | Ladder: maximum-likelihood Elo fit (`eval.rating`), `progress.json`, gauntlet scheduling | rating systems |
| 4.3 | **Bake-off: transformer vs ResNet** (decision point) | controlled experiments |
| 4.4 | The long run, with resign, LR drops, draw-rate watch | patience and discipline |
| 4.5 | Anchor against Stockfish UCI_Elo | calibrating claims |
| 4.6 | *(Optional)* one experiment: Gumbel, moves-left head, value-q mix, or history planes | ablations |

### The transformer vs ResNet decision point (4.3)

Run both `configs/small.yaml` and `configs/resnet.yaml` **from scratch for the same wall-clock
budget** (about 2–3 days of GPU each, roughly 150–250k games), with identical self-play settings.
Then compare:

1. Head-to-head: 400 games at **equal nodes** (800) *and* 400 games at **equal time**
   (100 ms/move).
2. Ladder Elo of each run's latest generation against the shared gen-0 anchor.
3. Trend: Elo gained over the last third of the budget.

**Decision rule:**
- Choose the **transformer** unless the ResNet is ≥ 50 Elo stronger at equal time *and*
  its trend is at least as steep.
- Choose the **ResNet** if it wins that comparison; the transformer then becomes a later
  experiment.
- **Mid-run stall rule** (whichever is chosen): if ladder Elo gains < 25 over 300k games
  *after* an LR drop, and value-loss / policy-entropy curves are flat, try one more LR drop.
  Then, if training a ResNet from that run's replay data (a cheap distillation check) beats
  the stalled net, switch architecture and continue with the same data.

### Tasks
- [x] Implement the ResNet (`test_resnet_shapes`), ladder and UCI client.
- [x] Replace Ordo with our own maximum-likelihood fit (`eval.rating`); `progress.json` v2
      carries the self-play Elo and the anchored Elo (`test_rating.py`).
- [x] Wire the Stockfish anchor: `chesszero anchor`, and `chesszero loop` every
      `ladder.anchor.every_n_generations` (adaptive `UCI_Elo` levels, Stockfish 19 in `tools/`).
      Tested against a fake UCI engine only so far; first real anchor still to run.
- [x] `chesszero bootstrap`: start a bigger net from an earlier run's self-play games.
- [ ] Bake-off and decision (write it up in the JOURNAL with numbers).
- [ ] Long run: weekly ladder review; LR drop ×0.3 when the ladder flattens; switch gating
      to `latest` if the rejection rule in ARCHITECTURE §12 fires.
- [ ] Anchor `small-v2` gen 16 (200 games, 800 nodes) for a real number on the old net.
- [ ] Overnight from-scratch run `medium400-v1` (400×14, 29.0 M, `configs/medium.yaml`); the loop
      anchors every 5 generations.
- [ ] Back up `checkpoints/` (weights only) weekly to a second disk.

### Results so far
| Date | What | Number |
|---|---|---|
| 2026-12-04 | `small` (Phase 4 net, smolgen 128 × 64, 11.1 M params) self-play throughput, batch 512 | 40.9k evals/s, GPU 100% busy (Phase 3 net: 51–54k); details in FEASIBILITY §2 |
| 2026-12-04 | Pre-Phase-4 checkpoints (`tiny-v1`, first `small-v1`) | refused (`arch_version` 1); restart under a new `run.name` |
| 2026-12-04 | `small-v2` after 16 generations (62.5k games, ~7.5 h) | self-play Elo +2700 (chained); beat its author, but blunders against 2000-rated Chess.com bots: the self-play scale is not a human scale, hence the anchor |
| 2026-12-04 | Self-play throughput by size, batch 512 | small 40.8k, medium (384×12, 23.7 M) 18.7k, 512×12 (38.4 M) 12.0k evals/s; FP8 on small +2% (FEASIBILITY §2) |
| 2026-12-05 | Gating cost, gen 16 vs 15 (`bench_gating.py`) | old setting (100 games at 400 sims) 275 s (logged 280–315 s/gen); 200 games at 200 sims: old code 303 s, refilled rounds 244 s, + 32 leaves/batch 151 s |
| 2026-12-05 | `medium-v1` gen 17 = `medium` bootstrapped on `small-v2`'s 64.9k games (2,753 steps, 13 min) | vs `small-v2` gen 16, 200 games at 200 sims: +129 =31 −40, 72.3% (+166 ± 46 Elo) before any self-play of its own |
| 2026-12-05 | 384×14 (`medium-v2`) vs 384×12 (`medium-v1`), both bootstrapped, gen 17, 200 games at 200 sims | +53 =73 −74, 44.8% (−37 ± 39 Elo): deeper is not stronger on 65k games |
| 2026-12-05 | Review (Codex + Antigravity) fixes | anchor: batch sized for multi-leaf search (would have crashed the loop at gen 5), Rust-side repetition history, UCI read deadlines, trigger on gated generation; gating: drain kept an early verdict with a later prefix, zero-variance rounds stopped at once |
| 2026-12-05 | Inference `torch.compile` mode, 400×14, batch 512 | default 13.7k evals/s; `max-autotune-no-cudagraphs` 15.7–15.9k (+14–16%, same outputs; ~2 min tuning per new shape, cached); `reduce-overhead` 14.0k; dropping unused heads 13.7k (no gain); 5 heads of 80 13.2k, 8 of 50 10.7k |
| 2026-12-05 | Gating, 200 games at 200 sims, 32 leaves (small-v2 16 vs 15) | 151 s → 130 s (max-autotune) → 110 s (finer batch buckets: gating's ~275-row halves no longer padded to 512) |
| 2026-12-05 | Anchor at 800 nodes, 50 games vs an instant fake engine | 207 s → 41 s with 8 leaves per search per GPU call |
| 2026-12-05 | Final config: 400×14, 10 heads of 40, from scratch (`medium400-v1`) | 29.0 M params, 14.4k evals/s (384×12: 17.0k same session), 8.1 GiB peak training with 2 micro-batches |
| 2026-12-05 | Peak training memory, batch 1024 | 384×12 13.2 GiB, 384×14 15.0 GiB → OOM; with `train.micro_batches: 2` 6.8 / 7.9 GiB (FEASIBILITY §2) |

### You will learn
How RL training really behaves (plateaus, collapses, recoveries), experiment discipline, and
how to make honest strength claims.

### Exit criteria
- `progress.json` shows a monotonic-ish Elo curve over ≥ 50 rated generations.
- **v1 target:** the best generation scores ≥ 50% against Stockfish `UCI_Elo=1800` at the
  documented settings (stretch: ≥ 50% vs 2200).
- The decision record (D6) is updated with the bake-off result.

### Risks
| Risk | Mitigation |
|---|---|
| Draw collapse (both sides shuffle, value → "draw" everywhere) | Random opening plies, Dirichlet noise, `max_plies` check, watch `draw_rate`; lower `temperature_plies` cut-off only later |
| Value overfitting (value loss on new data ≫ train) | Bigger window, fewer samples per game (PCR), weight decay, `value_q_mix` 0.25 |
| Resign false positives | 10% disabled games; auto-adjust the threshold |
| Run dies during a Windows update | Resumable loop; Windows Update active hours; the `PAUSE` file |
| Plateau at ~1500 | Gating → latest; LR drop; then the medium model |

**Time:** 20–40 h of your time; 6–12 weeks of GPU time.

---

## Phase 5: Desktop app

**Goal:** a native app to play against any generation, analyse positions with the engine's
"thinking" visible, watch two generations play, and see the training progress.

Before writing UI code, create a short `DESIGN.md` (colours, type scale, spacing as CSS
custom properties) so every component draws from one set of tokens.

### Milestones

| # | Milestone | Teaches |
|---|---|---|
| 5.1 | Tauri + Svelte hello world; a board you can move pieces on (chess.js legality) | Tauri commands, Svelte components |
| 5.2 | ONNX export (verified) + `OrtBackend` + `Engine::analyse` in `cz-engine` | ONNX, ORT providers, Rust threads/channels |
| 5.3 | Play vs engine: opponent picker (generation + nodes/time) | Tauri events, state management |
| 5.4 | Eval bar, W/D/L %, centipawns, eval graph | translating model outputs for humans |
| 5.5 | Thinking panel: multi-PV, depth, nodes, nps; policy arrows/heatmap toggle | virtual loss and single-tree batching |
| 5.6 | Engine vs engine with live evals | two engine slots |
| 5.7 | Training progress page (Elo chart + sample game per generation) | data visualisation |
| 5.8 | PGN/FEN import/export, move-list navigation, CPU fallback, settings | polish |

### Tasks
- [x] `chesszero export` → `models/<run>/gen_XXXXX/` (ONNX fp32 + optional fp16, config,
      meta, `reference.json`), verified against PyTorch (`test_export.py`).
- [x] `OrtBackend`: DirectML → CPU, fixed-batch GPU sessions; cross-language check
      `phase5_ort_matches_pytorch_reference` (`CHESSZERO_TEST_MODEL=<gen dir>`).
- [x] `cz-engine`: `Engine::analyse` (one tree, virtual loss, multi-PV, stop, throttled
      info, tree reuse), `raw_policy`, checkpoint scan, engine games + PGN (`matchplay`).
- [x] `app/DESIGN.md` + tokens; Tauri 2 + SvelteKit (static) app: Play, Analyse, Engine
      match, Progress, Settings.
- [ ] The Progress page shows a chained-gating estimate until the ladder runs (Ordo is not
      installed yet, so there is no `progress.json`); then it shows ladder Elo + CIs.
- [ ] Installers and Hugging Face download: Phase 6.

### Results
| Date | What | Number |
|---|---|---|
| 2026-12-04 | ONNX export of `small-v2` gen 16 vs PyTorch, 100 positions | max abs diff 9.1e-6 (fp32), 6.1e-3 (fp16) |
| 2026-12-04 | Search speed in the app, `small` net, 32 leaves/batch | 8,700 nodes/s DirectML (5070 Ti), 130-170 nodes/s CPU (5900X); details FEASIBILITY §10 |
| 2026-12-04 | DirectML with fixed vs dynamic batch | fixed 1.6-6× faster: GPU sessions are compiled per batch size |
| 2026-12-04 | Self-play + gating PGNs (Rust) loaded by chess.js | 4,524 games, 493,168 plies, 0 failures |
| 2026-12-04 | Gen 16 vs gen 0 in the app, 2 games, 64 nodes | 1.5-0.5 (mate; threefold repetition) |

### Exit criteria
- `cargo test -p cz-engine` covers `analyse` with `DummyBackend` (multi-PV sorted by visits,
  `stop` works, info throttled).
- The app runs on this PC on GPU and with `device: cpu`; the UI shows which device is in use.
- You can play a full game against gen N, import a PGN, step through it with the eval graph,
  and watch gen A vs gen B.
- Accessibility basics: keyboard move entry (type UCI/SAN), visible focus, sufficient contrast.

**Status (2026-12-04): all met.** 21 `cz-engine` tests (multi-PV sorted by visits, stop
from another thread, ≤ 5 infos/s, tree reuse, mate, PGN). The app, driven through its
WebView, ran on DirectML and on `device: cpu` with the device in the header; played a full
game against gen 16 (mated in 30 moves), imported a PGN, analysed every move into the eval
graph, and ran gen 16 vs gen 0. Keyboard move entry (SAN/UCI), arrow-key navigation and a
keyboard-operable eval graph; focus ring and text contrast ≥ 4.5:1 in both themes
(app/DESIGN.md).

### Risks
| Risk | Mitigation |
|---|---|
| ORT CUDA provider doesn't support sm_120 yet | CPU first (fine for small nets); DirectML; or a newer ORT build. **Outcome:** DirectML works on sm_120 and is the default |
| Frontend scope creep | Ship 5.1–5.4 first; 5.5–5.8 are increments |
| Two rule engines (chess.js + Rust) disagree | Rust is the authority for engine moves; test PGNs from self-play load in chess.js |

**Time:** 30–60 h (overlaps Phase 4).

---

## Phase 6: Release

### Tasks
- [ ] `chesszero export` → `model.safetensors` + `config.json` + `model.onnx` (+ fp16) per
      selected generation; verification against PyTorch.
- [ ] Hugging Face model repo: model card (`export/model_card.py`), one subfolder per selected
      generation (or tags `gen-60`, `gen-120`), `progress.json`.
- [ ] *(Optional)* Self-play games as a Hugging Face dataset (PGN + the `.npz` schema
      documented), licensed like the weights.
- [ ] GitHub Actions release workflow with `tauri-apps/tauri-action` (Windows, macOS, Linux)
      triggered by tags `v*`; attach installers to a GitHub Release.
- [ ] Write-up / blog post: what was built, the curves, what failed, compute used.

### Model card checklist
Training method (pure self-play, no human or engine data) · architecture and parameter count
· compute (GPU, hours, games, generations) · Elo ladder chart and anchored estimates with
error bars and settings · limitations (no tablebases, no opening book, Elo-scale caveats,
weak at very low nodes) · intended use (study, play, research; not for cheating) · licence
(MIT) · citations.

### Exit criteria
- `pip`-free reproduction: a stranger can download the app, then a model from HF, and play.
- The HF card renders, with the chart and numbers.
- A GitHub release with three installers produced by CI.

**Time:** 8–16 h.

---

## Decision points at a glance

| When | Decision | Rule |
|---|---|---|
| Phase 3 end | Design A → B? | B only if GPU < 70% busy *and* > 15% of time in Python glue. **Decided: stay with A** (GPU 99–100% busy with `small`) |
| Phase 3 end | Which model size for Phase 4? | `small` if ≥ 1,500 games/h; otherwise `tiny` + ResNet comparison. **Decided: `small`** (~11–17k games/h) |
| Phase 4.3 | Transformer vs ResNet | Bake-off rule above |
| Phase 4 run | Gate vs latest | 3 consecutive rejections not supported by the ladder → latest |
| Phase 4 run | LR drop | Ladder flat for ~20 generations → LR × 0.3 |
| Phase 4 run | Bigger model | `small` plateaus below target after 2 LR drops → `medium`, warm-started on the same replay data |

## When you get stuck: the simplification ladder

Climb down one rung at a time:

1. **Shrink the problem:** tic-tac-toe instead of chess; `debug.yaml` instead of `small.yaml`.
2. **Drop concurrency:** 1 game, 1 thread, batch size 1, until correct, then scale up.
3. **Drop the transformer:** use the ResNet (more forgiving, well documented).
4. **Drop PCR/resign/reuse:** plain AlphaZero settings (800 sims, no tricks), slower but simpler.
5. **Drop the app's GPU path:** CPU ONNX only.
6. **Drop Tauri:** a minimal web page served locally, talking to a tiny Rust HTTP server.
7. **Ask for help:** Leela Chess Zero Discord, r/reinforcementlearning, the PyO3 and Tauri
   GitHub discussions, with a minimal reproduction.
