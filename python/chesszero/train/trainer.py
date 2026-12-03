"""Training loop for one generation.

Steps (docs/ARCHITECTURE.md, "Training"):

1. Load the newest chunks into the :class:`~chesszero.train.buffer.ReplayBuffer`.
2. ``steps = steps_for_generation(new_samples, batch_size, target_sample_reuse)``.
3. For each step: sample a batch, unpack planes on the GPU, forward under
   ``torch.autocast(dtype=torch.bfloat16)`` (Blackwell supports bf16 natively, so no
   GradScaler is needed), compute :func:`~chesszero.train.loss.chesszero_loss`,
   backward, clip gradients, AdamW step, LR schedule (linear warm-up, then constant;
   manual drops by editing the config and resuming).
4. Log metrics; save the next checkpoint at the end.

Generations: checkpoint ``G`` is trained into checkpoint ``G + 1`` on the window that
ends with self-play generation ``G`` (played by the best net at the time). Training
always continues from the newest checkpoint, gated or not (AlphaGo Zero); gating only
decides which net plays self-play.

A crash mid-training loses that generation's training only: the loop restarts it from
checkpoint ``G`` (minutes at Phase 2 scale; Phase 4 may add mid-generation saves).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from chesszero.config import Config, WindowCfg
from chesszero.data.format import unpack_planes_torch
from chesszero.metrics import MetricLogger, NullLogger
from chesszero.model.base import ChessNet
from chesszero.selfplay.driver import autocast_dtype
from chesszero.train.buffer import ReplayBuffer, list_chunks, steps_for_generation
from chesszero.train.checkpoint import load_checkpoint, save_checkpoint
from chesszero.train.loss import chesszero_loss


@dataclass
class TrainResult:
    checkpoint_dir: Path
    steps: int
    new_samples: int
    window_samples: int
    metrics: dict[str, float] = field(default_factory=dict)  # mean over the generation
    buffer: ReplayBuffer | None = None  # pass back in next generation to skip reloading


def _to_device(batch: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in batch.items()}


def make_optimizer(model: ChessNet, cfg: Config) -> torch.optim.Optimizer:
    """AdamW with weight decay on matrices only. Decaying biases and LayerNorm gains
    just pulls them towards 0 for no regularisation benefit."""
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    if cfg.train.optimizer != "adamw":
        raise ValueError(f"unsupported optimizer {cfg.train.optimizer!r}")
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.train.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.train.lr,
    )


def learning_rate(cfg: Config, step: int) -> float:
    """Linear warm-up over ``warmup_steps`` (counted over the whole run), then constant."""
    return cfg.train.lr * min(1.0, (step + 1) / max(1, cfg.train.warmup_steps))


def train_generation(
    cfg: Config,
    run_dir: Path,
    generation: int,
    buffer: ReplayBuffer | None = None,
    logger: MetricLogger | None = None,
    log_every: int = 50,
) -> TrainResult:
    """Train checkpoint ``generation`` into checkpoint ``generation + 1``.

    Pass the same ``buffer`` every generation to avoid reloading the window from disk;
    a fresh or stale one is rebuilt automatically.
    """
    run_dir = Path(run_dir)
    logger = logger or NullLogger()
    device = torch.device(cfg.run.device)
    amp = autocast_dtype(cfg, device)
    torch.manual_seed(cfg.run.seed * 7919 + generation)

    ckpt = load_checkpoint(run_dir, generation, with_train_state=True, device=device)
    model, meta = ckpt.model, ckpt.meta
    samples_before = int(meta.get("samples_total", 0))
    step = int(meta.get("train_steps_total", 0))

    selfplay_dir = run_dir / "selfplay"
    new_chunks = sorted((selfplay_dir / f"gen_{generation:05d}").glob("chunk_*.npz"))
    if not new_chunks:
        raise FileNotFoundError(f"no self-play chunks for generation {generation}")
    if buffer is None or buffer.total_samples_seen != samples_before:
        rng = np.random.default_rng(cfg.run.seed * 104_729 + generation)
        buffer = ReplayBuffer(cfg.train.window, rng, cfg.train.value_q_mix)
        if generation > 0:
            buffer.fill_newest(list_chunks(selfplay_dir, generation - 1), samples_before)
    new_samples = buffer.add_chunks(new_chunks)

    opt = make_optimizer(model, cfg)
    if ckpt.train_state is not None:
        opt.load_state_dict(ckpt.train_state["optimizer"])

    steps = steps_for_generation(new_samples, cfg.train.batch_size, cfg.train.target_sample_reuse)
    model.train()
    sums: dict[str, float] = {}
    window: dict[str, float] = {}
    for i in range(steps):
        lr = learning_rate(cfg, step)
        for group in opt.param_groups:
            group["lr"] = lr
        batch = _to_device(buffer.sample_batch(cfg.train.batch_size), device)
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            out = model(unpack_planes_torch(batch["pieces"], batch["meta"]))
        loss, metrics = chesszero_loss(
            out, batch, cfg.train.value_loss_weight, cfg.train.moves_left_loss_weight
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        opt.step()
        step += 1

        metrics["grad_norm"] = float(grad_norm)
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + v
            window[k] = window.get(k, 0.0) + v
        if (i + 1) % log_every == 0 or i + 1 == steps:
            n = (i % log_every) + 1
            for k, v in window.items():
                logger.scalar(f"train/{k}", v / n, step)
            logger.scalar("train/lr", lr, step)
            window = {}

    mean = {k: v / steps for k, v in sums.items()}
    train_state = {"optimizer": opt.state_dict(), "step": step}
    new_meta = {
        "parent": generation,
        "games_total": int(meta.get("games_total", 0)) + _count_games(new_chunks),
        "samples_total": buffer.total_samples_seen,
        "train_steps_total": step,
        "train_metrics": mean,
    }
    d = save_checkpoint(run_dir, generation + 1, model, new_meta, train_state)
    return TrainResult(d, steps, new_samples, len(buffer), mean, buffer)


def _count_games(chunk_paths: list[Path]) -> int:
    total = 0
    for p in chunk_paths:
        pgn = p.with_name(p.name.replace("chunk_", "games_").replace(".npz", ".pgn"))
        if pgn.exists():
            total += pgn.read_text(encoding="utf-8").count("[Event ")
    return total


@torch.inference_mode()
def evaluate_on_chunks(
    model: ChessNet,
    chunk_paths: list[Path],
    device: torch.device | str = "cpu",
    batch_size: int = 512,
) -> dict[str, float]:
    """Mean loss metrics of ``model`` over every sample of ``chunk_paths`` (held-out
    data: use self-play chunks no checkpoint under test was trained on)."""
    device = torch.device(device)
    buf = ReplayBuffer(WindowCfg(min_samples=0, max_samples=10**12), np.random.default_rng(0))
    buf.add_chunks(chunk_paths)
    model.eval()
    n = len(buf)
    sums: dict[str, float] = {}
    for start in range(0, n, batch_size):
        idx = np.arange(start, min(n, start + batch_size))
        batch = _to_device(buf.batch_at(idx), device)
        planes = unpack_planes_torch(batch["pieces"], batch["meta"])
        _, metrics = chesszero_loss(model(planes), batch)
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + v * len(idx)
    return {k: v / n for k, v in sums.items()}
