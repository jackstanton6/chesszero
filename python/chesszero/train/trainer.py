"""Training loop for one generation.

Upgraded for Phase 4 throughput and final model quality:

- **EMA / SWA weights** (``train.ema_decay > 0``): maintains an exponential moving average
  of weights for self-play, gating, ladder and export (saved in ``model.safetensors``),
  while continuing AdamW gradient updates on the raw weights stored in ``train_state.pt``.
- **Zero per-step CUDA syncs**: accumulates losses/metrics as 0-D GPU tensors and syncs
  ``.item()`` only once every ``log_every`` steps.
- **Async CPU prefetch + pinned H2D transfers** via :class:`BatchPrefetcher`.
- **Fused AdamW** on CUDA with ``betas=(0.9, adam_beta2)`` and positional/bias/norm
  parameters excluded from weight decay.
- **Optional ``torch.compile``** for training (``train.compile: true``) and automatic
  ``GradScaler`` when ``precision: fp16``.
- **Pre-train held-out validation** (``train.eval_holdout: true``): logs policy KL and
  value loss on the newest self-play chunks *before* training on them to catch overfitting
  immediately.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from chesszero.config import Config, WindowCfg
from chesszero.data.format import list_generation_chunks, unpack_planes_torch
from chesszero.inference import _triton_available, configure_cuda_backends
from chesszero.metrics import MetricLogger, NullLogger
from chesszero.model.base import ChessNet
from chesszero.selfplay.driver import autocast_dtype
from chesszero.train.buffer import (
    BatchPrefetcher,
    ReplayBuffer,
    list_chunks,
    steps_for_generation,
)
from chesszero.train.checkpoint import load_checkpoint, read_meta, save_checkpoint
from chesszero.train.loss import chesszero_loss, chesszero_loss_tensors

HOLDOUT_MAX_SAMPLES = 8192
"""Maximum samples from the newest generation evaluated for pre-train held-out metrics."""


@dataclass
class TrainResult:
    checkpoint_dir: Path
    steps: int
    new_samples: int
    window_samples: int
    metrics: dict[str, float] = field(default_factory=dict)  # mean over the generation
    val_metrics: dict[str, float] = field(default_factory=dict)  # pre-train held-out metrics
    buffer: ReplayBuffer | None = None  # pass back in next generation to skip reloading


def _to_device(
    batch: dict[str, np.ndarray] | dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in batch.items():
        t = v if isinstance(v, torch.Tensor) else torch.from_numpy(v)
        out[k] = t.to(device, non_blocking=True)
    return out


def _split_batch(batch: dict[str, torch.Tensor], parts: int) -> list[dict[str, torch.Tensor]]:
    """``batch`` cut into ``parts`` equal micro-batches along dim 0 (every field is per-sample)."""
    if parts <= 1:
        return [batch]
    n = next(iter(batch.values())).shape[0]
    if n % parts:
        raise ValueError(f"batch_size {n} is not divisible by train.micro_batches {parts}")
    size = n // parts
    return [{k: v[i * size : (i + 1) * size] for k, v in batch.items()} for i in range(parts)]


def _no_decay_param(name: str, param: torch.Tensor) -> bool:
    """Exclude 1-D params (biases, norms) and positional embeddings from weight decay."""
    if param.ndim < 2:
        return True
    return name == "pos" or name.endswith(".pos") or name.endswith(".rel_pos_table")


def make_optimizer(
    model: ChessNet, cfg: Config, device: torch.device | None = None
) -> torch.optim.Optimizer:
    """AdamW with weight decay on weight matrices only (fused CUDA kernel when available)."""
    decay = [
        p for n, p in model.named_parameters() if p.requires_grad and not _no_decay_param(n, p)
    ]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and _no_decay_param(n, p)]
    if cfg.train.optimizer != "adamw":
        raise ValueError(f"unsupported optimizer {cfg.train.optimizer!r}")
    use_fused = device is not None and device.type == "cuda"
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.train.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.train.lr,
        betas=(0.9, cfg.train.adam_beta2),
        fused=use_fused,
    )


def learning_rate(cfg: Config, step: int) -> float:
    """Linear warm-up over ``warmup_steps`` (counted over the whole run), then constant."""
    return cfg.train.lr * min(1.0, (step + 1) / max(1, cfg.train.warmup_steps))


@torch.no_grad()
def _init_ema(model: ChessNet) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def _update_ema(ema: dict[str, torch.Tensor], model: ChessNet, decay: float) -> None:
    """Fused multi-tensor EMA update (2 CUDA kernels instead of 2 per parameter)."""
    one_minus = 1.0 - decay
    float_targets: list[torch.Tensor] = []
    float_sources: list[torch.Tensor] = []
    for k, v in model.state_dict().items():
        target = ema[k]
        if target.is_floating_point():
            float_targets.append(target)
            float_sources.append(v.detach())
        else:
            target.copy_(v)
    if float_targets:
        torch._foreach_mul_(float_targets, decay)
        torch._foreach_add_(float_targets, float_sources, alpha=one_minus)


def _cached_train_model(
    cfg: Config,
    loaded_model: ChessNet,
    device: torch.device,
    train_cache: dict[str, object] | None,
) -> tuple[ChessNet, object]:
    """Reuse one model + compiled graph across generations so ``torch.compile`` runs once."""
    if train_cache is None:
        train_fn: object = loaded_model
        if cfg.train.compile and device.type == "cuda":
            if _triton_available():
                train_fn = torch.compile(loaded_model)
            else:
                warnings.warn(
                    "train.compile=True needs Triton; running training in eager mode",
                    stacklevel=3,
                )
        return loaded_model, train_fn

    import dataclasses

    key = (
        repr(dataclasses.asdict(cfg.model)),
        str(device),
        cfg.train.compile,
        cfg.train.precision,
    )
    cached = train_cache.get("train_model")
    if cached is not None and cached[0] == key:  # type: ignore[index]
        model, train_fn = cached[1], cached[2]  # type: ignore[index]
        model.load_state_dict(loaded_model.state_dict())
        return model, train_fn

    train_fn = loaded_model
    if cfg.train.compile and device.type == "cuda":
        if _triton_available():
            train_fn = torch.compile(loaded_model)
        else:
            warnings.warn(
                "train.compile=True needs Triton; running training in eager mode",
                stacklevel=3,
            )
    train_cache["train_model"] = (key, loaded_model, train_fn)
    return loaded_model, train_fn


def train_generation(
    cfg: Config,
    run_dir: Path,
    generation: int,
    buffer: ReplayBuffer | None = None,
    logger: MetricLogger | None = None,
    log_every: int = 50,
    train_cache: dict[str, object] | None = None,
    init_from: int | None = None,
    steps: int | None = None,
) -> TrainResult:
    """Train checkpoint ``generation`` into checkpoint ``generation + 1``.

    Pass the same ``buffer`` and ``train_cache`` every generation to avoid reloading the
    window from disk or recompiling ``torch.compile`` graphs. ``init_from`` (another
    generation, normally the best net) starts from that checkpoint's weights and
    optimiser instead of ``generation``'s; see ``loop.py``, "regression rollback".
    ``steps`` overrides the number of training steps (``chesszero bootstrap`` trains a
    fresh net on a whole window, not just the newest generation's share).

    Raises ``RuntimeError`` (and saves nothing) if training left non-finite weights, so
    a NaN never becomes a checkpoint; the loop stays at the ``train`` stage.
    """
    run_dir = Path(run_dir)
    logger = logger or NullLogger()
    device = torch.device(cfg.run.device)
    if device.type == "cuda":
        configure_cuda_backends()
    amp = autocast_dtype(cfg, device)
    torch.manual_seed(cfg.run.seed * 7919 + generation)

    # Normally checkpoint ``generation`` is trained further. After a regression (the
    # loop sets ``init_from`` to the best net) training restarts from that net's
    # weights and optimiser instead, while counters come from ``generation``.
    source = generation if init_from is None else init_from
    ckpt = load_checkpoint(run_dir, source, with_train_state=True, device=device)
    model, train_fn = _cached_train_model(cfg, ckpt.model, device, train_cache)
    meta = ckpt.meta if source == generation else read_meta(run_dir, generation)
    samples_before = int(meta.get("samples_total", 0))
    step = int(meta.get("train_steps_total", 0))

    selfplay_dir = run_dir / "selfplay"
    new_chunks = list_generation_chunks(selfplay_dir / f"gen_{generation:05d}")
    if not new_chunks:
        raise FileNotFoundError(f"no self-play chunks for generation {generation}")

    # Pre-train held-out validation on the newest chunks *before* training on them.
    # At this point ``model`` holds the checkpoint's inference weights (EMA if enabled).
    val_metrics: dict[str, float] = {}
    if cfg.train.eval_holdout:
        val_metrics = evaluate_on_chunks(
            model,
            new_chunks,
            device,
            batch_size=min(cfg.train.batch_size, 1024),
            max_samples=HOLDOUT_MAX_SAMPLES,
            amp_dtype=amp,
            loss_weights=_loss_weights(cfg),
        )
        for k, v in val_metrics.items():
            logger.scalar(f"val/{k}", v, generation)

    # When EMA is active, model.safetensors holds the EMA weights while train_state.pt
    # holds the raw training weights so gradient updates continue smoothly without drift.
    ema_decay = cfg.train.ema_decay
    ema_state: dict[str, torch.Tensor] | None = None
    if ckpt.train_state is not None and "raw_model" in ckpt.train_state:
        model.load_state_dict({k: v.to(device) for k, v in ckpt.train_state["raw_model"].items()})
    if ema_decay > 0.0:
        if ckpt.train_state is not None and "ema_model" in ckpt.train_state:
            ema_state = {k: v.to(device) for k, v in ckpt.train_state["ema_model"].items()}
        else:
            ema_state = _init_ema(model)

    effective_q_mix = (
        cfg.train.value_q_mix if generation >= cfg.train.value_q_mix_from_generation else 0.0
    )
    if buffer is None or buffer.total_samples_seen != samples_before:
        rng = np.random.default_rng(cfg.run.seed * 104_729 + generation)
        buffer = ReplayBuffer(cfg.train.window, rng, effective_q_mix)
        if generation > 0:
            buffer.fill_newest(list_chunks(selfplay_dir, generation - 1), samples_before)
    else:
        buffer.value_q_mix = effective_q_mix
    new_samples = buffer.add_chunks(new_chunks)

    opt = make_optimizer(model, cfg, device)
    if ckpt.train_state is not None and "optimizer" in ckpt.train_state:
        opt.load_state_dict(ckpt.train_state["optimizer"])
        # Re-apply current config weight_decay in case the user edited the YAML.
        opt.param_groups[0]["weight_decay"] = cfg.train.weight_decay
        for group in opt.param_groups:
            group["betas"] = (0.9, cfg.train.adam_beta2)

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp == torch.float16))

    if steps is None:
        steps = steps_for_generation(
            new_samples, cfg.train.batch_size, cfg.train.target_sample_reuse
        )
    model.train()
    sums: dict[str, float] = {}
    window_t: dict[str, torch.Tensor] = {}
    use_prefetch = cfg.train.prefetch and steps > 1
    pin_mem = device.type == "cuda"

    def run_step(raw_batch: dict[str, np.ndarray] | dict[str, torch.Tensor], i: int) -> None:
        nonlocal step, window_t
        lr = learning_rate(cfg, step)
        for group in opt.param_groups:
            group["lr"] = lr
        batch = _to_device(raw_batch, device)
        opt.zero_grad(set_to_none=True)
        # Gradient accumulation: k micro-batches, each loss weighted 1/k, give exactly the
        # full batch's mean-loss gradient with ~1/k of the activation memory.
        k = max(1, cfg.train.micro_batches)
        metrics_t: dict[str, torch.Tensor] = {}
        for part in _split_batch(batch, k):
            with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                planes = unpack_planes_torch(part["pieces"], part["meta"], dtype=amp)
                out = train_fn(planes)  # type: ignore[operator]
            loss, part_metrics = chesszero_loss_tensors(out, part, **_loss_weights(cfg))
            (scaler.scale(loss / k) if scaler.is_enabled() else loss / k).backward()
            for name, v in part_metrics.items():
                v = v.detach() / k
                metrics_t[name] = v if name not in metrics_t else metrics_t[name] + v
        if scaler.is_enabled():
            scaler.unscale_(opt)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            opt.step()
        step += 1

        if ema_state is not None:
            d = min(ema_decay, (1.0 + step) / (10.0 + step))
            _update_ema(ema_state, model, d)

        metrics_t["grad_norm"] = grad_norm.detach()
        for k, v in metrics_t.items():
            window_t[k] = v if k not in window_t else window_t[k] + v

        if (i + 1) % log_every == 0 or i + 1 == steps:
            n = (i % log_every) + 1
            for k, v_t in window_t.items():
                val = float(v_t.item())
                sums[k] = sums.get(k, 0.0) + val
                logger.scalar(f"train/{k}", val / n, step)
            logger.scalar("train/lr", lr, step)
            window_t = {}

    if use_prefetch:
        with BatchPrefetcher(buffer, cfg.train.batch_size, steps, pin_memory=pin_mem) as pf:
            for i in range(steps):
                run_step(pf.next_batch(), i)
    else:
        for i in range(steps):
            run_step(buffer.sample_batch(cfg.train.batch_size), i)

    mean = {k: v / steps for k, v in sums.items()}
    train_state: dict[str, object] = {"optimizer": opt.state_dict(), "step": step}
    _check_finite(model, ema_state, generation)
    if ema_state is not None:
        # clone(): on CPU, .float().cpu() returns the *same* storage, and loading the EMA
        # weights below would then overwrite the raw snapshot before it is saved.
        raw_cpu = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
        ema_cpu = {k: v.detach().float().cpu().clone() for k, v in ema_state.items()}
        train_state["raw_model"] = raw_cpu
        train_state["ema_model"] = ema_cpu
        model.load_state_dict(ema_state)

    new_meta = {
        "parent": source,
        "games_total": int(meta.get("games_total", 0)) + _count_games(new_chunks),
        "samples_total": buffer.total_samples_seen,
        "train_steps_total": step,
        "train_metrics": mean,
        "val_metrics": val_metrics,
        "train_config": {
            "lr": cfg.train.lr,
            "value_q_mix": effective_q_mix,
            "ema_decay": ema_decay,
            "batch_size": cfg.train.batch_size,
        },
    }
    if source != generation:
        new_meta["rolled_back_from"] = generation
    d = save_checkpoint(run_dir, generation + 1, model, new_meta, train_state)
    return TrainResult(d, steps, new_samples, len(buffer), mean, val_metrics, buffer)


def _loss_weights(cfg: Config) -> dict[str, float]:
    return {
        "value_weight": cfg.train.value_loss_weight,
        "moves_left_weight": cfg.train.moves_left_loss_weight,
        "aux_root_wdl_weight": cfg.train.aux_root_wdl_weight,
    }


@torch.no_grad()
def _check_finite(
    model: ChessNet, ema_state: dict[str, torch.Tensor] | None, generation: int
) -> None:
    """Refuse to save weights containing NaN/inf (one bad step under bf16 can do it)."""
    tensors = list(model.state_dict().values()) + list((ema_state or {}).values())
    bad = [t for t in tensors if t.is_floating_point() and not torch.isfinite(t).all()]
    if bad:
        raise RuntimeError(
            f"training generation {generation} produced non-finite weights; checkpoint "
            f"{generation + 1} was not saved. Lower train.lr or check the data, then resume "
            "(the loop restarts this train stage from the previous checkpoint)."
        )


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
    max_samples: int | None = None,
    amp_dtype: torch.dtype | None = None,
    loss_weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Mean loss metrics of ``model`` over samples of ``chunk_paths`` (held-out data)."""
    device = torch.device(device)
    buf = ReplayBuffer(WindowCfg(min_samples=0, max_samples=10**12), np.random.default_rng(0))
    buf.add_chunks(chunk_paths)
    was_training = model.training
    model.eval()
    n = len(buf)
    if n == 0:
        if was_training:
            model.train()
        return {}
    if max_samples is not None and n > max_samples:
        indices = np.linspace(0, n - 1, max_samples, dtype=np.int64)
    else:
        indices = np.arange(n, dtype=np.int64)
    total_eval = len(indices)
    sums: dict[str, float] = {}
    for start in range(0, total_eval, batch_size):
        idx = indices[start : start + batch_size]
        batch = _to_device(buf.batch_at(idx), device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            planes = unpack_planes_torch(batch["pieces"], batch["meta"], dtype=amp_dtype)
            out = model(planes)
        _, metrics = chesszero_loss(out, batch, **(loss_weights or {}))
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + v * len(idx)
    if was_training:
        model.train()
    return {k: v / total_eval for k, v in sums.items()}
