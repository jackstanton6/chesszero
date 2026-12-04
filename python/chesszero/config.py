"""Typed experiment configuration loaded from YAML.

Every run is described by one YAML file in ``configs/``. Values not given in the file
take the defaults below. Unknown keys are an error, so a typo like ``sims_ful`` fails
loudly instead of being ignored.

Usage::

    cfg = load_config("configs/small.yaml")
    cfg.selfplay.sims_full  # 400
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class RunCfg:
    name: str = "debug"
    out_dir: str = "runs"
    seed: int = 0
    device: str = "cuda"  # "cuda" or "cpu"
    max_generations: int = 1000
    logging: str = "tensorboard"  # see chesszero.metrics


@dataclass
class ModelCfg:
    arch: str = "transformer"  # "transformer" | "resnet"
    # Transformer (Leela "BT"-style: one token per square)
    d_model: int = 256
    n_layers: int = 10
    n_heads: int = 8
    ffn_dim: int = 512
    rel_pos_bias: bool = True  # learned 2D (d_rank, d_file) attention bias
    smolgen: bool = False  # Leela-style dynamic position-dependent attention bias
    smolgen_compress: int = 32
    smolgen_hidden: int = 256  # width of the global board summary
    # Per-head size fed to the shared (gen -> 64x64) projection; None = smolgen_hidden.
    # It sets most of smolgen's parameters: n_layers * hidden * n_heads * gen.
    smolgen_gen_size: int | None = None
    qk_norm: bool = True  # RMSNorm on Q and K per head (prevents attention logit spikes)
    swiglu: bool = True  # SwiGLU FFN instead of GELU FFN
    rms_norm: bool = True  # RMSNorm instead of LayerNorm
    input_mlp: bool = True  # nonlinear piece-square interaction before layer 1
    policy_head_dim: int = 128  # Q/K dim for attention policy head (capped at d_model)
    # ResNet fallback (SE-ResNet with attention policy head)
    resnet_blocks: int = 10
    resnet_filters: int = 128
    resnet_se_channels: int = 32
    # Heads
    value_hidden: int = 128
    moves_left_head: bool = False
    aux_root_wdl_head: bool = False  # training-only auxiliary head predicting root_wdl


@dataclass
class SearchCfg:
    """Mirrors cz_mcts::SearchConfig."""

    cpuct_init: float = 1.25
    cpuct_base: float = 19652.0
    fpu_reduction: float = 0.3
    # Root children only. 0 in self-play: with 0.3, a gen-0 net at 200/40 sims played
    # 26/48 games into threefold repetition; with 0, 14/48 (33 checkmates). See
    # cz_mcts::SearchConfig::root_fpu_reduction for why.
    root_fpu_reduction: float = 0.0
    dynamic_fpu: bool = True  # scale FPU reduction by sqrt(visited policy mass)
    # Matches only: cap on leaves per search per batch when few games remain (virtual
    # loss keeps them apart). Self-play always uses one leaf per game.
    max_leaves_per_tree: int = 8
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    dynamic_dirichlet_alpha: bool = False  # scale alpha as (10.83 / n_legal).clamp(0.15, 1.0)
    forced_playout_k: float = 0.0  # KataGo forced playouts at noisy root (2.0 recommended)
    policy_target_pruning: bool = False  # subtract forced playouts from policy target


@dataclass
class ResignCfg:
    enabled_from_generation: int = 10  # value head is unreliable before this
    threshold: float = -0.9  # resign if root W - L < threshold twice in a row
    disabled_fraction: float = 0.1  # play these games out to measure false positives
    max_false_positive_rate: float = 0.05  # move threshold towards -1 if exceeded
    relax_false_positive_rate: float = 0.01  # gently relax back toward config if below this
    relax_min_checks: int = 100


@dataclass
class SelfPlayCfg:
    """Mirrors cz_selfplay::SelfPlayConfig (plus loop-level settings)."""

    # Games in flight in total, split over the pipelined managers (2): each GPU batch
    # holds concurrent_games / 2 positions. Raise it until the GPU is saturated.
    concurrent_games: int = 2048
    sims_full: int = 400
    sims_fast: int = 80
    p_full: float = 0.25
    temperature: float = 1.0
    temperature_end: float = 1.0  # decays linearly from temperature -> temperature_end
    temperature_plies: int = 30
    temperature_q_cutoff: float = 0.0  # from ply 6: skip moves with Q < Q(most-visited) - cutoff
    random_opening_plies: int = 4
    max_plies: int = 450
    policy_softmax_temp: float = 1.0
    tree_reuse: bool = True  # keep the chosen move's subtree (see cz_selfplay config)
    games_per_generation: int = 5000
    # Optional fast early-generation ramp (for gens < early_generations): smaller
    # generations and search budgets update random weights much faster at start of run.
    early_generations: int = 0
    early_games_per_generation: int = 0
    early_sims_full: int = 0
    early_sims_fast: int = 0
    # torch.compile the bf16 inference copy (needs Triton; falls back to eager with a
    # warning). ~25% faster self-play and matches with the tiny net.
    compile_inference: bool = True
    # Optional dynamic FP8 inference on Blackwell (requires torchao; falls back to bf16).
    fp8_inference: bool = False
    resign: ResignCfg = field(default_factory=ResignCfg)


@dataclass
class WindowCfg:
    """Replay-window size grows with total samples (KataGo-style, see train/buffer.py)."""

    min_samples: int = 100_000
    max_samples: int = 2_000_000
    c: int = 250_000
    alpha: float = 0.75
    beta: float = 0.4


@dataclass
class TrainCfg:
    batch_size: int = 1024
    # Split each batch into this many micro-batches (gradient accumulation): the same update
    # with ~1/k of the activation memory. Bigger nets need it at batch 1024 on 16 GB.
    micro_batches: int = 1
    optimizer: str = "adamw"
    lr: float = 1e-3
    adam_beta2: float = 0.98  # adapts faster to non-stationary RL targets than 0.999
    warmup_steps: int = 500
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_decay: float = 0.0  # >0 keeps an EMA copy of weights for self-play/eval (e.g. 0.995)
    target_sample_reuse: float = 4.0  # avg times each new sample is trained on
    value_loss_weight: float = 1.0
    moves_left_loss_weight: float = 0.1
    aux_root_wdl_weight: float = 0.25  # weight of training-only auxiliary root_wdl head
    value_q_mix: float = 0.0  # 0 = pure game result; 0.25 mixes in root search Q
    value_q_mix_from_generation: int = 0  # apply value_q_mix starting from this generation
    precision: str = "bf16"  # "bf16" | "fp16" | "fp32"
    compile: bool = False  # torch.compile the training model (requires Triton)
    prefetch: bool = True  # background CPU batch prefetch into pinned tensors
    eval_holdout: bool = True  # log pre-train held-out metrics on new chunks before training
    window: WindowCfg = field(default_factory=WindowCfg)


@dataclass
class GatingCfg:
    mode: str = "gate"  # "gate": promote only if score >= threshold; "latest": always promote
    latest_from_generation: int | None = None  # auto-switch to "latest" from this gen onward
    games: int = 400
    threshold: float = 0.55
    sims: int = 400
    regression_floor: float = 0.45  # in "latest" mode, still reject a net scoring below this
    opening_plies: int = 8  # exact random plies before each pair of match games
    root_fpu_reduction: float | None = None  # None -> use search.fpu_reduction in matches
    # Play the match in rounds of this many games and stop early once the 99% confidence
    # interval is clearly above or below the bar (eval.gating.decide_early). 0 = always
    # play all `games` in one go. Must be a multiple of 4.
    round_games: int = 100
    # Adjudicate a match game as lost when the side to move's own search values it below
    # this (W - L) on two consecutive moves. None plays every game to the end.
    resign_threshold: float | None = None
    # Leaves one game may add to each batch in matches (overrides search.max_leaves_per_tree
    # there only). A match's wall time is its longest game's moves one after another, so
    # more leaves per batch shorten it: 8 -> 32 cut 200 games at 200 sims from 244 s to 151 s.
    max_leaves_per_tree: int | None = None


@dataclass
class AnchorCfg:
    """Optional calibration against a reference engine. Measurement only, never training data."""

    enabled: bool = False
    engine_path: str = "stockfish"
    every_n_generations: int = 5  # in `chesszero loop`, after gating; also the final net
    games: int = 200
    # Rounds of this many games, each at the Stockfish level nearest the current estimate.
    round_games: int = 100
    start_elo: int = 1500  # first round's level when no earlier generation was anchored
    our_nodes: int = 800  # the app's default play budget
    their_movetime_ms: int = 100
    engines: int = 0  # parallel single-threaded Stockfish processes; 0 = half the CPU threads
    # Leaves our search adds per GPU call (virtual loss): 800 sims as ~100 calls instead of 800.
    leaves_per_search: int = 8


@dataclass
class LadderCfg:
    every_n_generations: int = 5
    opponents_per_entrant: int = 6
    games_per_pair: int = 100
    sims: int = 200
    anchor: AnchorCfg = field(default_factory=AnchorCfg)


@dataclass
class Config:
    run: RunCfg = field(default_factory=RunCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    search: SearchCfg = field(default_factory=SearchCfg)
    selfplay: SelfPlayCfg = field(default_factory=SelfPlayCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    gating: GatingCfg = field(default_factory=GatingCfg)
    ladder: LadderCfg = field(default_factory=LadderCfg)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _build[T](cls: type[T], data: Any, path: str) -> T:
    """Recursively build dataclass ``cls`` from a dict, rejecting unknown keys."""
    data = data or {}
    if not isinstance(data, dict):
        raise TypeError(f"{path or 'config'}: expected a mapping, got {type(data).__name__}")
    known = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = set(data) - known
    if unknown:
        raise KeyError(f"{path or 'config'}: unknown key(s) {sorted(unknown)}")
    defaults = cls()
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        default = getattr(defaults, name)
        if dataclasses.is_dataclass(default):
            kwargs[name] = _build(type(default), value, f"{path}.{name}".lstrip("."))
        else:
            kwargs[name] = value
    return cls(**kwargs)


def load_config(path: str | Path) -> Config:
    """Load a YAML config file into a :class:`Config`."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return _build(Config, data, "")
