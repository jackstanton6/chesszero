"""Fast batched inference for self-play, matches and test suites.

Four things make the GPU side fast (measured on RTX 5070 Ti; see docs/FEASIBILITY.md):

1. **A bf16 copy of the weights for inference** (plus optional dynamic FP8 via
   ``torchao`` on Blackwell). Training keeps fp32 master weights and autocast; inference
   needs neither.
2. **Compact inputs unpacked inside ``torch.compile``.** Rust sends 100 bytes per position
   (12 bitboards + flags) and :class:`_CompactModel` expands them on the GPU with
   registered constant buffers (zero per-batch H2D index copies), fused directly with the
   network's forward pass.
3. **``torch.compile``** (needs Triton; on Windows ``triton-windows``) fuses unpacking,
   norms, activations and adds. Batches are padded to the next of ``BUCKETS`` so only a
   handful of shapes ever compile.
4. **Asynchronous submit / wait with pinned buffers**, so the caller overlaps Rust MCTS
   work with GPU execution via :func:`pipelined`.
"""

from __future__ import annotations

import copy
import importlib.util
import time
import warnings
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import numpy as np
import torch
from torch import nn

from chesszero.constants import NUM_PLANES, POLICY_SIZE
from chesszero.data.format import _BLACK_TO_MOVE_BIT, _CONTIGUOUS_FLAG_BITS
from chesszero.model.base import ChessNet, NetOutput

BUCKETS = (64, 128, 192, 256, 384, 512, 768, 1024)
"""Compiled inference pads each batch up to the next of these sizes (then multiples of 512),
so only a few shapes are compiled. Self-play batches are exactly 512; gating splits each
batch between two nets (~275 rows each), which a coarser multiple-of-256 rule padded to 512.
"""


def bucket_size(n: int) -> int:
    """The padded batch size for ``n`` rows (see ``BUCKETS``)."""
    for b in BUCKETS:
        if n <= b:
            return b
    return -(-n // 512) * 512


COMPILE_MODE = "max-autotune-no-cudagraphs"
"""``torch.compile`` mode for inference. Autotuning benchmarks several kernels for every
matrix multiply and keeps the fastest. Measured on 400 x 14 (batch 512, 2026-12-05): 15.9k
evals/s vs 13.7k with the default mode (+16%), identical outputs. Costs ~2 min of tuning per
new batch shape (default: ~30 s), cached on disk for later runs. CUDA graphs
(``reduce-overhead``) gave only +2%: the GPU, not Python, is the bottleneck."""

PIPELINE_DEPTH = 2
"""Managers in flight at once: while the GPU evaluates one batch, Rust prepares the next."""


def configure_cuda_backends() -> None:
    """Enable TF32 matmuls and cuDNN autotuning once on CUDA devices."""
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True


def _triton_available() -> bool:
    return importlib.util.find_spec("triton") is not None


class _CompactModel(nn.Module):
    """Fuses bitboard unpacking (registered GPU buffers) with the underlying ChessNet."""

    def __init__(self, net: ChessNet, dtype: torch.dtype) -> None:
        super().__init__()
        self.net = net
        self.dtype = dtype
        self.use_tokens = hasattr(net, "forward_tokens")
        self.register_buffer("shifts", torch.arange(64, dtype=torch.int64), persistent=False)
        self.register_buffer(
            "flag_bits",
            torch.tensor(_CONTIGUOUS_FLAG_BITS, dtype=torch.int64),
            persistent=False,
        )

    def _unpack(self, pieces: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        n = pieces.shape[0]
        piece_planes = ((pieces.unsqueeze(-1) >> self.shifts) & 1).to(self.dtype)
        flags = meta[:, 0].to(torch.int64)
        flag_planes = (
            ((flags[:, None] & self.flag_bits) != 0).to(self.dtype)[:, :, None].expand(n, 6, 64)
        )
        ep = (
            (self.shifts[None, :] == meta[:, 1].to(torch.int64)[:, None])
            .to(self.dtype)
            .unsqueeze(1)
        )
        rule50 = (meta[:, 2].to(self.dtype) * (1.0 / 100.0))[:, None, None].expand(n, 1, 64)
        btm = ((flags & _BLACK_TO_MOVE_BIT) != 0).to(self.dtype)[:, None, None].expand(n, 1, 64)
        ones = torch.ones((n, 1, 64), dtype=self.dtype, device=pieces.device)
        return torch.cat([piece_planes, flag_planes, ep, rule50, btm, ones], dim=1)

    def forward(self, pieces: torch.Tensor, meta: torch.Tensor) -> NetOutput:
        planes = self._unpack(pieces, meta)
        if self.use_tokens:
            return self.net.forward_tokens(planes.transpose(1, 2))  # type: ignore[operator]
        return self.net(planes.view(pieces.shape[0], NUM_PLANES, 8, 8))


def _maybe_quantize_fp8(net: ChessNet) -> bool:
    """Optionally apply dynamic FP8 quantization to Linear layers (Blackwell Tensor Cores)."""
    try:
        from torchao.quantization import (  # type: ignore[import-not-found]
            Float8DynamicActivationFloat8WeightConfig,
            quantize_,
        )
    except ImportError:
        warnings.warn(
            "fp8_inference=True needs `torchao` installed; running inference in bf16",
            stacklevel=3,
        )
        return False
    quantize_(net, Float8DynamicActivationFloat8WeightConfig())
    return True


class Pending:
    """Results of one ``submit``; ``wait()`` blocks until the GPU is done with them."""

    def __init__(
        self,
        event: torch.cuda.Event | None,
        policy: np.ndarray,
        wdl: np.ndarray,
        start: torch.cuda.Event | None = None,
    ):
        self._event = event
        self._policy = policy
        self._wdl = wdl
        self._start = start

    def gpu_seconds(self) -> float:
        """GPU time of this batch (copies + forward), measured with CUDA events. Call
        after ``wait``. 0 on CPU."""
        if self._event is None or self._start is None:
            return 0.0
        return self._start.elapsed_time(self._event) / 1000.0

    def wait(self) -> tuple[np.ndarray, np.ndarray]:
        """``(policy (n, 1858), wdl (n, 3))`` float32 logits."""
        if self._event is not None:
            self._event.synchronize()
        return self._policy, self._wdl


class InferenceNet:
    """An inference-only copy of ``model`` that evaluates compact batches.

    On CUDA the copy is cast to ``dtype`` (bf16 by default); on CPU it stays fp32.
    """

    def __init__(
        self,
        model: ChessNet,
        device: torch.device | str,
        dtype: torch.dtype | None = torch.bfloat16,
        max_batch: int = 4096,
        slots: int = PIPELINE_DEPTH,
        compile: bool = False,
        fp8: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        if self.cuda:
            configure_cuda_backends()
        self.dtype = dtype if (self.cuda and dtype is not None) else torch.float32
        self._fp8_requested = fp8 and self.cuda
        self._fp8_active = False
        self.net = copy.deepcopy(model).to(self.device, self.dtype).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        if self._fp8_requested:
            self._fp8_active = _maybe_quantize_fp8(self.net)
        self._compact = _CompactModel(self.net, self.dtype).to(self.device).eval()
        self.forward: Any = self._compact
        self.padded_size: Any = lambda n: n
        if compile and self.cuda:
            if _triton_available():
                torch._dynamo.config.cache_size_limit = max(
                    64, torch._dynamo.config.cache_size_limit
                )
                import torch._inductor.config as inductor_config

                # Keep the training log readable: no per-kernel autotuning tables.
                inductor_config.autotune_num_choices_displayed = 0
                inductor_config.max_autotune_report_choices_stats = False
                self.forward = torch.compile(self._compact, dynamic=False, mode=COMPILE_MODE)
                self.padded_size = bucket_size
            else:
                warnings.warn(
                    "torch.compile needs Triton (on Windows: `uv pip install "
                    "triton-windows`); running inference in eager mode",
                    stacklevel=2,
                )
        max_batch = self.padded_size(max_batch)
        self.max_batch = max_batch
        self._buffers: list[dict[str, torch.Tensor]] = []
        if self.cuda:
            for _ in range(slots):
                self._buffers.append(
                    {
                        "pieces": torch.empty((max_batch, 12), dtype=torch.int64).pin_memory(),
                        "meta": torch.empty((max_batch, 4), dtype=torch.uint8).pin_memory(),
                        "policy": torch.empty((max_batch, POLICY_SIZE)).pin_memory(),
                        "wdl": torch.empty((max_batch, 3)).pin_memory(),
                    }
                )

    @torch.inference_mode()
    def submit(self, pieces: np.ndarray, meta: np.ndarray, slot: int = 0) -> Pending:
        """Queue one batch (``pieces`` uint64 ``(n, 12)``, ``meta`` uint8 ``(n, 4)``) and
        return at once (CUDA) or after computing it (CPU)."""
        n = len(pieces)
        if n > self.max_batch:
            raise ValueError(f"batch of {n} exceeds max_batch {self.max_batch}")
        pieces64 = pieces.view(np.int64)
        if not self.cuda:
            out = self._compact(torch.from_numpy(pieces64), torch.from_numpy(meta))
            return Pending(None, out.policy.float().numpy(), out.wdl.float().numpy())

        buf = self._buffers[slot]
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        # Pad to the bucket size (zeros decode to an empty board: harmless, discarded).
        padded = self.padded_size(n)
        # Stage through pinned memory so the copies are truly asynchronous.
        buf["pieces"][:n].numpy()[:] = pieces64
        buf["meta"][:n].numpy()[:] = meta
        buf["pieces"][n:padded] = 0
        buf["meta"][n:padded] = 0
        x_pieces = buf["pieces"][:padded].to(self.device, non_blocking=True)
        x_meta = buf["meta"][:padded].to(self.device, non_blocking=True)
        out = self.forward(x_pieces, x_meta)
        buf["policy"][:n].copy_(out.policy[:n].float(), non_blocking=True)
        buf["wdl"][:n].copy_(out.wdl[:n].float(), non_blocking=True)
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return Pending(event, buf["policy"][:n].numpy(), buf["wdl"][:n].numpy(), start)

    @torch.no_grad()
    def load_weights(self, model: ChessNet) -> None:
        """Copy ``model``'s weights into this inference copy in place (cast to its dtype).

        Keeps the compiled graph: with ``torch.compile`` the parameters are graph inputs,
        so new values need no recompilation. If FP8 quantization is active, rebuilds the
        quantized copy from ``model``.
        """
        if self._fp8_active:
            fresh = copy.deepcopy(model).to(self.device, self.dtype).eval()
            for p in fresh.parameters():
                p.requires_grad_(False)
            _maybe_quantize_fp8(fresh)
            self.net = fresh
            self._compact.net = fresh
        else:
            self.net.load_state_dict(model.state_dict())

    def evaluate(self, pieces: np.ndarray, meta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Synchronous convenience: returns copies, safe to keep."""
        policy, wdl = self.submit(pieces, meta, 0).wait()
        return policy.copy(), wdl.copy()


class Manager(Protocol):
    def prepare_batch(self) -> tuple[np.ndarray, np.ndarray]: ...
    def apply_batch(self, policy: np.ndarray, wdl: np.ndarray) -> None: ...


Submit = Callable[[int, Any, np.ndarray, np.ndarray], Any]
"""``submit(slot, manager, pieces, meta) -> object with .wait() -> (policy, wdl)``."""


def pipelined(
    managers: Sequence[Manager],
    submit: Submit,
    after_apply: Callable[[Any], bool],
    timings: dict[str, float] | None = None,
) -> None:
    """Drive ``managers`` round-robin so the GPU always has a batch queued."""
    t = timings if timings is not None else {}
    clock = time.perf_counter
    pending: list[Any] = [None] * len(managers)
    for j, mgr in enumerate(managers):
        pieces, meta = mgr.prepare_batch()
        if len(pieces):
            pending[j] = submit(j, mgr, pieces, meta)
    try:
        while any(p is not None for p in pending):
            for j, mgr in enumerate(managers):
                if pending[j] is None:
                    continue
                t0 = clock()
                policy, wdl = pending[j].wait()
                gpu = getattr(pending[j], "gpu_seconds", None)
                t["gpu"] = t.get("gpu", 0.0) + (gpu() if gpu else 0.0)
                pending[j] = None
                t1 = clock()
                mgr.apply_batch(policy, wdl)
                t2 = clock()
                keep_going = after_apply(mgr)
                t3 = clock()
                if not keep_going:
                    _drain(managers, pending)
                    return
                pieces, meta = mgr.prepare_batch()
                t4 = clock()
                if len(pieces):
                    pending[j] = submit(j, mgr, pieces, meta)
                t5 = clock()
                for key, dt in (
                    ("wait", t1 - t0),
                    ("apply", t2 - t1),
                    ("glue", t3 - t2),
                    ("prepare", t4 - t3),
                    ("submit", t5 - t4),
                ):
                    t[key] = t.get(key, 0.0) + dt
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # outstanding batches must not outlive their buffers


def _drain(managers: Sequence[Manager], pending: list[Any]) -> None:
    """Apply every batch still in flight, so no manager is left with pending leaves."""
    for j, mgr in enumerate(managers):
        if pending[j] is not None:
            policy, wdl = pending[j].wait()
            pending[j] = None
            mgr.apply_batch(policy, wdl)
