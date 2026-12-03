"""Fast batched inference for self-play, matches and test suites.

Three things make the GPU side fast (measured in Phase 2 on an RTX 5070 Ti with the
``tiny`` net; see docs/FEASIBILITY.md):

1. **A bf16 copy of the weights for inference.** Training keeps fp32 master weights and
   autocast; inference does not need either. Under autocast, LayerNorm runs in fp32 and
   every matmul casts its inputs, and ``nn.TransformerEncoderLayer`` skips its fused
   fast path. A plain bf16 copy is ~2x faster (102k -> 205k positions/s at batch 1024).
2. **Compact inputs.** Rust sends 100 bytes per position (12 bitboards + flags) and the
   planes are expanded on the GPU (``unpack_planes_torch``): 56x less host-to-device
   traffic than float planes, and no plane filling on the CPU.
3. **``torch.compile``** (needs Triton; on Windows the ``triton-windows`` package) fuses
   the LayerNorms with their neighbours: ~25% faster again. Batches are padded to a
   multiple of ``BUCKET`` so only a handful of shapes ever get compiled (each new shape
   costs a few seconds once). Without Triton it falls back to eager mode with a warning.
4. **Asynchronous submit / wait with pinned buffers**, so the caller can keep the CPU busy
   (Rust preparing the next batch) while the GPU works on this one. :func:`pipelined`
   runs several managers round-robin on that basis, which keeps the GPU queue non-empty.

Each ``submit`` uses one of ``slots`` sets of pinned buffers; the arrays a ``Pending``
returns are views into them and stay valid until the next ``submit`` on the same slot.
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

from chesszero.constants import POLICY_SIZE
from chesszero.data.format import unpack_planes_torch
from chesszero.model.base import ChessNet

BUCKET = 256
"""Compiled inference pads batches up to a multiple of this (fewer distinct shapes)."""

PIPELINE_DEPTH = 2
"""Managers in flight at once: while the GPU evaluates one batch, Rust prepares the next."""


def _triton_available() -> bool:
    return importlib.util.find_spec("triton") is not None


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
    ) -> None:
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.dtype = dtype if (self.cuda and dtype is not None) else torch.float32
        self.net = copy.deepcopy(model).to(self.device, self.dtype).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.forward = self.net
        self.bucket = 1
        if compile and self.cuda:
            if _triton_available():
                torch._dynamo.config.cache_size_limit = max(
                    64, torch._dynamo.config.cache_size_limit
                )
                self.forward = torch.compile(self.net, dynamic=False)
                self.bucket = BUCKET
            else:
                warnings.warn(
                    "torch.compile needs Triton (on Windows: `uv pip install "
                    "triton-windows`); running inference in eager mode",
                    stacklevel=2,
                )
        max_batch = -(-max_batch // self.bucket) * self.bucket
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
            out = self.net(unpack_planes_torch(torch.from_numpy(pieces64), torch.from_numpy(meta)))
            return Pending(None, out.policy.float().numpy(), out.wdl.float().numpy())

        buf = self._buffers[slot]
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        # Pad to the bucket size (zeros decode to an empty board: harmless, discarded).
        padded = -(-n // self.bucket) * self.bucket
        # Stage through pinned memory so the copies are truly asynchronous (a copy from
        # pageable memory would wait for the GPU queue to drain, killing the overlap).
        buf["pieces"][:n].numpy()[:] = pieces64
        buf["meta"][:n].numpy()[:] = meta
        buf["pieces"][n:padded] = 0
        buf["meta"][n:padded] = 0
        x_pieces = buf["pieces"][:padded].to(self.device, non_blocking=True)
        x_meta = buf["meta"][:padded].to(self.device, non_blocking=True)
        out = self.forward(unpack_planes_torch(x_pieces, x_meta, self.dtype))
        buf["policy"][:n].copy_(out.policy[:n].float(), non_blocking=True)
        buf["wdl"][:n].copy_(out.wdl[:n].float(), non_blocking=True)
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return Pending(event, buf["policy"][:n].numpy(), buf["wdl"][:n].numpy(), start)

    @torch.no_grad()
    def load_weights(self, model: ChessNet) -> None:
        """Copy ``model``'s weights into this inference copy in place (cast to its dtype).

        Keeps the compiled graph: with ``torch.compile`` the parameters are graph
        inputs, so new values need no recompilation (a new ``InferenceNet`` per
        generation would recompile). The architecture must match.
        """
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
    """Drive ``managers`` round-robin so the GPU always has a batch queued.

    For manager ``j`` in turn: wait for its batch, ``apply_batch`` it, call
    ``after_apply(manager)`` (drain finished games; return False to stop), then prepare
    and submit its next batch. While the CPU does that, the GPU is evaluating the other
    managers' batches. A manager whose ``prepare_batch`` returns no positions is done.

    When ``after_apply`` asks to stop, the batches still in flight are waited for and
    applied before returning, so every manager is left consistent (no leaves pending)
    and can be driven again later: self-play keeps its managers, and their games in
    progress, from one generation to the next.

    ``timings``, if given, accumulates wall seconds per phase: ``wait`` (blocked on the
    GPU), ``apply`` and ``prepare`` (Rust), ``submit`` (staging + kernel launches) and
    ``glue`` (``after_apply``: draining and writing games), plus ``gpu``: GPU time
    measured with CUDA events. ``gpu`` / wall clock is how busy the GPU really was.
    (``wait`` alone understates GPU-boundness: once the GPU queue is full, kernel
    launches inside ``submit`` block too.)
    """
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
