"""Export a checkpoint to ONNX for the Rust app (``cz-infer``'s ``OrtBackend``).

Contract with Rust: one input ``planes`` float32 [batch, 22, 8, 8] with a dynamic batch
axis; outputs ``policy`` [batch, 1858], ``wdl`` [batch, 3] (logits) and, if present,
``moves_left`` [batch]. Export an fp32 model (CPU) and optionally an fp16 one (GPU).

Verify every export: run the same 100 random positions through PyTorch and ONNX
Runtime and assert the outputs match (max abs diff < 1e-3 for fp32).
"""

from __future__ import annotations

from pathlib import Path


def export_onnx(checkpoint_dir: Path, out_path: Path, fp16: bool = False) -> None:
    """TODO(phase5): ``torch.onnx.export(model, example, out_path, dynamo=True, ...)``."""
    raise NotImplementedError("phase 5: ONNX export")
