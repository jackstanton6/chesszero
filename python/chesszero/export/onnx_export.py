"""Export a checkpoint to ONNX for the Rust app (``cz-infer``'s ``OrtBackend``).

Contract with Rust (docs/ARCHITECTURE.md §13.5): one input ``planes`` float32
[batch, 22, 8, 8] with a dynamic batch axis; outputs ``policy`` [batch, 1858], ``wdl``
[batch, 3] (logits) and, if the net has the head, ``moves_left`` [batch]. Outputs stay
float32 even for the fp16 export (the cast happens inside the graph), so Rust reads one
format.

Every export is verified: the same 100 positions (random legal play from the start
position) go through PyTorch and ONNX Runtime, and the largest absolute difference of
any output must stay below ``FP32_TOLERANCE`` (fp32) or ``FP16_TOLERANCE`` (fp16).

``export_generation`` writes the app's model folder, one per generation::

    models/<run>/gen_00042/
        model.onnx       the network
        config.json      copied from the checkpoint (arch, versions)
        meta.json        copied from the checkpoint (games, gating result)
        reference.json   PyTorch outputs for a few FENs; Rust's ORT test compares to it
"""

from __future__ import annotations

import copy
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn

from chesszero import _core
from chesszero.model.base import ChessNet

FP32_TOLERANCE = 1e-3
FP16_TOLERANCE = 0.1
OPSET = 18  # widest execution-provider support (DirectML, CPU); RMSNorm is decomposed

REFERENCE_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    "4k3/1P6/8/8/8/8/8/4K3 w - - 0 1",
]


class _OnnxWrapper(nn.Module):
    """Plain-tuple outputs (ONNX has no dataclasses); optional fp16 compute inside."""

    def __init__(self, net: ChessNet, fp16: bool) -> None:
        super().__init__()
        self.net = net.half() if fp16 else net
        self.fp16 = fp16

    def forward(self, planes: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.net(planes.half() if self.fp16 else planes)
        outs = (out.policy.float(), out.wdl.float())
        if out.moves_left is not None:
            outs = (*outs, out.moves_left.float())
        return outs


def _output_names(net: ChessNet) -> list[str]:
    with torch.no_grad():
        out = net(torch.zeros(1, _core.NUM_PLANES, 8, 8))
    return ["policy", "wdl"] + (["moves_left"] if out.moves_left is not None else [])


def export_onnx(net: ChessNet, out_path: Path, fp16: bool = False) -> None:
    """Write ``net`` (in eval mode, on the CPU) to ``out_path`` as one ONNX file."""
    net = net.eval().cpu()
    names = _output_names(net)
    # The fp16 wrapper converts parameters in place, so it gets a copy.
    wrapper = _OnnxWrapper(copy.deepcopy(net) if fp16 else net, fp16).eval()
    example = torch.zeros(2, _core.NUM_PLANES, 8, 8)
    batch = torch.export.Dim("batch", min=1, max=4096)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (example,),
            str(out_path),
            dynamo=True,
            input_names=["planes"],
            output_names=names,
            dynamic_shapes={"planes": {0: batch}},
            opset_version=OPSET,
            external_data=False,
            verbose=False,  # its progress lines contain emoji a cp1252 console can't print
        )
    _clear_redundant_allowzero(out_path)


def _clear_redundant_allowzero(path: Path) -> int:
    """Set ``allowzero=0`` on Reshape nodes whose target shape is a constant without
    zeros, and return how many changed.

    The exporter emits ``Reshape(allowzero=1)`` for ``view``/``flatten``. ``allowzero``
    only changes what a literal 0 in the shape means ("size 0" instead of "copy this
    dimension"), so without zeros the two are identical. DirectML rejects
    ``allowzero=1`` at run time, so this keeps the GPU path working."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path))
    graph = model.graph
    constants = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    constants[node.output[0]] = numpy_helper.to_array(attr.t)
    changed = 0
    for node in graph.node:
        if node.op_type != "Reshape":
            continue
        shape = constants.get(node.input[1])
        if shape is None or (shape == 0).any():
            continue
        for attr in node.attribute:
            if attr.name == "allowzero" and attr.i == 1:
                attr.i = 0
                changed += 1
    if changed:
        onnx.save(model, str(path))
    return changed


def random_positions(n: int, seed: int = 0, max_plies: int = 80) -> list[str]:
    """``n`` FENs from random legal play (varied material, both sides to move)."""
    rng = random.Random(seed)
    fens: list[str] = []
    while len(fens) < n:
        fen = REFERENCE_FENS[0]
        for _ in range(rng.randrange(max_plies)):
            moves = _core.legal_moves(fen)
            if not moves:
                break
            fen = _core.fen_after(fen, rng.choice(moves))
        fens.append(fen)
    return fens


def _planes(fens: list[str]) -> np.ndarray:
    return np.stack([_core.encode_fen(f) for f in fens]).astype(np.float32)


def _torch_outputs(net: ChessNet, planes: np.ndarray) -> list[np.ndarray]:
    with torch.no_grad():
        out = net.eval().cpu()(torch.from_numpy(planes))
    outs = [out.policy.numpy(), out.wdl.numpy()]
    if out.moves_left is not None:
        outs.append(out.moves_left.numpy())
    return outs


def verify_onnx(net: ChessNet, onnx_path: Path, fp16: bool = False, n: int = 100) -> float:
    """Compare ONNX Runtime (CPU) with PyTorch on ``n`` positions; return the largest
    absolute difference. Raises ``AssertionError`` above the tolerance."""
    import onnxruntime as ort

    planes = _planes(random_positions(n))
    expected = _torch_outputs(net, planes)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = session.run(None, {"planes": planes})
    assert len(got) == len(expected), f"{len(got)} outputs, expected {len(expected)}"
    diff = max(float(np.abs(g - e).max()) for g, e in zip(got, expected, strict=True))
    tol = FP16_TOLERANCE if fp16 else FP32_TOLERANCE
    assert diff < tol, f"ONNX export differs from PyTorch by {diff:.2e} (tolerance {tol})"
    return diff


def reference_outputs(net: ChessNet, top_k: int = 5) -> dict:
    """PyTorch outputs on ``REFERENCE_FENS`` for the Rust ORT test: the WDL logits and
    the ``top_k`` largest policy logits (index, logit) per position."""
    policy, wdl, *_ = _torch_outputs(net, _planes(REFERENCE_FENS))
    positions = []
    for fen, p, w in zip(REFERENCE_FENS, policy, wdl, strict=True):
        top = np.argsort(-p)[:top_k]
        positions.append(
            {
                "fen": fen,
                "wdl_logits": [float(x) for x in w],
                "policy_top": [[int(i), float(p[i])] for i in top],
            }
        )
    return {"tolerance": FP32_TOLERANCE, "positions": positions}


def export_generation(run_dir: Path, generation: int, models_dir: Path, fp16: bool = False) -> Path:
    """Export checkpoint ``generation`` of ``run_dir`` into ``models_dir/gen_XXXXX``
    (verified); return that directory. ``fp16`` adds ``model.fp16.onnx`` next to the
    fp32 model."""
    from chesszero.train.checkpoint import generation_dir, load_checkpoint

    net = load_checkpoint(run_dir, generation).model.eval()
    src = generation_dir(run_dir, generation)
    out = models_dir / src.name
    out.mkdir(parents=True, exist_ok=True)
    # meta.json is written last (as in a checkpoint): without it the folder is incomplete.
    (out / "meta.json").unlink(missing_ok=True)
    tmp = out / "model.onnx.tmp"
    export_onnx(net, tmp)
    verify_onnx(net, tmp)
    tmp.replace(out / "model.onnx")
    if fp16:
        tmp16 = out / "model.fp16.onnx.tmp"
        export_onnx(net, tmp16, fp16=True)
        verify_onnx(net, tmp16, fp16=True)
        tmp16.replace(out / "model.fp16.onnx")
    (out / "reference.json").write_text(json.dumps(reference_outputs(net)), encoding="utf-8")
    shutil.copyfile(src / "config.json", out / "config.json")
    shutil.copyfile(src / "meta.json", out / "meta.json")
    return out
