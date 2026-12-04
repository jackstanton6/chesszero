"""Phase 5: ONNX export for the desktop app (docs/ARCHITECTURE.md §13.5)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from chesszero import _core
from chesszero.config import ModelCfg
from chesszero.model.registry import build_model
from chesszero.train.checkpoint import save_checkpoint

pytestmark = pytest.mark.phase(5)

TINY = {
    "transformer": ModelCfg(
        d_model=32, n_layers=1, n_heads=2, ffn_dim=64, smolgen_hidden=16, smolgen_compress=8
    ),
    "resnet": ModelCfg(arch="resnet", resnet_blocks=1, resnet_filters=16, resnet_se_channels=4),
}


def _run_with_checkpoints(tmp_path: Path, cfg: ModelCfg, generations: int = 1) -> Path:
    run_dir = tmp_path / "run"
    for gen in range(generations):
        save_checkpoint(run_dir, gen, build_model(cfg), {"games_total": 10 * gen})
    return run_dir


@pytest.mark.parametrize("arch", sorted(TINY))
def test_export_matches_pytorch_with_dynamic_batch(tmp_path: Path, arch: str) -> None:
    ort = pytest.importorskip("onnxruntime")
    from chesszero.export.onnx_export import export_generation, random_positions

    run_dir = _run_with_checkpoints(tmp_path, TINY[arch])
    out = export_generation(run_dir, 0, tmp_path / "models", fp16=True)

    assert out.name == "gen_00000"
    for name in ("model.onnx", "model.fp16.onnx", "config.json", "meta.json", "reference.json"):
        assert (out / name).exists(), name
    assert not list(out.glob("*.tmp"))

    session = ort.InferenceSession(str(out / "model.onnx"), providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == ["planes"]
    names = [o.name for o in session.get_outputs()]
    assert names[:2] == ["policy", "wdl"]
    for n in (1, 7):  # the batch axis is dynamic
        planes = np.stack([_core.encode_fen(f) for f in random_positions(n, seed=n)])
        outs = dict(zip(names, session.run(None, {"planes": planes}), strict=True))
        assert outs["policy"].shape == (n, 1858)
        assert outs["wdl"].shape == (n, 3)
        assert outs["policy"].dtype == np.float32


def test_reference_json_lists_top_policy_logits(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    from chesszero.export.onnx_export import REFERENCE_FENS, export_generation

    out = export_generation(_run_with_checkpoints(tmp_path, TINY["transformer"]), 0, tmp_path)
    ref = json.loads((out / "reference.json").read_text(encoding="utf-8"))
    assert [p["fen"] for p in ref["positions"]] == REFERENCE_FENS
    for p in ref["positions"]:
        assert len(p["wdl_logits"]) == 3
        logits = [logit for _, logit in p["policy_top"]]
        assert logits == sorted(logits, reverse=True)


def test_verify_rejects_a_mismatched_model(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    from chesszero.export.onnx_export import export_onnx, verify_onnx

    a, b = build_model(TINY["resnet"]), build_model(TINY["resnet"])
    with torch.no_grad():
        for p in b.parameters():
            p.add_(0.5)
    export_onnx(a, tmp_path / "a.onnx")
    with pytest.raises(AssertionError, match="differs from PyTorch"):
        verify_onnx(b, tmp_path / "a.onnx")


def test_cli_export_all_skips_done_generations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("onnxruntime")
    import dataclasses

    import yaml

    from chesszero import cli

    _run_with_checkpoints(tmp_path / "runs", TINY["transformer"], generations=2)
    (tmp_path / "runs" / "run" / "ladder").mkdir()
    (tmp_path / "runs" / "run" / "ladder" / "progress.json").write_text("{}", encoding="utf-8")
    config = tmp_path / "c.yaml"
    run = {"name": "run", "out_dir": str(tmp_path / "runs")}
    model = dataclasses.asdict(TINY["transformer"])
    config.write_text(yaml.safe_dump({"run": run, "model": model}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert cli.main(["export", "--config", str(config), "--all"]) == 0
    assert capsys.readouterr().out.count("exported generation") == 2
    assert (tmp_path / "models" / "run" / "progress.json").exists()

    assert cli.main(["export", "--config", str(config), "--all"]) == 0
    assert "exported generation" not in capsys.readouterr().out
    assert cli.main(["export", "--config", str(config), "--generation", "7"]) == 2
