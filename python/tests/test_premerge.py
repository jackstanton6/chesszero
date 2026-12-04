"""Regression tests for the pre-merge review fixes (chunk temp files, NaN guards, EMA on
CPU, architecture versioning, train-state pruning, regression rollback, smolgen size)."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chesszero._core")

from chesszero.config import Config, ModelCfg, WindowCfg  # noqa: E402
from chesszero.constants import POLICY_SIZE  # noqa: E402
from chesszero.model import build_model  # noqa: E402
from chesszero.train.checkpoint import load_checkpoint, save_checkpoint, write_state  # noqa: E402

pytestmark = pytest.mark.phase(3)

SMALL = ModelCfg(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, value_hidden=16)


def _chunk():  # noqa: ANN202
    from chesszero import _core
    from chesszero.selfplay.driver import games_to_chunk

    mgr = _core.SelfPlayManager(0, concurrent_games=4, sims_full=8, sims_fast=4, max_plies=30)
    games: list[dict] = []
    while len(games) < 2:
        pieces, _ = mgr.prepare_batch()
        n = len(pieces)
        mgr.apply_batch(np.zeros((n, POLICY_SIZE), np.float32), np.zeros((n, 3), np.float32))
        games.extend(mgr.drain_finished())
    return games_to_chunk(games[:2])


def _cfg(out_dir: Path, **train: float) -> Config:
    cfg = Config()
    cfg.run.name = "t"
    cfg.run.out_dir = str(out_dir)
    cfg.run.device = "cpu"
    cfg.run.logging = "none"
    cfg.model = SMALL
    cfg.selfplay.concurrent_games = 8
    cfg.selfplay.sims_full = 8
    cfg.selfplay.sims_fast = 4
    cfg.selfplay.max_plies = 40
    cfg.selfplay.games_per_generation = 8
    cfg.train.batch_size = 32
    cfg.train.warmup_steps = 5
    cfg.train.window = WindowCfg(min_samples=100, max_samples=5000, c=500)
    for k, v in train.items():
        setattr(cfg.train, k, v)
    cfg.gating.games = 4
    cfg.gating.sims = 8
    return cfg


# ------------------------------------------------------------------- chunk files


def test_chunk_temp_files_are_never_mistaken_for_chunks(tmp_path: Path) -> None:
    from chesszero.data.format import list_generation_chunks, write_chunk
    from chesszero.selfplay.driver import count_written_games
    from chesszero.train.buffer import list_chunks

    gen_dir = tmp_path / "gen_00000"
    write_chunk(gen_dir / "chunk_000000.npz", _chunk(), generation=0)
    (gen_dir / "games_000000.pgn").write_text('[Event "x"]\n[Event "y"]\n', encoding="utf-8")
    assert sorted(p.name for p in gen_dir.iterdir()) == ["chunk_000000.npz", "games_000000.pgn"]
    # Crash leftovers: the new temp name, and the old one that matched chunk_*.npz.
    (gen_dir / "chunk_000001.npz.tmp").write_bytes(b"partial")
    (gen_dir / "chunk_000001.tmp.npz").write_bytes(b"partial")

    assert [p.name for p in list_generation_chunks(gen_dir)] == ["chunk_000000.npz"]
    assert count_written_games(gen_dir) == (2, 1)
    assert [p.name for p in list_chunks(tmp_path, 0)] == ["chunk_000000.npz"]


def test_chunk_validation_rejects_nan() -> None:
    chunk = _chunk()
    chunk.root_wdl = chunk.root_wdl.copy()
    chunk.root_wdl[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        chunk.validate()


# ------------------------------------------------------------------- checkpoints


def test_checkpoint_without_arch_version_is_refused_clearly(tmp_path: Path) -> None:
    d = save_checkpoint(tmp_path, 0, build_model(SMALL), {})
    config = json.loads((d / "config.json").read_text())
    assert config["arch_version"] == 2
    del config["arch_version"]  # what every pre-Phase-4 checkpoint looks like
    (d / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="architecture version 1"):
        load_checkpoint(tmp_path, 0)


def test_pruning_keeps_the_best_generations_train_state(tmp_path: Path) -> None:
    write_state(tmp_path, {"generation": 5, "best_generation": 1, "stage": "train"})
    model = build_model(SMALL)
    for g in range(6):
        save_checkpoint(tmp_path, g, model, {}, {"step": g})
    kept = sorted(p.parent.name for p in tmp_path.glob("checkpoints/gen_*/train_state.pt"))
    assert kept == ["gen_00001", "gen_00003", "gen_00004", "gen_00005"]
    assert load_checkpoint(tmp_path, 1, with_train_state=True).train_state == {"step": 1}


def test_non_finite_weights_are_never_saved() -> None:
    from chesszero.train.trainer import _check_finite

    model = build_model(SMALL)
    _check_finite(model, None, 0)
    with torch.no_grad():
        next(model.parameters()).view(-1)[0] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite"):
        _check_finite(model, None, 0)


def test_cpu_ema_keeps_raw_and_ema_weights_distinct(tmp_path: Path) -> None:
    from chesszero.loop import run_loop

    cfg = _cfg(tmp_path, ema_decay=0.5)
    run_loop(cfg, max_generations=1)
    ckpt = load_checkpoint(tmp_path / "t", 1, with_train_state=True)
    assert ckpt.train_state is not None
    raw, ema = ckpt.train_state["raw_model"], ckpt.train_state["ema_model"]
    differ = [k for k in raw if raw[k].is_floating_point() and not torch.equal(raw[k], ema[k])]
    assert differ, "raw snapshot was overwritten by the EMA weights"
    saved = ckpt.model.state_dict()
    for k in differ:
        torch.testing.assert_close(saved[k], ema[k])


# ------------------------------------------------------------- regression rollback


def test_regression_rolls_training_back_to_the_best_net(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import chesszero.loop as loop
    from chesszero.eval.match import MatchResult
    from chesszero.train.checkpoint import read_meta, read_state

    cfg = _cfg(tmp_path)
    run_dir = tmp_path / "t"
    # Gen 1 loses every game against gen 0: below the 45% floor.
    monkeypatch.setattr(loop, "run_gating", lambda *a, **k: (False, MatchResult(0, 0, 4)))
    state = loop.run_loop(cfg, max_generations=1)
    assert state["best_generation"] == 0 and state["train_from"] == 0

    monkeypatch.setattr(loop, "run_gating", lambda *a, **k: (True, MatchResult(2, 0, 2)))
    state = loop.run_loop(cfg, max_generations=2)
    assert "train_from" not in state and read_state(run_dir) == state
    meta1, meta2 = read_meta(run_dir, 1), read_meta(run_dir, 2)
    assert meta2["parent"] == 0 and meta2["rolled_back_from"] == 1
    # Counters continue from the newest generation, not from the rolled-back-to net.
    assert meta2["train_steps_total"] > meta1["train_steps_total"]
    assert meta2["samples_total"] > meta1["samples_total"]


def test_rejection_above_the_floor_does_not_roll_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import chesszero.loop as loop
    from chesszero.eval.match import MatchResult

    cfg = _cfg(tmp_path)
    monkeypatch.setattr(loop, "run_gating", lambda *a, **k: (False, MatchResult(1, 2, 1)))
    state = loop.run_loop(cfg, max_generations=1)
    assert state["best_generation"] == 0 and "train_from" not in state


# ------------------------------------------------------------------ small things


def test_smolgen_gen_size_shrinks_the_shared_projection(tmp_path: Path) -> None:
    cfg = ModelCfg(
        d_model=32,
        n_layers=2,
        n_heads=2,
        ffn_dim=64,
        value_hidden=16,
        smolgen=True,
        smolgen_compress=8,
        smolgen_hidden=16,
        smolgen_gen_size=4,
    )
    model = build_model(cfg)
    assert model.encoder.smolgen_proj.weight.shape == (64 * 64, 4)
    assert model.encoder.layers[0].self_attn.smolgen.dense2.weight.shape == (2 * 4, 16)
    torch.manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    save_checkpoint(tmp_path, 0, model, {})
    x = torch.rand(2, 22, 8, 8)
    with torch.no_grad():
        torch.testing.assert_close(
            load_checkpoint(tmp_path, 0).model.eval()(x).policy, model.eval()(x).policy
        )


def test_matches_use_selfplay_policy_softmax_temperature() -> None:
    from chesszero.loop import search_settings

    cfg = Config()
    cfg.selfplay.policy_softmax_temp = 1.3
    s = search_settings(cfg, for_match=True)
    assert s["policy_softmax_temp"] == 1.3 and s["dirichlet_epsilon"] == 0.0
    assert "policy_softmax_temp" not in search_settings(cfg)


# ------------------------------------------------------------------- bootstrap


def test_bootstrap_starts_a_bigger_net_from_another_runs_games(tmp_path: Path) -> None:
    import dataclasses

    from chesszero import cli
    from chesszero.bootstrap import bootstrap_run
    from chesszero.loop import run_loop
    from chesszero.train.buffer import list_chunks
    from chesszero.train.checkpoint import load_metas, read_state

    src_cfg = _cfg(tmp_path)
    run_loop(src_cfg, max_generations=2)  # data for generations 0 and 1
    src = tmp_path / "t"

    cfg = _cfg(tmp_path)
    cfg.run.name = "big"
    cfg.model = dataclasses.replace(SMALL, d_model=SMALL.d_model * 2)
    meta = bootstrap_run(cfg, tmp_path / "big", src, steps=3)
    big = tmp_path / "big"
    assert meta["generation"] == 2 and meta["parent"] is None
    assert meta["bootstrap"]["data_generations"] == [0, 1] and meta["train_steps_total"] == 3
    assert meta["games_total"] == load_metas(src)[2]["games_total"]
    assert sorted(load_metas(big)) == [2]  # the placeholder is gone
    assert read_state(big) == {"generation": 2, "best_generation": 2, "stage": "selfplay"}
    assert len(list_chunks(big / "selfplay", 1)) == len(list_chunks(src / "selfplay", 1))

    with pytest.raises(FileExistsError):
        bootstrap_run(cfg, big, src, steps=1)
    state = run_loop(cfg, max_generations=3)  # carries on like any run
    assert state["generation"] == 3 and sorted(load_metas(big)) == [2, 3]
    assert cli.COMMANDS["bootstrap"]


def test_micro_batches_give_the_same_update() -> None:
    import torch

    from chesszero.model import build_model
    from chesszero.train.loss import chesszero_loss_tensors
    from chesszero.train.trainer import _split_batch

    torch.manual_seed(0)
    model = build_model(SMALL)
    n = 8
    policy = torch.rand(n, POLICY_SIZE)
    batch = {
        "planes": torch.randn(n, 22, 8, 8),
        "policy": policy / policy.sum(dim=1, keepdim=True),
        "legal_mask": torch.ones(n, POLICY_SIZE, dtype=torch.bool),
        "wdl": torch.softmax(torch.randn(n, 3), dim=1),
        "root_wdl": torch.softmax(torch.randn(n, 3), dim=1),
        "plies_left": torch.rand(n) * 100,
    }

    def grads(parts: int) -> list[torch.Tensor]:
        model.zero_grad()
        for part in _split_batch(batch, parts):
            loss, _ = chesszero_loss_tensors(model(part["planes"]), part)
            (loss / parts).backward()
        return [p.grad.clone() for p in model.parameters() if p.grad is not None]

    for a, b in zip(grads(1), grads(4), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
    with pytest.raises(ValueError, match="divisible"):
        _split_batch(batch, 3)
