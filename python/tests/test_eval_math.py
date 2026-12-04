import pytest

from chesszero.config import GatingCfg, WindowCfg
from chesszero.eval.elo import elo_diff, score, score_stderr
from chesszero.eval.gating import should_promote
from chesszero.eval.wdl import centipawns_to_q, q_to_centipawns, wdl_to_q
from chesszero.train.buffer import steps_for_generation, window_size

# Same vectors as crates/cz-engine/src/eval.rs; the app and Python must agree.
CP_VECTORS = [(0.0, 0), (0.2, 110), (0.5, 298), (-0.5, -298)]


@pytest.mark.parametrize(("q", "cp"), CP_VECTORS)
def test_q_to_centipawns(q: float, cp: int) -> None:
    assert q_to_centipawns(q) == cp


def test_cp_round_trip_and_clamp() -> None:
    for cp in (-800, -150, 0, 35, 400):
        assert abs(q_to_centipawns(centipawns_to_q(cp)) - cp) <= 1
    assert q_to_centipawns(1.0) == 2000
    assert wdl_to_q(0.5, 0.3, 0.2) == pytest.approx(0.3)


def test_elo_from_score() -> None:
    assert elo_diff(0.5) == pytest.approx(0.0)
    assert elo_diff(0.55) == pytest.approx(34.9, abs=0.1)
    assert elo_diff(0.75) == pytest.approx(190.8, abs=0.1)
    assert score(10, 10, 0) == 0.75
    assert 0 < score_stderr(50, 30, 20) < 0.05


def test_gating_modes() -> None:
    gate = GatingCfg(mode="gate", threshold=0.55)
    assert should_promote(gate, 120, 200, 80)  # 0.55
    assert not should_promote(gate, 110, 200, 90)  # 0.525
    latest = GatingCfg(mode="latest", regression_floor=0.45)
    assert should_promote(latest, 90, 200, 110)  # 0.475: small regression tolerated
    assert not should_promote(latest, 60, 200, 140)  # 0.40


def test_window_grows_and_is_clamped() -> None:
    cfg = WindowCfg()
    assert window_size(0, cfg) == 0
    assert window_size(50_000, cfg) == 50_000  # never more than we have
    sizes = [window_size(n, cfg) for n in (200_000, 1_000_000, 10_000_000, 10**9)]
    assert sizes == sorted(sizes)
    assert sizes[-1] == cfg.max_samples


def test_steps_for_generation() -> None:
    assert steps_for_generation(160_000, 1024, 4.0) == 625


def test_chained_elo_follows_gating_opponents() -> None:
    from chesszero.eval.elo import chained_elo

    metas = {
        0: {},
        1: {"gating": {"opponent": 0, "w": 75, "d": 0, "l": 25, "promoted": True}},
        2: {"gating": {"opponent": 1, "w": 50, "d": 0, "l": 50, "promoted": False}},
        3: {"gating": {"opponent": 1, "w": 75, "d": 0, "l": 25, "promoted": True}},
    }
    r = chained_elo(metas)
    assert r[0] == (0.0, 0.0)
    assert r[1][0] == pytest.approx(190.8, abs=0.1)  # 75% -> +190.8
    assert r[2][0] == pytest.approx(r[1][0])  # 50% vs gen 1 -> same as gen 1
    assert r[3][0] == pytest.approx(2 * 190.8, abs=0.2)  # chained via gen 1
    assert r[3][1] > r[1][1] > 0  # errors grow along the chain


def test_early_stop_never_trusts_a_zero_variance_round() -> None:
    from chesszero.config import GatingCfg
    from chesszero.eval.elo import pentanomial_stderr
    from chesszero.eval.gating import decide_early

    # 50 opening pairs, every one drawn twice: score 50%, estimated variance 0.
    se = pentanomial_stderr((0, 0, 50, 0, 0))
    assert se == 0.0
    assert decide_early(GatingCfg(mode="gate", threshold=0.55), 0, 100, 0, stderr=se) is None


def test_inference_buckets_pad_to_few_shapes() -> None:
    from chesszero.inference import bucket_size

    assert [bucket_size(n) for n in (1, 64, 65, 275, 512, 513, 1024, 1025)] == [
        64,
        64,
        128,
        384,
        512,
        768,
        1024,
        1536,
    ]
