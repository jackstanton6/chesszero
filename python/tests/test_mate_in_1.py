"""The mate-in-1 suite is valid, and the search finds mates with a know-nothing net."""

from pathlib import Path

import numpy as np
import pytest

core = pytest.importorskip("chesszero._core")

from chesszero.constants import POLICY_SIZE  # noqa: E402

pytestmark = pytest.mark.phase(2)

SUITE = Path(__file__).parents[2] / "scripts" / "data" / "mate_in_1.fen"


def _suite() -> list[tuple[str, set[str]]]:
    rows = []
    for line in SUITE.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            fen, mates = line.split(";")
            rows.append((fen.strip(), set(mates.split())))
    return rows


def test_suite_lists_exactly_the_mating_moves() -> None:
    suite = _suite()
    assert len(suite) == 50
    for fen, mates in suite:
        actual = {
            m
            for m in core.legal_moves(fen)
            if core.game_outcome(core.fen_after(fen, m)) == "checkmate"
        }
        assert actual == mates, fen


def test_position_search_finds_mates_with_a_uniform_net() -> None:
    suite = _suite()[:10]
    ps = core.PositionSearch([f for f, _ in suite], 200, root_fpu_reduction=0.0)
    while len(planes := ps.prepare_batch()):
        n = len(planes)
        ps.apply_batch(np.zeros((n, POLICY_SIZE), np.float32), np.zeros((n, 3), np.float32))
    for (fen, mates), r in zip(suite, ps.results(), strict=True):
        assert r["best_move"] in mates, fen
        assert r["q"] > 0.5, "a found mate dominates the root value"


def test_position_search_rejects_unknown_settings() -> None:
    with pytest.raises(ValueError, match="nope"):
        core.PositionSearch([], 10, nope=1)
