"""The Rust extension and the Python package must agree on every shared constant."""

import pytest

import chesszero
from chesszero import constants

core = pytest.importorskip(
    "chesszero._core", reason="Rust extension not built: run `uv pip install -e .`"
)


def test_constants_match() -> None:
    assert core.NUM_PLANES == constants.NUM_PLANES == 22
    assert core.POLICY_SIZE == constants.POLICY_SIZE == 1858
    assert core.ENCODING_VERSION == constants.ENCODING_VERSION
    assert core.POLICY_MAP_VERSION == constants.POLICY_MAP_VERSION
    assert core.__version__ == chesszero.__version__


def test_centipawns_match_python() -> None:
    from chesszero.eval.wdl import q_to_centipawns

    for q in (-0.9, -0.3, 0.0, 0.25, 0.8):
        assert core.q_to_centipawns(q) == q_to_centipawns(q)


def test_selfplay_manager_constructs() -> None:
    mgr = core.SelfPlayManager(seed=1, concurrent_games=4)
    assert mgr.num_slots == 4
    assert mgr.drain_finished() == []


@pytest.mark.phase(1)
def test_perft_through_python() -> None:
    assert core.perft("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 3) == 8902


@pytest.mark.phase(1)
def test_legal_moves_in_uci() -> None:
    moves = core.legal_moves("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    assert "e1g1" in moves and "e1c1" in moves
