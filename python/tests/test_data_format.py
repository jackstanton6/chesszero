from pathlib import Path

import numpy as np
import pytest

from chesszero.data.format import ChunkArrays, read_chunk, unpack_planes, write_chunk


def synthetic_chunk(n: int = 3) -> ChunkArrays:
    """Made-up samples with valid shapes/dtypes (values are not real chess)."""
    rng = np.random.default_rng(0)
    moves_per_sample = [20, 1, 35][:n]
    offsets = np.concatenate([[0], np.cumsum(moves_per_sample)]).astype(np.uint32)
    m = int(offsets[-1])
    return ChunkArrays(
        pieces=rng.integers(0, 2**63, size=(n, 12), dtype=np.uint64),
        meta=np.array([[0b1111, 255, 0, 0]] * n, dtype=np.uint8),
        policy_offsets=offsets,
        policy_index=rng.integers(0, 1858, size=m).astype(np.uint16),
        policy_prob=np.full(m, 1.0 / 20, dtype=np.float16),
        result=np.array([1, 0, -1][:n], dtype=np.int8),
        root_wdl=np.tile(np.array([0.4, 0.4, 0.2], dtype=np.float16), (n, 1)),
        plies_left=np.array([40, 39, 38][:n], dtype=np.uint16),
        game_id=np.zeros(n, dtype=np.uint32),
    )


def test_round_trip(tmp_path: Path) -> None:
    chunk = synthetic_chunk()
    path = tmp_path / "gen_00001" / "chunk_000000.npz"
    write_chunk(path, chunk, generation=1)
    loaded, generation = read_chunk(path)
    assert generation == 1
    assert loaded.num_samples == 3
    np.testing.assert_array_equal(loaded.pieces, chunk.pieces)
    np.testing.assert_array_equal(loaded.policy_index, chunk.policy_index)
    assert not list(path.parent.glob("*.tmp*")), "temp file left behind"


def test_validation_rejects_bad_result() -> None:
    chunk = synthetic_chunk()
    chunk.result = np.array([2, 0, 0], dtype=np.int8)
    with pytest.raises(ValueError, match="result"):
        chunk.validate()


def test_validation_rejects_wrong_dtype() -> None:
    chunk = synthetic_chunk()
    chunk.pieces = chunk.pieces.astype(np.int64)
    with pytest.raises(ValueError, match="pieces"):
        chunk.validate()


@pytest.mark.phase(2)
def test_unpack_planes_shape() -> None:
    chunk = synthetic_chunk()
    planes = unpack_planes(chunk.pieces, chunk.meta)
    assert planes.shape == (3, 22, 8, 8)
    assert planes.dtype == np.float32
    assert np.all(planes[:, 21] == 1.0)  # the all-ones plane


# Positions covering both colours to move, partial castling rights, a legal en-passant
# capture, and a non-zero rule-50 clock.
CONSISTENCY_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b Kq d3 0 3",
    "4k3/8/8/8/8/8/8/4K2R b K - 57 80",
]


@pytest.mark.phase(2)
@pytest.mark.parametrize("fen", CONSISTENCY_FENS)
def test_unpack_planes_matches_rust_write_planes(fen: str) -> None:
    core = pytest.importorskip("chesszero._core")
    pieces, meta = core.encode_fen_compact(fen)
    planes = unpack_planes(pieces[None], meta[None])[0]
    np.testing.assert_array_equal(planes, core.encode_fen(fen))


@pytest.mark.phase(2)
def test_unpack_planes_torch_matches_numpy() -> None:
    torch = pytest.importorskip("torch")
    from chesszero.data.format import unpack_planes_torch

    core = pytest.importorskip("chesszero._core")
    compact = [core.encode_fen_compact(f) for f in CONSISTENCY_FENS]
    pieces = np.stack([p for p, _ in compact])
    meta = np.stack([m for _, m in compact])
    meta[0, 0] |= (1 << 5) | (1 << 6)  # exercise the repetition planes too
    expected = unpack_planes(pieces, meta)
    got = unpack_planes_torch(torch.from_numpy(pieces.view(np.int64)), torch.from_numpy(meta))
    np.testing.assert_array_equal(got.numpy(), expected)
