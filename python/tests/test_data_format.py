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
