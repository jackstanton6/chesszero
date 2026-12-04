"""Training-data chunk format (.npz).

Self-play writes finished games in *chunks*: one compressed ``.npz`` file per batch of
games, under ``runs/<run>/selfplay/gen_<G:05d>/chunk_<K:06d>.npz``. A chunk holds ``N``
samples (positions) and ``M`` policy entries in total (spec: docs/ARCHITECTURE.md,
"Training data format"):

=================  ==========  ===============================================
array              dtype       shape / meaning
=================  ==========  ===============================================
pieces             uint64      (N, 12) bitboards, side-to-move view (planes 0-11)
meta               uint8       (N, 4)  [flags, ep_square (255 = none), rule50, 0]
policy_offsets     uint32      (N+1,)  sample i's entries are [off[i], off[i+1])
policy_index       uint16      (M,)    index into the 1858-move policy
policy_prob        float16     (M,)    search probability (0 allowed = legal, unvisited)
result             int8        (N,)    +1 / 0 / -1 from side-to-move view
root_wdl           float16     (N, 3)  root search W, D, L when the move was chosen
plies_left         uint16      (N,)    plies until the game ended
game_id            uint32      (N,)    game number within this chunk
format_version     uint16      (1,)    DATA_FORMAT_VERSION
generation         uint32      (1,)    generation of the net that played these games
=================  ==========  ===============================================

Typical size: ~250 bytes/sample raw, roughly half that compressed (estimate; measure
in Phase 3).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from chesszero.constants import DATA_FORMAT_VERSION, NUM_PLANES, POLICY_SIZE

_DTYPES = {
    "pieces": np.uint64,
    "meta": np.uint8,
    "policy_offsets": np.uint32,
    "policy_index": np.uint16,
    "policy_prob": np.float16,
    "result": np.int8,
    "root_wdl": np.float16,
    "plies_left": np.uint16,
    "game_id": np.uint32,
}


@dataclass
class ChunkArrays:
    pieces: np.ndarray
    meta: np.ndarray
    policy_offsets: np.ndarray
    policy_index: np.ndarray
    policy_prob: np.ndarray
    result: np.ndarray
    root_wdl: np.ndarray
    plies_left: np.ndarray
    game_id: np.ndarray

    @property
    def num_samples(self) -> int:
        return int(self.pieces.shape[0])

    def validate(self) -> None:
        """Raise ``ValueError`` if shapes, dtypes or values are inconsistent."""
        n = self.num_samples
        for f in fields(self):
            arr = getattr(self, f.name)
            if arr.dtype != _DTYPES[f.name]:
                raise ValueError(f"{f.name}: dtype {arr.dtype}, expected {_DTYPES[f.name]}")
        expected = {
            "pieces": (n, 12),
            "meta": (n, 4),
            "policy_offsets": (n + 1,),
            "result": (n,),
            "root_wdl": (n, 3),
            "plies_left": (n,),
            "game_id": (n,),
        }
        for name, shape in expected.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name}: shape {getattr(self, name).shape}, expected {shape}")
        m = int(self.policy_offsets[-1]) if n else 0
        if self.policy_index.shape != (m,) or self.policy_prob.shape != (m,):
            raise ValueError("policy_index/policy_prob length must equal policy_offsets[-1]")
        if np.any(np.diff(self.policy_offsets.astype(np.int64)) < 1):
            raise ValueError("every sample needs at least one policy entry (a legal move)")
        if m and int(self.policy_index.max()) >= POLICY_SIZE:
            raise ValueError("policy_index out of range")
        if not np.isin(self.result, (-1, 0, 1)).all():
            raise ValueError("result must be -1, 0 or +1")
        # A NaN from a diverged network would otherwise reach training silently and
        # turn the next checkpoint's weights into NaN.
        if not (np.isfinite(self.policy_prob).all() and np.isfinite(self.root_wdl).all()):
            raise ValueError("policy_prob and root_wdl must be finite (NaN/inf found)")


_CHUNK_NAME = re.compile(r"chunk_(\d{6})\.npz")


def chunk_index(path: str | Path) -> int | None:
    """``K`` for a committed chunk file named exactly ``chunk_KKKKKK.npz``, else None
    (temp files and other leftovers are not chunks)."""
    m = _CHUNK_NAME.fullmatch(Path(path).name)
    return int(m.group(1)) if m else None


def list_generation_chunks(gen_dir: str | Path) -> list[Path]:
    """Committed chunks of one generation directory, in chunk order."""
    found = [(chunk_index(p), p) for p in Path(gen_dir).glob("chunk_*.npz")]
    return [p for k, p in sorted((k, p) for k, p in found if k is not None)]


def write_chunk(path: str | Path, chunk: ChunkArrays, generation: int) -> None:
    """Validate and write ``chunk`` atomically (temp file + rename), so a crash or
    Ctrl-C never leaves a half-written chunk that training would later read.

    The temp file is ``chunk_K.npz.tmp``: it must not match ``chunk_*.npz``, or a crash
    mid-write would leave a file that resume and training mistake for a chunk. NumPy
    appends ``.npz`` to file *names*, so it writes through an open file handle."""
    chunk.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    arrays = {f.name: getattr(chunk, f.name) for f in fields(chunk)}
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f,
            **arrays,
            format_version=np.array([DATA_FORMAT_VERSION], dtype=np.uint16),
            generation=np.array([generation], dtype=np.uint32),
        )
    os.replace(tmp, path)


def read_chunk(path: str | Path) -> tuple[ChunkArrays, int]:
    """Read a chunk; returns ``(arrays, generation)``. Rejects other format versions."""
    with np.load(path) as z:
        version = int(z["format_version"][0])
        if version != DATA_FORMAT_VERSION:
            raise ValueError(f"{path}: format version {version}, expected {DATA_FORMAT_VERSION}")
        chunk = ChunkArrays(**{name: z[name] for name in _DTYPES})
        generation = int(z["generation"][0])
    chunk.validate()
    return chunk, generation


def unpack_planes(pieces: np.ndarray, meta: np.ndarray) -> np.ndarray:
    """Expand compact samples into float32 planes of shape (N, 22, 8, 8).

    Must produce exactly what Rust's ``EncodedPosition::write_planes`` produces
    (``tests/test_data_format.py`` checks this against ``_core.encode_fen``).

    Bit ``i`` of a bitboard is square ``i`` (a1 = 0, h8 = 63) and square ``i`` is
    ``planes[c, i // 8, i % 8]``, so the 64 bits in little-endian order reshape
    directly into the 8 x 8 grid. (Phase 3: move to the GPU with torch bit ops if
    profiling says so.)
    """
    n = pieces.shape[0]
    planes = np.zeros((n, NUM_PLANES, 8, 8), dtype=np.float32)
    # (N, 12) uint64 -> (N, 12, 8) little-endian bytes -> (N, 12, 64) bits, LSB first.
    as_bytes = np.ascontiguousarray(pieces, dtype="<u8").view(np.uint8).reshape(n, 12, 8)
    bits = np.unpackbits(as_bytes, axis=2, bitorder="little")
    planes[:, :12] = bits.reshape(n, 12, 8, 8)

    flags = meta[:, 0]
    for plane, bit in _FLAG_PLANES:
        planes[:, plane] = ((flags & bit) != 0)[:, None, None]
    ep = meta[:, 1].astype(np.int64)
    has_ep = ep != NO_EP
    rows = np.nonzero(has_ep)[0]
    planes[rows, 18, ep[has_ep] // 8, ep[has_ep] % 8] = 1.0
    planes[:, 19] = (meta[:, 2].astype(np.float32) / 100.0)[:, None, None]
    planes[:, 21] = 1.0
    return planes


NO_EP = 255
"""``meta[:, 1]`` value for "no en-passant square" (Rust ``encode::NO_EP``)."""

# (plane, flag bit) pairs, mirroring ``encode::flags`` and ``write_planes`` in Rust.
_FLAG_PLANES = [
    (12, 1 << 5),  # REP_1
    (13, 1 << 6),  # REP_2
    (14, 1 << 0),  # US_OO
    (15, 1 << 1),  # US_OOO
    (16, 1 << 2),  # THEM_OO
    (17, 1 << 3),  # THEM_OOO
    (20, 1 << 4),  # BLACK_TO_MOVE
]


# Contiguous flag bits for planes 12..18: REP_1, REP_2, US_OO, US_OOO, THEM_OO, THEM_OOO.
_CONTIGUOUS_FLAG_BITS = [1 << 5, 1 << 6, 1 << 0, 1 << 1, 1 << 2, 1 << 3]
_BLACK_TO_MOVE_BIT = 1 << 4

_UNPACK_CACHE: dict[object, tuple] = {}


def _unpack_constants(device):  # noqa: ANN001, ANN202
    """Per-device cached bit-shift and flag tensors so unpack never does H2D copies."""
    import torch

    cached = _UNPACK_CACHE.get(device)
    if cached is None:
        shifts = torch.arange(64, device=device, dtype=torch.int64)
        flag_bits = torch.tensor(_CONTIGUOUS_FLAG_BITS, device=device, dtype=torch.int64)
        cached = (shifts, flag_bits)
        _UNPACK_CACHE[device] = cached
    return cached


def unpack_planes_torch(pieces, meta, dtype=None):  # noqa: ANN001, ANN201 (torch is optional here)
    """:func:`unpack_planes` on the GPU: ``pieces`` int64 ``(N, 12)`` (the uint64 bitboards
    reinterpreted), ``meta`` uint8 ``(N, 4)``, both torch tensors on any device. Returns
    ``(N, 22, 8, 8)`` in ``dtype`` (default float32) on the same device.

    Uses pure contiguous ``torch.cat`` (zero scatter/``index_put_`` ops and zero per-call
    H2D copies) so ``torch.compile`` fuses unpacking cleanly into a single kernel.
    """
    import torch

    dtype = dtype or torch.float32
    n, device = pieces.shape[0], pieces.device
    shifts, flag_bits = _unpack_constants(device)
    piece_planes = ((pieces.unsqueeze(-1) >> shifts) & 1).to(dtype)  # (N, 12, 64)
    flags = meta[:, 0].to(torch.int64)
    flag_planes = ((flags[:, None] & flag_bits) != 0).to(dtype)[:, :, None].expand(n, 6, 64)
    ep = (shifts[None, :] == meta[:, 1].to(torch.int64)[:, None]).to(dtype).unsqueeze(1)
    rule50 = (meta[:, 2].to(dtype) * (1.0 / 100.0))[:, None, None].expand(n, 1, 64)
    btm = ((flags & _BLACK_TO_MOVE_BIT) != 0).to(dtype)[:, None, None].expand(n, 1, 64)
    ones = torch.ones((n, 1, 64), dtype=dtype, device=device)
    planes = torch.cat([piece_planes, flag_planes, ep, rule50, btm, ones], dim=1)
    return planes.view(n, NUM_PLANES, 8, 8)


def unpack_tokens_torch(pieces, meta, dtype=None):  # noqa: ANN001, ANN201
    """Directly unpack compact positions into ``(N, 64, 22)`` square-token layout."""
    return unpack_planes_torch(pieces, meta, dtype=dtype).flatten(2).transpose(1, 2)
