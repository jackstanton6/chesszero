"""Self-play driver, design A: Rust plays the games, Python runs the network.

The whole hot loop is a ping-pong of whole batches (docs/ARCHITECTURE.md, "Self-play
data flow")::

    mgr = _core.SelfPlayManager(seed, concurrent_games=256, ...)
    while games_written < cfg.selfplay.games_per_generation:
        planes = mgr.prepare_batch()                 # (n, 22, 8, 8) float32, numpy
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(torch.from_numpy(planes).to("cuda", non_blocking=True))
        mgr.apply_batch(out.policy.float().cpu().numpy(), out.wdl.float().cpu().numpy())
        for game in mgr.drain_finished():
            writer.add(game)                         # buffers games; writes .npz chunks

Why this design first: a single copy of the model (no export step per generation),
everything debuggable from Python, and Python overhead is one call per few hundred
positions. Design B (Rust runs ONNX itself) is an optional Phase 3 optimisation behind
the same ``SelfPlayManager`` (see docs/ARCHITECTURE.md, "Design A vs B").

Phase 3 upgrades: two managers alternating so the CPU prepares batch k+1 while the
GPU evaluates batch k; pinned host memory; CUDA graphs / torch.compile with a fixed
batch size (pad the last partial batch).
"""

from __future__ import annotations

from pathlib import Path

from chesszero.config import Config


def run_selfplay_generation(cfg: Config, generation: int, model_path: Path, out_dir: Path) -> None:
    """Play ``cfg.selfplay.games_per_generation`` games with the given network and write
    chunks to ``out_dir/gen_<generation>/``. Resumable: count existing games first.

    TODO(phase2)
    """
    raise NotImplementedError("phase 2: self-play driver")
