"""Generate the Hugging Face model card (README.md of the model repo).

Sections (docs/PLAN.md, Phase 6): model description; training method (pure self-play,
no human or engine data); architecture and size; compute used (GPU, hours, games,
generations); Elo ladder chart and anchored estimates with error bars; limitations
(small network, no tablebases, Elo-scale caveats); intended use (study, play, research;
not a cheating aid); licence (MIT); citations of AlphaZero, Leela Chess Zero, KataGo.
"""

from __future__ import annotations

from pathlib import Path


def write_model_card(run_dir: Path, out_path: Path) -> None:
    """TODO(phase6): fill a template from meta.json files and progress.json."""
    raise NotImplementedError("phase 6: model card")
