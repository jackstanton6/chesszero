"""Export weights as ``model.safetensors`` + ``config.json``.

safetensors is a simple, safe tensor file format: unlike pickle-based ``.pt`` files,
loading it cannot execute code, which is why the Hugging Face Hub prefers it.
``config.json`` holds everything needed to rebuild the architecture: the ModelCfg
fields, ``arch``, ``encoding_version``, ``policy_map_version``, ``num_planes``,
``policy_size``, plus ``generation`` and the ChessZero version.
"""

from __future__ import annotations

from pathlib import Path


def export_safetensors(checkpoint_dir: Path, out_dir: Path) -> None:
    """TODO(phase6): ``safetensors.torch.save_file(model.state_dict(), ...)`` + config.json."""
    raise NotImplementedError("phase 6: safetensors export")
