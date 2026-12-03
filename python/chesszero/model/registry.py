"""Build a network from config, so training code never names a concrete class."""

from __future__ import annotations

from chesszero.config import ModelCfg
from chesszero.model.base import ChessNet
from chesszero.model.resnet import ChessResNet
from chesszero.model.transformer import ChessTransformer

_ARCHS: dict[str, type[ChessTransformer] | type[ChessResNet]] = {
    "transformer": ChessTransformer,
    "resnet": ChessResNet,
}


def build_model(cfg: ModelCfg) -> ChessNet:
    try:
        cls = _ARCHS[cfg.arch]
    except KeyError:
        raise ValueError(f"unknown arch {cfg.arch!r}; choose from {sorted(_ARCHS)}") from None
    return cls(cfg)
