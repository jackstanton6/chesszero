import pytest

torch = pytest.importorskip("torch")

from chesszero.config import ModelCfg  # noqa: E402
from chesszero.constants import NUM_PLANES, POLICY_SIZE  # noqa: E402
from chesszero.model import ChessNet, build_model  # noqa: E402


@pytest.mark.parametrize("arch", ["transformer", "resnet"])
def test_registry_builds_every_arch(arch: str) -> None:
    assert isinstance(build_model(ModelCfg(arch=arch)), ChessNet)


def test_unknown_arch() -> None:
    with pytest.raises(ValueError, match="unknown arch"):
        build_model(ModelCfg(arch="mlp"))


def _check_shapes(arch: str, **kw: int) -> None:
    model = build_model(ModelCfg(arch=arch, **kw)).eval()
    out = model(torch.zeros(5, NUM_PLANES, 8, 8))
    assert out.policy.shape == (5, POLICY_SIZE)
    assert out.wdl.shape == (5, 3)


@pytest.mark.phase(2)
def test_transformer_shapes() -> None:
    _check_shapes("transformer", d_model=64, n_layers=2, n_heads=4, ffn_dim=128)


@pytest.mark.phase(4)
def test_resnet_shapes() -> None:
    _check_shapes("resnet", resnet_blocks=2, resnet_filters=32)
