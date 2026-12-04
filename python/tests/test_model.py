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


@pytest.mark.phase(2)
def test_tiny_transformer_size() -> None:
    """configs/tiny.yaml should be about 1.1 M parameters (FEASIBILITY.md budget)."""
    cfg = ModelCfg(d_model=128, n_layers=6, n_heads=4, ffn_dim=256, value_hidden=64)
    n = build_model(cfg).num_parameters()
    assert 0.8e6 < n < 1.4e6, n


@pytest.mark.phase(2)
def test_policy_gather_matches_rust_table() -> None:
    """Policy entry i must be the attention logit of policy-table row i (from -> to)."""
    from chesszero import _core

    model = build_model(ModelCfg(d_model=32, n_layers=1, n_heads=2, ffn_dim=64)).eval()
    table = _core.policy_table()
    plain = table[:, 2] < 0
    expected = table[plain, 0] * 64 + table[plain, 1]
    assert (model.policy_gather[torch.from_numpy(plain)].numpy() == expected).all()
    assert len(set(model.policy_gather.tolist())) == POLICY_SIZE


@pytest.mark.phase(2)
def test_transformer_overfits_one_batch() -> None:
    """Gradients reach every head: a small net memorises 64 random targets.

    Not a test of chess, a test of plumbing. If this fails, nothing later can learn.
    """
    torch.manual_seed(0)
    model = build_model(ModelCfg(d_model=64, n_layers=2, n_heads=4, ffn_dim=128))
    planes = (torch.rand(64, NUM_PLANES, 8, 8) < 0.2).float()
    policy_target = torch.randint(0, POLICY_SIZE, (64,))
    wdl_target = torch.randint(0, 3, (64,))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    loss_fn = torch.nn.functional.cross_entropy
    for _ in range(300):
        out = model(planes)
        loss = loss_fn(out.policy, policy_target) + loss_fn(out.wdl, wdl_target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    # Starting loss is ln(1858) + ln(3) ~ 8.6.
    assert loss.item() < 0.1, loss.item()


@pytest.mark.phase(2)
def test_transformer_with_smolgen_and_aux_heads() -> None:
    cfg = ModelCfg(
        d_model=32,
        n_layers=2,
        n_heads=4,
        ffn_dim=64,
        smolgen=True,
        smolgen_compress=8,
        smolgen_hidden=16,
        moves_left_head=True,
        aux_root_wdl_head=True,
        value_hidden=16,
    )
    model = build_model(cfg)
    x = torch.zeros(3, NUM_PLANES, 8, 8)
    model.train()
    out_train = model(x)
    assert out_train.policy.shape == (3, POLICY_SIZE)
    assert out_train.wdl.shape == (3, 3)
    assert out_train.moves_left is not None and out_train.moves_left.shape == (3,)
    assert out_train.aux_root_wdl is not None and out_train.aux_root_wdl.shape == (3, 3)
    # Auxiliary head is skipped in eval mode (zero inference overhead).
    model.eval()
    out_eval = model(x)
    assert out_eval.aux_root_wdl is None
    # Zero-initialized heads produce exact neutral logits at initialization.
    torch.testing.assert_close(out_eval.policy, torch.zeros_like(out_eval.policy))
    torch.testing.assert_close(out_eval.wdl, torch.zeros_like(out_eval.wdl))


@pytest.mark.phase(3)
def test_resnet_shapes_and_neutral_init() -> None:
    cfg = ModelCfg(
        arch="resnet",
        resnet_blocks=2,
        resnet_filters=32,
        resnet_se_channels=8,
        value_hidden=16,
        moves_left_head=True,
        aux_root_wdl_head=True,
    )
    model = build_model(cfg)
    x = torch.zeros(4, NUM_PLANES, 8, 8)
    model.train()
    out = model(x)
    assert out.policy.shape == (4, POLICY_SIZE)
    assert out.wdl.shape == (4, 3)
    assert out.moves_left is not None and out.moves_left.shape == (4,)
    assert out.aux_root_wdl is not None and out.aux_root_wdl.shape == (4, 3)
    model.eval()
    out_eval = model(x)
    assert out_eval.aux_root_wdl is None
    torch.testing.assert_close(out_eval.policy, torch.zeros_like(out_eval.policy))
    torch.testing.assert_close(out_eval.wdl, torch.zeros_like(out_eval.wdl))


@pytest.mark.phase(4)
def test_resnet_shapes() -> None:
    _check_shapes("resnet", resnet_blocks=2, resnet_filters=32)
