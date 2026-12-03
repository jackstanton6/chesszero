from pathlib import Path

import pytest

from chesszero.cli import main
from chesszero.config import Config, load_config

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_every_config_loads(path: Path) -> None:
    cfg = load_config(path)
    assert isinstance(cfg, Config)
    assert cfg.model.arch in {"transformer", "resnet"}
    assert 0.0 < cfg.selfplay.p_full <= 1.0
    assert cfg.selfplay.sims_fast <= cfg.selfplay.sims_full


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("selfplay:\n  sims_ful: 10\n", encoding="utf-8")
    with pytest.raises(KeyError, match="sims_ful"):
        load_config(bad)


def test_nested_override(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("selfplay:\n  resign:\n    threshold: -0.95\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg.selfplay.resign.threshold == -0.95
    assert cfg.selfplay.sims_full == 400  # default kept


def test_cli_check_config(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check-config", "--config", str(CONFIG_DIR / "debug.yaml")]) == 0
    assert '"sims_full"' in capsys.readouterr().out
