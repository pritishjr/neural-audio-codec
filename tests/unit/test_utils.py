import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from rvq_codec.utils.config import load_config
from rvq_codec.utils.logging import get_logger
from rvq_codec.utils.seed import seed_everything


@dataclass(frozen=True)
class _NestedCfg:
    strides: tuple[int, ...] = (2, 4, 5, 8)
    channels: int = 32


@dataclass(frozen=True)
class _RootCfg:
    name: str
    model: _NestedCfg
    seed: int = 42


def test_load_config_valid_yaml(tmp_path: Path) -> None:
    cfg_file = tmp_path / "valid.yaml"
    cfg_file.write_text(
        "name: baseline\nmodel:\n  strides: [2, 4]\n  channels: 16\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file, _RootCfg)
    assert cfg == _RootCfg(name="baseline", model=_NestedCfg(strides=(2, 4), channels=16), seed=42)


def test_load_config_rejects_unknown_top_level_key(tmp_path: Path) -> None:
    cfg_file = tmp_path / "unknown.yaml"
    cfg_file.write_text("name: baseline\nmodel: {}\nextra_key: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config key"):
        load_config(cfg_file, _RootCfg)


def test_load_config_rejects_unknown_nested_key(tmp_path: Path) -> None:
    cfg_file = tmp_path / "unknown_nested.yaml"
    cfg_file.write_text("name: baseline\nmodel:\n  bogus: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config key"):
        load_config(cfg_file, _RootCfg)


def test_load_config_rejects_missing_required_and_non_mapping(tmp_path: Path) -> None:
    missing = tmp_path / "missing.yaml"
    missing.write_text("model: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required"):
        load_config(missing, _RootCfg)

    not_a_map = tmp_path / "list.yaml"
    not_a_map.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected top-level YAML mapping"):
        load_config(not_a_map, _RootCfg)


def test_seed_everything_is_deterministic() -> None:
    seed_everything(123)
    r1, n1, t1 = random.random(), float(np.random.rand()), float(torch.rand(1).item())
    seed_everything(123)
    r2, n2, t2 = random.random(), float(np.random.rand()), float(torch.rand(1).item())
    assert (r1, n1, t1) == (r2, n2, t2)


def test_get_logger_is_idempotent() -> None:
    logger = get_logger("rvq_codec.test_idempotent")
    same = get_logger("rvq_codec.test_idempotent")
    assert logger is same
    assert len(logger.handlers) == 1
