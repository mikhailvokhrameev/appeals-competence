"""Каждый конфиг из experiments/configs проходит этап dev на синтетике с подделками (дымовой прогон)."""
from pathlib import Path

import pytest

from appeals import cli

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "experiments" / "configs").glob("*.yaml"))
# Не конфиги экспериментов (нет блока methods).
NOT_EXPERIMENTS = {"keywords_lexicon.yaml"}


@pytest.fixture(autouse=True)
def _hermetic(tmp_path, monkeypatch):
    """.env разработчика не читается (cwd — пустой каталог); данные Банка недоступны."""
    monkeypatch.delenv("APPEALS_DATA_DIR", raising=False)
    monkeypatch.delenv("APPEALS_CACHE_DIR", raising=False)
    monkeypatch.delenv("APPEALS_FAKE_BACKENDS", raising=False)
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("cfg", [c for c in CONFIGS if c.name not in NOT_EXPERIMENTS], ids=lambda c: c.name)
def test_config_smoke(cfg, tmp_path):
    out = tmp_path / "out"
    rc = cli.main(["run", str(cfg), "--stage", "dev", "--data", "synthetic", "--fake", "--out", str(out)])
    assert rc == 0
    assert list((out / cfg.stem).glob("*/dev/metrics.json"))


def test_exp1_base_is_listed():
    assert "exp1_base.yaml" in {c.name for c in CONFIGS}
