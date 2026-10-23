import dataclasses

import numpy as np
import pandas as pd
import pytest

from appeals.models import registry
from appeals.models.base import CostLog
from appeals.models.hybrid import Hybrid

EMPTY = pd.DataFrame({"id": [], "banks": [], "category": []})
META3 = pd.DataFrame({"id": ["s1", "s2", "s3"], "banks": [False] * 3, "category": ["синт"] * 3})


class Const:
    """Дешёвый метод с заданными оценками; запоминает, на чём обучался."""

    name = "const"

    def __init__(self, scores):
        self.scores = np.array(scores, dtype=float)
        self.cost = CostLog(seconds=1.0)
        self.fitted = None

    def fit(self, texts, labels, meta):
        self.fitted = list(texts)
        return self

    def predict_proba(self, texts, meta):
        return self.scores[: len(texts)].copy()

    def frozen_state(self):
        return {"kind": "const"}


class Spy:
    """«LLM»: одна оценка на всё; запоминает тексты и id, списывает по вызову на обращение."""

    name = "spy"

    def __init__(self, score):
        self.score = score
        self.seen, self.seen_ids, self.fitted = [], [], None
        self.cost = CostLog()

    def fit(self, texts, labels, meta):
        self.fitted = list(texts)
        return self

    def predict_proba(self, texts, meta):
        self.seen.extend(texts)
        self.seen_ids.extend(meta["id"].tolist())
        self.cost.llm_calls += len(texts)
        return np.full(len(texts), self.score, dtype=float)

    def frozen_state(self):
        return {"prompt_sha": "p", "examples_sha": "e"}


def test_llm_called_only_in_band():
    cheap = Const([0.1, 0.5, 0.9])
    llm = Spy(score=0.42)
    h = Hybrid(cheap, llm, band=(0.3, 0.7)).fit([], np.array([]), EMPTY)
    p = h.predict_proba(["a", "b", "c"], META3)
    assert llm.seen == ["b"] and p.tolist() == [0.1, 0.42, 0.9]
    assert llm.seen_ids == ["s2"]  # строки meta — те же, что и тексты


def test_llm_failure_falls_back_to_cheap():
    cheap = Const([0.1, 0.5, 0.6])
    llm = Spy(score=float("nan"))
    h = Hybrid(cheap, llm, band=(0.3, 0.7)).fit([], np.array([]), EMPTY)
    p = h.predict_proba(["a", "b", "c"], META3)
    assert p.tolist() == [0.1, 0.5, 0.6]
    assert h.stage_counts == {"n": 3, "llm": 2, "llm_fallback": 2}


def test_band_is_strict():
    llm = Spy(score=0.42)
    h = Hybrid(Const([0.3, 0.7, 0.31]), llm, band=(0.3, 0.7)).fit([], np.array([]), EMPTY)
    assert h.predict_proba(["a", "b", "c"], META3).tolist() == [0.3, 0.7, 0.42]
    assert llm.seen == ["c"]


def test_no_llm_call_when_band_empty_of_items():
    llm = Spy(score=0.42)
    h = Hybrid(Const([0.1, 0.9, 0.05]), llm, band=(0.3, 0.7)).fit([], np.array([]), EMPTY)
    h.predict_proba(["a", "b", "c"], META3)
    assert llm.seen == [] and h.stage_counts == {"n": 3, "llm": 0, "llm_fallback": 0}


def test_fit_fits_both_on_same_data():
    cheap, llm = Const([0.5]), Spy(0.4)
    Hybrid(cheap, llm, band=(0.3, 0.7)).fit(["x", "y"], np.array([0, 1]), META3.iloc[:2])
    assert cheap.fitted == ["x", "y"] and llm.fitted == ["x", "y"]


def test_stage_counts_and_cost_accumulate_over_calls():
    cheap, llm = Const([0.1, 0.5, 0.6]), Spy(0.42)
    h = Hybrid(cheap, llm, band=(0.3, 0.7)).fit([], np.array([]), EMPTY)
    h.predict_proba(["a", "b", "c"], META3)
    h.predict_proba(["a", "b", "c"], META3)
    assert h.stage_counts == {"n": 6, "llm": 4, "llm_fallback": 0}
    assert h.cost.llm_calls == 4 and h.cost.seconds == 1.0  # сумма дешёвого и LLM


def test_frozen_state_nests_both_methods():
    h = Hybrid(Const([0.5]), Spy(0.4), band=(0.3, 0.7))
    assert h.frozen_state() == {"band": [0.3, 0.7], "cheap": {"kind": "const"},
                                "llm": {"prompt_sha": "p", "examples_sha": "e"}}


@pytest.mark.parametrize("band", [(0.7, 0.3), (0.5, 0.5), (-0.1, 0.5), (0.5, 1.1), (0.5,)])
def test_bad_band_rejected(band):
    with pytest.raises(ValueError, match="полоса"):
        Hybrid(Const([0.5]), Spy(0.4), band=band)


def test_registry_builds_nested_methods(settings):
    fake = dataclasses.replace(settings, fake_backends=True)
    spec = {"method": "hybrid", "cheap": {"method": "tfidf_lr"}, "llm": {"method": "llm_few", "k_shot": 2},
            "band": [0.3, 0.7]}
    h = registry.build(spec, fake)
    assert isinstance(h, Hybrid) and h.band == (0.3, 0.7)
    assert h.cheap.name == "tfidf_lr" and h.llm.name == "llm_few"


def test_registry_rejects_bands(settings):
    spec = {"method": "hybrid", "cheap": {"method": "all_cb"}, "llm": {"method": "llm_zero"},
            "bands": [[0.3, 0.7]]}
    with pytest.raises(ValueError, match="bands"):
        registry.build(spec, settings)
