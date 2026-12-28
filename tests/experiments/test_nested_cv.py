from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from appeals.experiments.nested_cv import build_nested_folds, evaluate_nested


def synthetic_dev():
    idx = np.arange(120)
    return pd.DataFrame(dict(id=idx.astype(str), group=idx // 4, label=idx % 2,
                             banks=idx % 4 // 2, text="synthetic", category="test"))


def test_nested_partitions_reproducible_and_grouped(monkeypatch):
    from sklearn.model_selection import StratifiedGroupKFold

    split = StratifiedGroupKFold.split
    def check_strata(self, frame, strata, groups):
        np.testing.assert_array_equal(strata, 2 * frame.label + frame.banks)
        np.testing.assert_array_equal(groups, frame.group)
        return split(self, frame, strata, groups)
    monkeypatch.setattr(StratifiedGroupKFold, "split", check_strata)
    dev = synthetic_dev()
    folds = build_nested_folds(dev, seed=42)
    assert len(folds) == 15
    for a, b in zip(folds, build_nested_folds(dev, seed=42), strict=True):
        np.testing.assert_array_equal(a["val_idx"], b["val_idx"])
        tr, va = dev.iloc[a["train_idx"]], dev.iloc[a["val_idx"]]
        assert set(tr.group).isdisjoint(va.group)
        assert len(va.groupby(["label", "banks"])) == 4
        assert len(a["inner_folds"]) == 5
        for ti, vi in a["inner_folds"]:
            assert set(tr.iloc[ti].group).isdisjoint(tr.iloc[vi].group)
    for repeat in range(3):
        vals = np.concatenate([f["val_idx"] for f in folds if f["repeat"] == repeat])
        np.testing.assert_array_equal(np.sort(vals), np.arange(len(dev)))


def test_invalid_last_inner_fold_prevents_any_fit(monkeypatch, settings):
    from appeals.models import registry
    dev = synthetic_dev()
    folds = build_nested_folds(dev, seed=42)
    folds[-1]["inner_folds"][-1] = ([0], [0])
    monkeypatch.setattr(registry, "build", lambda *args: pytest.fail("premature fit"))
    with pytest.raises(ValueError):
        evaluate_nested(dev, folds=folds, candidates=[{"method": "all_cb"}], settings=settings, beta=.5)


def test_group_routing_components_and_few_shot_examples_stay_inside_outer_train(settings, monkeypatch):
    from appeals.experiments.exp2 import GroupedSelectionProtocol
    from appeals.models.encoder import EncoderLR
    from appeals.models.hybrid import Hybrid
    from appeals.models.llm.prompting import LLMPrompt

    dev = synthetic_dev().iloc[:60].copy()
    dev["text"] = dev.id.map(lambda idx: f"synthetic {idx}")
    folds = build_nested_folds(dev, seed=42)
    allowed = set()
    calls = {cls: 0 for cls in (Hybrid, EncoderLR, LLMPrompt)}
    original_select = GroupedSelectionProtocol.__call__

    def select(self, train, **kwargs):
        number = calls[Hybrid] // 6
        expected = dev.iloc[folds[number]["train_idx"]]
        assert set(train.id) == set(expected.id)
        allowed.clear()
        allowed.update(expected.text)
        return original_select(self, train, **kwargs)

    def spy(cls):
        fit = cls.fit
        def checked(self, texts, labels, meta):
            assert set(texts) <= allowed
            result = fit(self, texts, labels, meta)
            if cls is LLMPrompt:
                assert len(self.examples_texts) == 2
                assert set(self.examples_texts) <= set(texts)
            calls[cls] += 1
            return result
        return checked

    for cls in calls:
        monkeypatch.setattr(cls, "fit", spy(cls))
    monkeypatch.setattr(GroupedSelectionProtocol, "__call__", select)
    # Test routing and few-shot fitting; replace expensive inference with fixed scores.
    for cls in (EncoderLR, LLMPrompt):
        monkeypatch.setattr(cls, "predict_proba", lambda self, texts, meta: np.full(len(texts), .5))
    settings = replace(settings, fake_backends=True)
    spec = {"method": "hybrid", "cheap": {"method": "encoder_lr"},
            "llm": {"method": "llm_few", "k_shot": 2, "scoring_mode": "votes"}}
    rows = evaluate_nested(dev, folds=folds, candidates=[spec], settings=settings, beta=.5)
    assert len(rows) == 15
    assert calls == {Hybrid: 90, EncoderLR: 360, LLMPrompt: 360}


def test_holdout_stage_rejected_before_data_access():
    class HoldoutSentinel:
        attrs = {"stage": "holdout"}
        def __getattr__(self, field):
            pytest.fail(f"read holdout field {field}")
    with pytest.raises(ValueError, match="dev"):
        build_nested_folds(HoldoutSentinel(), seed=42)
    with pytest.raises(ValueError, match="dev"):
        evaluate_nested(HoldoutSentinel(), folds=[], candidates=[{"method": "all_cb"}],
                        settings=None, beta=.5)


def test_baseline_and_cascade_controls_predict_same_outer_positions(settings, monkeypatch):
    from appeals.experiments.exp2 import GroupedSelectionProtocol

    dev = synthetic_dev()
    folds = build_nested_folds(dev, seed=42)
    baseline = {"method": "all_cb"}
    first = {"method": "llm_zero", "scoring_mode": "votes"}
    second = {"method": "llm_verify"}
    cascade = {"method": "cascade", "first_stage_spec": first, "second_stage_spec": second}
    seen = {spec["method"]: [] for spec in (baseline, cascade, first, second)}

    def select(self, train, *, folds):
        class Predictor:
            selected_spec = self.candidates[0]

            def predict(self, val):
                seen[self.selected_spec["method"]].append(tuple(val.index))
                return np.zeros(len(val), dtype=int)

        return Predictor()

    monkeypatch.setattr(GroupedSelectionProtocol, "__call__", select)
    settings = replace(settings, fake_backends=True)
    baseline_rows = evaluate_nested(dev, folds=folds, candidates=[baseline], settings=settings, beta=.5)
    cascade_rows = evaluate_nested(dev, folds=folds, candidates=[cascade], settings=settings, beta=.5)
    expected = [tuple(f["val_idx"]) for f in folds]
    coordinates = [(f["repeat"], f["fold"]) for f in folds]
    for positions in seen.values():
        assert positions == expected
    for rows in (baseline_rows, cascade_rows):
        for _, method_rows in rows.groupby("method"):
            assert list(zip(method_rows.repeat, method_rows.fold)) == coordinates
    assert set(cascade_rows.method) == {"cascade", "cascade_first_stage", "cascade_verify_all"}


def test_nested_rejects_class_in_too_few_groups():
    dev = synthetic_dev()
    dev["label"] = (dev.group < 4).astype(int)
    with pytest.raises(ValueError, match="5 groups per class"):
        build_nested_folds(dev, seed=42)


def test_nested_unequal_groups_cover_380_rows():
    sizes = np.tile([1, 2, 3, 4], 38)
    groups = np.repeat(np.arange(len(sizes)), sizes)
    dev = pd.DataFrame(dict(id=np.arange(380), group=groups,
                            label=groups // 4 % 2, banks=groups // 8 % 2))
    folds = build_nested_folds(dev, seed=20261022, k_values=(4,))
    again = build_nested_folds(dev, seed=20261022, k_values=(4,))
    for repeat in range(3):
        parts = [f for f in folds if f["repeat"] == repeat]
        assert len(parts) == 5
        assert sorted(i for f in parts for i in f["val_idx"]) == list(range(380))
    for fold, other in zip(folds, again, strict=True):
        np.testing.assert_array_equal(fold["val_idx"], other["val_idx"])
        train = fold["train_idx"]
        assert len(fold["inner_folds"]) == 5
        checks = [train[val] for _, val in fold["inner_folds"]]
        assert sorted(np.concatenate(checks)) == sorted(train)
        for part in [fold["val_idx"], *checks]:
            assert set(groups[part]).isdisjoint(groups[np.setdiff1d(dev.index, part)])
            assert set(dev.label.iloc[part]) == {0, 1}
        for (_, val), (_, second) in zip(fold["inner_folds"], other["inner_folds"], strict=True):
            np.testing.assert_array_equal(val, second)


@pytest.mark.parametrize("method", ["llm_few", "hybrid"])
def test_query_few_shot_never_renders_examples_from_validation_groups(settings, monkeypatch, method):
    import re

    from appeals.experiments.execution import active_operation
    from appeals.models.llm.client import FakeLLM

    dev = synthetic_dev().iloc[:40].copy()
    dev["text"] = dev.id.map(lambda idx: f"синтетический текст [{idx}]")
    folds = build_nested_folds(dev, seed=42)
    groups = dict(zip(dev.id, dev.group, strict=True))
    original = FakeLLM.complete
    seen = set()

    def check_examples(self, messages, **kwargs):
        query, = re.findall(r"синтетический текст \[(\d+)\]", messages[1]["content"])
        examples = re.findall(r"синтетический текст \[(\d+)\]", messages[0]["content"])
        assert len(set(examples)) == 4
        key = active_operation()["key"].split("/")
        outer = folds[int(key[2])]
        forbidden = set(dev.iloc[outer["val_idx"]].group) | {groups[query]}
        if key[3].startswith("candidate-"):
            _, inner_val = outer["inner_folds"][int(key[4].removeprefix("fold-"))]
            forbidden.update(dev.iloc[outer["train_idx"]].iloc[inner_val].group)
        assert {groups[item] for item in examples}.isdisjoint(forbidden)
        assert sorted(int(item) % 2 for item in examples) == [0, 0, 1, 1]
        seen.add(query)
        return original(self, messages, **kwargs)

    monkeypatch.setattr(FakeLLM, "complete", check_examples)
    settings = replace(settings, fake_backends=True)
    few = {"method": "llm_few", "k_shot": 4, "scoring_mode": "votes", "seed": 20261023}
    specs = [{**few, "example_selection": strategy} for strategy in ("random", "nearest")]
    if method == "hybrid":
        specs = [{"method": "hybrid", "cheap": {"method": "encoder_lr"}, "llm": spec} for spec in specs]
    rows = evaluate_nested(dev, folds=folds, candidates=specs, settings=settings, beta=.5)
    assert len(rows) == 15
    assert seen == set(dev.id)
