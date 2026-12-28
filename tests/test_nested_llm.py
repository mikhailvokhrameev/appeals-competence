import json

import pytest

from appeals.cli import REPO_ROOT, SYNTHETIC_DATA, main
from appeals.experiments.nested_plan import prepare
from appeals.models.llm.client import FakeLLM


CONFIG = REPO_ROOT / "experiments/configs/nested_v1.yaml"


def test_nested_llm_cli_has_three_rows_and_paired_variants(tmp_path):
    assert main(["nested-llm-smoke", str(CONFIG), "--out", str(tmp_path)]) == 0
    selections = json.loads((tmp_path / "llm/selections.json").read_text())
    outer = json.loads((tmp_path / "llm/outer.json").read_text())
    assert len(outer) == len(selections) == 15
    for selection, result in zip(selections, outer, strict=True):
        assert set(result["procedures"]) == {"llm_zero", "llm_few", "llm_verify"}
        for method, variants in {"llm_zero": 2, "llm_few": 4, "llm_verify": 2}.items():
            chosen = selection["procedures"][method]
            assert len(chosen["trials"]) == variants
            assert len(chosen["paired_fbeta_deltas"]) == (4 if variants == 4 else 1)
            scored = result["procedures"][method]
            assert scored["coverage"] == 1
            assert scored["cost"]["llm_calls"] == 3 * len(result["ids"])


def test_controlled_votes_exclude_external_examples_and_labels(tmp_path, monkeypatch):
    from appeals.experiments.nested_llm import run_llm
    from appeals.models import registry

    plan, dev = prepare(REPO_ROOT, CONFIG, tmp_path, SYNTHETIC_DATA)
    fold = plan["folds"][0]
    plan = {**plan, "folds": [fold]}
    rows = dev.assign(id=dev.id.astype(str)).set_index("id")
    texts = rows.text.to_dict()
    allowed = {
        appeal_id: set(rows.index) - set(fold["test"]) - set(part)
        for part in fold["inner"] for appeal_id in part
    }
    allowed.update({appeal_id: set(rows.index) - set(fold["test"]) for appeal_id in fold["test"]})
    observed = set()
    inner_failure = fold["inner"][0][0]

    class ControlledLLM(FakeLLM):
        def complete(self, messages, **kwargs):
            system, user = (message["content"] for message in messages)
            appeal_id = next(i for i, text in texts.items() if user.startswith(f"Обращение:\n{text}\n\n"))
            if "Примеры с правильными ответами" in system:
                examples = {i for i, text in texts.items() if f"Обращение:\n{text}\nОтвет:" in system}
                assert len(examples) == 4 and examples <= allowed[appeal_id]
                observed.add((appeal_id, tuple(sorted(examples))))
            if system.startswith(("Проверь по исходному", "Независимо проверь")):
                assert user in {
                    f"Обращение:\n{texts[appeal_id]}\n\n{question}"
                    for question in (
                        "Какова метка по результатам проверки полного отсечения? Ответ (да или нет):",
                        "Есть ли основание сохранить обращение по компетенции Банка России? Ответ (да или нет):",
                    )
                }
            # One failed vote for one outer row in every procedure.
            if kwargs["run"] == 1 and (
                appeal_id == fold["test"][0]
                or (appeal_id == inner_failure and system.startswith("Ты помогаешь"))
            ):
                return FakeLLM(fail_every=1).complete(messages, **kwargs)
            positive = int(rows.loc[appeal_id, "label"])
            yes = system.startswith("Независимо проверь") or kwargs["run"] <= positive
            return FakeLLM(script=["да" if yes else "нет"]).complete(messages, **kwargs)

    monkeypatch.setattr(registry, "_llm_client", lambda settings: ControlledLLM())
    before = tmp_path / "before"
    after = tmp_path / "after"
    run_llm(plan, dev, before)
    mask = dev.id.astype(str).isin(fold["test"])
    run_llm(plan, dev.assign(label=dev.label.where(~mask, 1 - dev.label)), after)
    assert any(sum(key == i for key, _ in observed) > 1 for i in allowed)
    outputs = [json.loads((path / "selections.json").read_text())[0]["procedures"] for path in (before, after)]
    for method, chosen in outputs[0].items():
        assert chosen["threshold"] == outputs[1][method]["threshold"] == 2 / 3
        assert chosen["variant"] == outputs[1][method]["variant"]
        for trial in chosen["trials"]:
            failed = method != "llm_verify" and trial["variant"].startswith("original")
            if method == "llm_verify" and trial["variant"] == "revised":
                assert 0 < trial["fbeta"] < 1
            else:
                assert trial["fbeta"] == (None if failed else 1)
            assert trial["n_missing"] == int(failed)
            assert trial["vote_failures"] == ({"no_response": 1} if failed else {})
        assert chosen["variant"] == {"llm_zero": "revised", "llm_few": "revised_random",
                                     "llm_verify": "original"}[method]
    verify = outputs[0]["llm_verify"]
    delta = verify["trials"][1]["fbeta"] - 1
    assert verify["paired_fbeta_deltas"] == [
        {"left": "original", "right": "revised", "factor": "prompt", "right_minus_left": pytest.approx(delta)}
    ]
    few = outputs[0]["llm_few"]["paired_fbeta_deltas"]
    assert {(pair["left"], pair["right"], pair["factor"]) for pair in few} == {
        ("original_random", "original_nearest", "example_selection"),
        ("revised_random", "revised_nearest", "example_selection"),
        ("original_random", "revised_random", "prompt"),
        ("original_nearest", "revised_nearest", "prompt"),
    }
    outer = json.loads((before / "outer.json").read_text())[0]["procedures"]
    for result in outer.values():
        assert result["status"] == "incomplete"
        assert result["scores"][0] is None
        assert result["decisions"][0] is None
        assert result["metrics"] is None
        assert sum(result["vote_failures"].values()) == 1
