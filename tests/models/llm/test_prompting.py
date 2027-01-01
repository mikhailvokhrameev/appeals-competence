import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from appeals.models import registry
from appeals.models.llm import FakeLLM, LLMReply
from appeals.models.llm.prompting import VOTE_TEMPERATURE, LLMPrompt

PROMPT = Path(__file__).resolve().parents[3] / "experiments" / "prompts" / "classify_v1.md"


def test_few_shot_examples_come_from_fit_texts_only(sample_df):
    m = LLMPrompt(FakeLLM(), PROMPT, k_shot=4)
    train = sample_df.iloc[:60]
    m.fit(train.text.tolist(), train.label.to_numpy(), train)
    assert set(m.examples_texts) <= set(train.text)
    assert {lbl for _, lbl in m.examples} == {0, 1}
    assert len(m.examples) == 4


def test_few_shot_odd_k_extra_to_class_1_and_seeded(sample_df):
    train = sample_df.iloc[:60]
    a = LLMPrompt(FakeLLM(), PROMPT, k_shot=3).fit(train.text.tolist(), train.label.to_numpy(), train)
    b = LLMPrompt(FakeLLM(), PROMPT, k_shot=3).fit(train.text.tolist(), train.label.to_numpy(), train)
    assert sorted(lbl for _, lbl in a.examples) == [0, 1, 1]
    assert a.examples == b.examples
    assert a.frozen_state()["examples_sha"] == b.frozen_state()["examples_sha"]


def test_few_shot_does_not_shrink():
    model = LLMPrompt(FakeLLM(), PROMPT, k_shot=8)
    texts = [f"Синтетический пример {i}" for i in range(8)]
    labels = np.array([0] * 4 + [1] * 4)
    with pytest.raises(ValueError, match="k_shot=8"):
        model.fit(texts[:-1], labels[:-1], None)
    assert model.examples == []

    model.fit(texts, labels, None)
    assert sorted(label for _, label in model.examples) == labels.tolist()
    previous = model.examples.copy()
    with pytest.raises(ValueError, match="k_shot=8"):
        model.fit(texts[:-1], labels[:-1], None)
    assert model.examples == previous


def test_examples_go_to_system_message_text_to_user():
    fake = FakeLLM()
    m = LLMPrompt(fake, PROMPT, k_shot=2).fit(["пример ЦБ", "пример не ЦБ"], np.array([1, 0]), None)
    m.predict_proba(["Текст {с фигурными} скобками"], None)
    system, user = fake.seen[0]
    assert system["role"] == "system" and user["role"] == "user"
    assert "пример ЦБ" in system["content"] and "пример не ЦБ" in system["content"]
    assert "{examples}" not in system["content"] and "{text}" not in user["content"]
    assert "Текст {с фигурными} скобками" in user["content"]
    assert "пример" not in user["content"]


def test_zero_shot_has_no_examples():
    fake = FakeLLM()
    LLMPrompt(fake, PROMPT).fit(["a"], np.array([1]), None).predict_proba(["x"], None)
    system = fake.seen[0][0]["content"]
    assert "{examples}" not in system and "\n\n\n" not in system


def test_frozen_probe_status_belongs_to_each_prompt():
    class NoLogprobs(FakeLLM):
        logprobs_probe_status = None

        def supports_logprobs(self):
            self.logprobs_probe_status = 400
            return False

    client = NoLogprobs()
    classifier = LLMPrompt(client, PROMPT, votes_only=True)
    before = classifier.frozen_state()
    verifier = LLMPrompt(client, PROMPT)
    assert verifier.frozen_state()['logprobs_probe_status'] == 400
    assert classifier.frozen_state() == before


def test_parser_version_is_frozen(monkeypatch):
    from appeals.models.llm import client

    first = LLMPrompt(FakeLLM(), PROMPT).frozen_state()
    monkeypatch.setattr(client, 'PARSE_VERSION', client.PARSE_VERSION + 1)
    second = LLMPrompt(FakeLLM(), PROMPT).frozen_state()
    assert second['parse_version'] == first['parse_version'] + 1


def test_max_chars_truncates_text():
    fake = FakeLLM()
    LLMPrompt(fake, PROMPT, max_chars=5).fit([], np.array([]), None).predict_proba(["абвгдежзик"], None)
    assert "абвгд" in fake.seen[0][-1]["content"] and "абвгде" not in fake.seen[0][-1]["content"]


def test_logprob_scoring(sample_df):
    m = LLMPrompt(FakeLLM(not_cb_words={"мусор"}), PROMPT).fit([], np.array([]), sample_df.head(0))
    p = m.predict_proba(["Не вывозят мусор", "Банк списал деньги"], sample_df.head(2))
    assert p[0] < 0.5 < p[1]
    assert m.frozen_state()["scoring"] == "logprobs"


def test_votes_when_no_logprobs():
    fake = FakeLLM(logprobs=False, script=[["да", "нет", "да"], ["нет", "нет", "нет"], ["да", "да", "да"]])
    m = LLMPrompt(fake, PROMPT, n_runs=3).fit([], np.array([]), None)
    p = m.predict_proba(["a", "b", "c"], None)
    assert p.tolist() == pytest.approx([2 / 3, 0.0, 1.0])
    assert m.frozen_state()["scoring"] == "votes"
    assert fake.calls == 9


def test_votes_ignore_unparsed_runs():
    fake = FakeLLM(logprobs=False, script=[["да", "не знаю", "нет"], ["?", "", "абв"]])
    p = LLMPrompt(fake, PROMPT, n_runs=3).fit([], np.array([]), None).predict_proba(["a", "b"], None)
    assert math.isnan(p[0]) and math.isnan(p[1])


def test_votes_without_logprobs_use_default_profile():
    seen = []

    class Spy(FakeLLM):
        def complete(self, messages, *, temperature, run=0, logprobs=True, **kw):
            seen.append((temperature, run, logprobs))
            return super().complete(messages, temperature=temperature, run=run, logprobs=logprobs, **kw)

    m = LLMPrompt(Spy(logprobs=False), PROMPT).fit([], np.array([]), None)
    assert m.predict_proba(["a"], None).tolist() == [1.0]
    assert seen == [(0.7, run, False) for run in range(3)]


def test_vote_runs_use_vote_temperature_and_distinct_runs():
    seen = []

    class Spy(FakeLLM):
        def complete(self, messages, *, temperature, run=0, logprobs=True, **kw):
            seen.append((temperature, run))
            return super().complete(messages, temperature=temperature, run=run, logprobs=logprobs, **kw)

    LLMPrompt(Spy(), PROMPT, scoring_mode="votes").fit([], np.array([]), None).predict_proba(["a"], None)
    assert seen == [(VOTE_TEMPERATURE, run) for run in range(3)]


def test_logprobs_reply_without_p_yes_falls_back_to_answer():
    class NoTop(FakeLLM):
        def complete(self, messages, **kw):
            reply = super().complete(messages, **kw)
            return dataclasses.replace(reply, p_yes=None)

    p = LLMPrompt(NoTop(not_cb_words=["x"]), PROMPT).fit([], np.array([]), None).predict_proba(["x", "y"], None)
    assert all(math.isnan(x) for x in p)


def test_all_runs_failed_gives_nan():
    m = LLMPrompt(FakeLLM(logprobs=False, fail_every=1), PROMPT, n_runs=3).fit([], np.array([]), None)
    p = m.predict_proba(["a"], None)
    assert math.isnan(p[0])
    assert m.cost.failures == 3 and m.cost.llm_calls == 3


def test_failed_logprob_call_gives_nan():
    m = LLMPrompt(FakeLLM(fail_every=2), PROMPT).fit([], np.array([]), None)
    p = m.predict_proba(["a", "b"], None)
    assert p[0] == pytest.approx(0.9) and math.isnan(p[1])
    assert m.cost.failures == 1


def test_cost_charged_for_every_reply_including_cache_hits():
    class Cached(FakeLLM):
        def complete(self, messages, **kw):
            reply = super().complete(messages, **kw)
            return LLMReply(reply.text, reply.p_yes, 10, 2, failed=False, cached=True, seconds=1.5)

    m = LLMPrompt(Cached(), PROMPT).fit([], np.array([]), None)
    m.predict_proba(["a", "b"], None)
    assert (m.cost.llm_calls, m.cost.tokens_in, m.cost.tokens_out) == (2, 20, 4)
    assert m.cost.seconds == 0
    assert m.cost.historical_seconds == pytest.approx(3.0)
    assert m.cost.cache_hits == 2


def test_n_runs_capped():
    with pytest.raises(ValueError):
        LLMPrompt(FakeLLM(), PROMPT, n_runs=4)


@pytest.mark.parametrize("kw", [{"n_runs": 0}, {"k_shot": -1}, {"n_runs": 3, "temperature": 0}])
def test_bad_params_rejected(kw):
    with pytest.raises(ValueError):
        LLMPrompt(FakeLLM(), PROMPT, **kw)


def test_frozen_state_keys_and_prompt_sha(tmp_path):
    import hashlib

    m = LLMPrompt(FakeLLM(), PROMPT, k_shot=2).fit(["a", "b"], np.array([1, 0]), None)
    state = m.frozen_state()
    assert set(state) == {"prompt_sha", "k_shot", "examples_sha", "n_runs", "scoring", "max_tokens",
                          "render_version", "parse_version", "logprobs_probe_status"}
    assert state["prompt_sha"] == hashlib.sha256(PROMPT.read_bytes()).hexdigest()
    assert state["k_shot"] == 2 and state["n_runs"] == 3
    assert len(state["examples_sha"]) == 64  # во frozen — только хэш примеров, не тексты
    assert LLMPrompt(FakeLLM(), PROMPT).frozen_state()["examples_sha"] is None
    other = tmp_path / "p.md"
    other.write_bytes(PROMPT.read_bytes() + b"\n")
    assert LLMPrompt(FakeLLM(), other).frozen_state()["prompt_sha"] != state["prompt_sha"]


def test_prompt_without_user_marker_rejected(tmp_path):
    bad = tmp_path / "p.md"
    bad.write_text("Только system {text}", encoding="utf-8")
    with pytest.raises(ValueError, match="user"):
        LLMPrompt(FakeLLM(), bad)


def test_prompt_states_label_rule():
    t = PROMPT.read_text(encoding="utf-8")
    assert "другим органом" in t and "442" in t
    system, user = t.split("<!-- user -->")
    assert "{examples}" in system and "{text}" in user
    assert "сомнева" not in t and "пенси" not in t  # только правило §3, без тем и смещения решения


def test_registry_llm_zero_and_few_with_fake_backend(settings):
    fake = dataclasses.replace(settings, fake_backends=True)
    zero = registry.build({"method": "llm_zero"}, fake)
    few = registry.build({"method": "llm_few", "k_shot": 2}, fake)
    assert isinstance(zero.client, FakeLLM) and zero.k_shot == 0
    assert few.k_shot == 2 and few.prompt_path == PROMPT
    assert zero.name == "llm_zero" and few.name == "llm_few"


@pytest.mark.parametrize("spec", [{"method": "llm_zero", "k_shot": 2}, {"method": "llm_few"},
                                  {"method": "llm_few", "k_shot": 0}])
def test_registry_rejects_wrong_k_shot(settings, spec):
    fake = dataclasses.replace(settings, fake_backends=True)
    with pytest.raises(ValueError, match="k_shot"):
        registry.build(spec, fake)


def test_registry_prompt_path_from_repo_root(settings):
    fake = dataclasses.replace(settings, fake_backends=True)
    m = registry.build({"method": "llm_zero", "prompt": "experiments/prompts/classify_v1.md"}, fake)
    assert m.prompt_path == PROMPT


def test_votes_only_skips_logprobs_probe():
    class NoProbe(FakeLLM):
        def supports_logprobs(self):
            raise AssertionError("проба не нужна")

    fake = NoProbe(script=[["нет"] * 3])
    m = LLMPrompt(fake, PROMPT, votes_only=True).fit([], np.array([]), None)
    assert m.predict_proba(["a"], None).tolist() == [0.0]
    assert m.frozen_state()["scoring"] == "votes"


class MaxTokensSpy(FakeLLM):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.max_tokens = []

    def complete(self, messages, **kw):
        self.max_tokens.append(kw.get("max_tokens"))
        return super().complete(messages, **kw)


def test_max_tokens_sent_and_frozen():
    spy = MaxTokensSpy()
    m = LLMPrompt(spy, PROMPT, max_tokens=4).fit([], np.array([]), None)
    m.predict_proba(["a"], None)
    assert spy.max_tokens == [4] and m.frozen_state()["max_tokens"] == 4
    votes = MaxTokensSpy(logprobs=False)
    LLMPrompt(votes, PROMPT, n_runs=3).fit([], np.array([]), None).predict_proba(["a"], None)
    assert votes.max_tokens == [64, 64, 64]


def test_render_version_frozen():
    from appeals.models.llm.prompting import RENDER_VERSION

    assert LLMPrompt(FakeLLM(), PROMPT).frozen_state()["render_version"] == RENDER_VERSION


def test_stage_counts_logprob_missing():
    class NoTop(FakeLLM):
        def complete(self, messages, **kw):
            reply = super().complete(messages, **kw)
            return dataclasses.replace(reply, p_yes=None) if "x" in messages[-1]["content"] else reply

    m = LLMPrompt(NoTop(), PROMPT).fit([], np.array([]), None)
    m.predict_proba(["x", "y", "x"], None)
    assert m.stage_counts == {"n": 3, "logprob_missing": 2}
    votes = LLMPrompt(FakeLLM(logprobs=False), PROMPT).fit([], np.array([]), None)
    votes.predict_proba(["x"], None)
    assert votes.stage_counts == {"n": 1, "logprob_missing": 0}


def test_blank_lines_inside_examples_kept():
    fake = FakeLLM()
    example = "абзац один\n\n\n\nабзац два"
    m = LLMPrompt(fake, PROMPT, k_shot=1).fit([example], np.array([1]), None)
    m.predict_proba(["x"], None)
    assert example in fake.seen[0][0]["content"]


def test_registry_passes_max_tokens(settings):
    fake = dataclasses.replace(settings, fake_backends=True)
    assert registry.build({"method": "llm_zero", "max_tokens": 8}, fake).frozen_state()["max_tokens"] == 8


def test_votes_only_does_not_replace_explicit_real_mode():
    with pytest.raises(ValueError, match="scoring_mode"):
        LLMPrompt(object(), PROMPT, votes_only=True)


def test_votes_only_conflicting_mode_rejected():
    with pytest.raises(ValueError, match="votes_only"):
        LLMPrompt(FakeLLM(), PROMPT, votes_only=True, scoring_mode="label_logprobs")


@pytest.mark.parametrize("role", ["classify", "verify"])
@pytest.mark.parametrize(("context", "outside", "inside"), [
    ("Банк прислал рекламу кредита. ", "Проверьте только законность рекламы.",
     "Проверьте законность рекламы и соблюдение требований к расчёту полной стоимости кредита."),
    ("Банк передал партнёру мои данные. ", "Проверьте только согласие на обработку персональных данных.",
     "Проверьте соблюдение банковской тайны при передаче данных."),
    ("Банк списал комиссию. ", "Взыщите с банка убытки по договору.",
     "Проверьте соблюдение обязательных требований к раскрытию комиссии."),
])
def test_v2_request_and_label_direction(role, context, outside, inside):
    fake = FakeLLM(script=["нет"] * 3 + ["да"] * 3)
    model = LLMPrompt(fake, PROMPT.with_name(f"{role}_v2.md"), scoring_mode="votes")
    texts = [context + outside, context + inside]
    assert model.predict_proba(texts, None).tolist() == [0, 1]
    for messages, appeal in zip(fake.seen, [text for text in texts for _ in range(3)], strict=True):
        system, user = messages
        assert system["role"] == "system" and user["role"] == "user"
        assert user["content"].count(appeal) == 1
        assert context not in system["content"]
        assert "{examples}" not in system["content"]
        assert "«нет»" in system["content"] and "«да»" in system["content"]


def test_v1_prompts_preserved():
    hashes = {
        "classify": "e1c4461cc4389f15cf1ab343bbd479fa0cdc0f40627bb29453a2414e7de8dca8",
        "verify": "a7631a70ff7bb836a2d7947a1b55e9ef33f3b65f9b7afc9e1fa2b4067eb5099f",
    }
    for role, expected in hashes.items():
        model = LLMPrompt(FakeLLM(), PROMPT.with_name(f"{role}_v1.md"), scoring_mode="votes")
        assert model.frozen_state()["prompt_sha"] == expected


def test_nearest_examples_use_cosine_and_break_ties_by_id():
    import pandas as pd

    vectors = {
        "пример А": [1, 0], "пример Б": [5, 0], "пример В": [4, 10],
        "пример Г": [1, 0], "пример Д": [0, 2], "пример Е": [0, 1],
        "запрос первый": [1, 0], "запрос второй": [0, 1],
    }

    class Embedder:
        def encode(self, texts):
            return np.array([vectors[text] for text in texts])

    fake = FakeLLM()
    model = LLMPrompt(fake, PROMPT, k_shot=4, example_selection="nearest", embedder=Embedder())
    model.fit(list(vectors)[:6], np.array([0, 0, 0, 1, 1, 1]),
              pd.DataFrame({"id": ["3", "2", "1", "6", "5", "4"]}))
    from appeals.experiments.budget import request_context
    with request_context(max_input_tokens=512, context_window=576,
                         count_tokens=lambda messages: sum(len(m["content"].split()) for m in messages)):
        model.predict_proba(["запрос первый", "запрос второй"], None)
    selected = [{text for text in list(vectors)[:6] if text in messages[0]["content"]}
                for messages in fake.seen]
    assert selected == [
        {"пример А", "пример Б", "пример Г", "пример Е"},
        {"пример Б", "пример В", "пример Д", "пример Е"},
    ]


@pytest.mark.parametrize("strategy", ["random", "nearest"])
def test_query_selection_validates_full_context_and_class_counts(settings, strategy):
    import pandas as pd

    from appeals.experiments.budget import BudgetError, request_context

    fake_settings = dataclasses.replace(settings, fake_backends=True)
    spec = {"method": "llm_few", "example_selection": strategy, "k_shot": 4,
            "scoring_mode": "votes", "seed": 20261023}
    model = registry.build(registry.resolve_spec(spec), fake_settings)
    texts = [f"пример [{i}]" for i in range(10)]
    labels = np.repeat([0, 1], 5)
    meta = pd.DataFrame({"id": range(10)})
    with pytest.raises(ValueError, match="requires 2 examples of class 1"):
        model.fit(texts[:6], labels[:6], meta.iloc[:6])
    assert model.client.calls == 0

    model.fit(texts, labels, meta)
    with pytest.raises(BudgetError, match="verified context budget"):
        model.score("запрос первый")
    assert model.client.calls == 0

    def count(messages):
        system, user = messages
        assert system["content"].count("пример [") == 4
        assert "запрос первый" in user["content"]
        return 95

    with request_context(max_input_tokens=100, context_window=150, count_tokens=count):
        with pytest.raises(BudgetError, match=r"95 \+ 64"):
            model.score("запрос первый")
    assert model.client.calls == 0

    with pytest.raises(ValueError, match="requires 2 examples of class 1"):
        model.fit(texts[:6], labels[:6], meta.iloc[:6])
    with pytest.raises(ValueError, match="fit is required"):
        model.score("запрос первый")
    assert model.client.calls == 0


def test_random_selection_is_reproducible_across_batch_and_training_order(settings):
    import pandas as pd

    from appeals.experiments.budget import request_context

    spec = registry.resolve_spec({"method": "llm_few", "example_selection": "random",
                                  "k_shot": 4, "seed": 20261023})
    settings = dataclasses.replace(settings, fake_backends=True)
    texts = [f"пример [{i}]" for i in range(10)]
    labels = np.repeat([0, 1], 5)
    meta = pd.DataFrame({"id": range(10)})
    first = registry.build(spec, settings).fit(texts, labels, meta)
    second = registry.build(spec, settings).fit(texts[::-1], labels[::-1], meta.iloc[::-1])
    queries = ["запрос первый", "запрос второй"]
    with request_context(max_input_tokens=1024, context_window=1088,
                         count_tokens=lambda messages: sum(len(m["content"].split()) for m in messages)):
        first.predict_proba(queries, None)
        second.predict_proba(queries[::-1], None)
    assert first.client.seen == second.client.seen[::-1]
    assert first.frozen_state() == second.frozen_state()
    for messages in first.client.seen:
        content = messages[0]["content"]
        assert sum(text in content for text in texts[:5]) == 2
        assert sum(text in content for text in texts[5:]) == 2
    assert first.client.seen[0][0] != first.client.seen[1][0]
