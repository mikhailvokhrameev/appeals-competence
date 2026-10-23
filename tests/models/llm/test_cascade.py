import dataclasses
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from appeals.models import registry
from appeals.models.llm import FakeLLM, LLMReply
from appeals.models.llm.cascade import Cascade
from appeals.models.llm.prompting import VOTE_TEMPERATURE

PROMPTS = Path(__file__).resolve().parents[3] / "experiments" / "prompts"
CLS = PROMPTS / "classify_v1.md"
VER = PROMPTS / "verify_v1.md"
EMPTY_META = pd.DataFrame({"id": [], "banks": [], "category": []})
META1 = pd.DataFrame({"id": ["s1"], "banks": [False], "category": ["синт"]})


def _meta(n: int) -> pd.DataFrame:
    return pd.DataFrame({"id": [f"s{i}" for i in range(n)], "banks": [False] * n, "category": ["синт"] * n})


def _cascade(llm, **kw) -> Cascade:
    return Cascade(llm, CLS, VER, **kw).fit([], np.array([]), EMPTY_META)


def test_unanimous_skips_verification():
    llm = FakeLLM(not_cb_words={"мусор"})
    c = Cascade(llm, CLS, VER, n_runs=3).fit([], np.array([]), EMPTY_META)
    p = c.predict_proba(["Не вывозят мусор"], META1)
    assert p[0] == 0.0 and c.stage_summary()["verified_share"] == 0.0
    assert llm.calls == 3 and c.stage_summary()["unanimous_share"] == 1.0


def test_disagreement_goes_to_verification():
    llm = FakeLLM(script=[["да", "нет", "да"], ["нет"]])  # три прогона, затем проверка
    c = _cascade(llm, n_runs=3)
    p = c.predict_proba(["Синтетическое обращение"], META1)
    assert p[0] == pytest.approx(0.1)  # p_yes проверки на «нет»
    assert llm.calls == 4 and c.stage_summary()["verified_share"] == 1.0
    assert c.stage_summary()["unanimous_share"] == 0.0
    verify_messages = llm.seen[3]
    assert verify_messages[0]["content"] != llm.seen[0][0]["content"]  # проверка — свой промпт


def test_score_is_continuous_not_binary():
    c = _cascade(FakeLLM(script=[["да", "нет", "да"], ["да"]]), n_runs=3)
    p = c.predict_proba(["Синтетическое обращение"], META1)
    assert 0.0 < p[0] < 1.0


def test_verification_vote_when_no_logprobs():
    c = _cascade(FakeLLM(logprobs=False, script=[["нет", "да", "нет"], ["да"]]), n_runs=3)
    assert c.predict_proba(["Синтетическое обращение"], META1).tolist() == [1.0]


def test_no_truncation_by_default():
    long = "а " * 5000
    llm = FakeLLM()
    _cascade(llm).predict_proba([long], META1)
    recorded = llm.seen[-1][-1]["content"]
    assert long.strip() in recorded


def test_max_chars_truncates_both_stages():
    llm = FakeLLM(script=[["да", "нет", "да"]])
    _cascade(llm, max_chars=5).predict_proba(["абвгдежзик"], META1)
    assert len(llm.seen) == 4
    assert all("абвгд" in m[-1]["content"] and "абвгде" not in m[-1]["content"] for m in llm.seen)


def test_stage1_votes_at_vote_temperature_verification_at_zero():
    seen = []

    class Spy(FakeLLM):
        def complete(self, messages, *, temperature, run=0, logprobs=True, **kw):
            seen.append((temperature, run, logprobs))
            return super().complete(messages, temperature=temperature, run=run, logprobs=logprobs, **kw)

    _cascade(Spy(script=[["да", "нет", "да"]]), n_runs=3).predict_proba(["x"], META1)
    assert seen[:3] == [(VOTE_TEMPERATURE, 0, False), (VOTE_TEMPERATURE, 1, False), (VOTE_TEMPERATURE, 2, False)]
    assert seen[3] == (0.0, 0, True)


def test_unanimous_counts_only_parsed_runs():
    c = _cascade(FakeLLM(script=[["да", "не знаю", "да"]]), n_runs=3)
    assert c.predict_proba(["x"], META1).tolist() == [1.0]
    assert c.stage_summary()["unanimous_share"] == 1.0 and c.stage_summary()["verified_share"] == 0.0


def test_failed_verification_falls_back_to_votes():
    llm = FakeLLM(fail_every=4, script=[["да", "нет", "да"]])  # 4-й вызов — проверка — падает
    c = _cascade(llm, n_runs=3)
    p = c.predict_proba(["x"], META1)
    assert p[0] == pytest.approx(2 / 3)
    s = c.stage_summary()
    assert s["verified_share"] == 1.0 and s["verify_failed_share"] == 1.0 and s["failed_share"] == 0.0
    assert c.cost.failures == 1 and c.cost.llm_calls == 4


def test_unparsed_verification_falls_back_to_votes():
    c = _cascade(FakeLLM(logprobs=False, script=[["да", "нет", "нет"], ["абв"]]), n_runs=3)
    assert c.predict_proba(["x"], META1)[0] == pytest.approx(1 / 3)
    assert c.stage_summary()["verify_failed_share"] == 1.0


def test_no_parsed_votes_gives_nan_without_verification():
    llm = FakeLLM(fail_every=1)
    c = _cascade(llm, n_runs=3)
    p = c.predict_proba(["x"], META1)
    assert math.isnan(p[0]) and llm.calls == 3
    s = c.stage_summary()
    assert s["failed_share"] == 1.0 and s["verified_share"] == 0.0 and s["unanimous_share"] == 0.0


def test_stage_log_accumulates_over_calls():
    c = _cascade(FakeLLM(script=[["да", "да", "да"], ["да", "нет", "да"], ["нет"]]), n_runs=3)
    c.predict_proba(["a"], _meta(1))
    c.predict_proba(["b"], pd.DataFrame({"id": ["s9"], "banks": [True], "category": ["синт"]}))
    log = c.stage_log
    assert list(log.columns) == ["id", "v", "unanimous", "verified", "score"]
    assert log["id"].tolist() == ["s0", "s9"]
    assert log["unanimous"].tolist() == [True, False] and log["verified"].tolist() == [False, True]
    assert log["v"].tolist() == pytest.approx([1.0, 2 / 3]) and log["score"].tolist() == pytest.approx([1.0, 0.1])
    assert c.stage_counts == {"n": 2, "unanimous": 1, "verified": 1, "failed": 0, "verify_failed": 0}
    assert c.stage_summary() == {"unanimous_share": 0.5, "verified_share": 0.5, "failed_share": 0.0,
                                 "verify_failed_share": 0.0}


def test_stage_summary_empty():
    assert _cascade(FakeLLM()).stage_summary()["verified_share"] == 0.0


def test_cost_covers_both_stages_including_cache_hits():
    class Cached(FakeLLM):
        def complete(self, messages, **kw):
            reply = super().complete(messages, **kw)
            return LLMReply(reply.text, reply.p_yes, 10, 2, failed=False, cached=True, seconds=0.5)

    c = _cascade(Cached(script=[["да", "нет", "да"]]), n_runs=3)
    c.predict_proba(["x"], META1)
    assert (c.cost.llm_calls, c.cost.tokens_in, c.cost.tokens_out) == (4, 40, 8)
    assert c.cost.seconds == pytest.approx(2.0)


def test_few_shot_examples_only_in_classification():
    llm = FakeLLM(script=[["да", "нет", "да"]])
    c = Cascade(llm, CLS, VER, n_runs=3, k_shot=2).fit(["пример ЦБ", "пример не ЦБ"], np.array([1, 0]), _meta(2))
    c.predict_proba(["x"], META1)
    assert "пример ЦБ" in llm.seen[0][0]["content"]
    assert "пример" not in llm.seen[3][0]["content"]


def test_frozen_state_nests_both_prompts():
    c = Cascade(FakeLLM(), CLS, VER, n_runs=3, k_shot=2).fit(["a", "b"], np.array([1, 0]), _meta(2))
    state = c.frozen_state()
    assert set(state) == {"classify", "verify"}
    assert isinstance(state["classify"], dict) and isinstance(state["verify"], dict)
    assert state["classify"]["prompt_sha"] == hashlib.sha256(CLS.read_bytes()).hexdigest()
    assert state["verify"]["prompt_sha"] == hashlib.sha256(VER.read_bytes()).hexdigest()
    assert state["classify"]["scoring"] == "votes" and state["classify"]["n_runs"] == 3
    assert state["classify"]["k_shot"] == 2 and len(state["classify"]["examples_sha"]) == 64
    assert state["verify"]["scoring"] == "logprobs" and state["verify"]["k_shot"] == 0
    assert Cascade(FakeLLM(logprobs=False), CLS, VER).frozen_state()["verify"]["scoring"] == "votes"


def test_verify_prompt_states_label_rule():
    t = VER.read_text(encoding="utf-8")
    assert "другим органом" in t and "442" in t
    system, user = t.split("<!-- user -->")
    assert "{text}" in user and "{examples}" not in t
    assert "сомнева" not in t and "пенси" not in t  # только правило §3, без тем и смещения решения


def test_registry_cascade_with_fake_backend(settings):
    fake = dataclasses.replace(settings, fake_backends=True)
    c = registry.build({"method": "cascade", "n_runs": 3}, fake)
    assert isinstance(c, Cascade) and c.name == "cascade"
    assert c.classifier.client is c.verifier.client and isinstance(c.classifier.client, FakeLLM)
    assert c.classifier.prompt_path == CLS and c.verifier.prompt_path == VER


def test_max_tokens_reaches_both_stages():
    sent = []

    class Spy(FakeLLM):
        def complete(self, messages, **kw):
            sent.append(kw.get("max_tokens"))
            return super().complete(messages, **kw)

    c = _cascade(Spy(script=[["да", "нет", "да"]]), n_runs=3, max_tokens=8)
    c.predict_proba(["x"], META1)
    assert sent == [8, 8, 8, 8]
    assert c.frozen_state()["classify"]["max_tokens"] == c.frozen_state()["verify"]["max_tokens"] == 8
