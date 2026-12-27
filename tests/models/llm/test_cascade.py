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


def test_learned_policy_can_verify_unanimous_votes():
    from appeals.eval.routing import RoutingPolicy
    c = Cascade(FakeLLM(script=[['да', 'да', 'да'], ['нет']]), CLS, VER,
                n_runs=3, verify_runs=1, verify_scoring='votes', verify_temperature=0.)
    c.policy = RoutingPolicy(-np.inf, np.inf, .5)
    assert c.predict_proba(['x'], META1).tolist() == [0]
    assert c.cost.llm_calls == 4


def test_learned_policy_can_skip_disagreement():
    from appeals.eval.routing import RoutingPolicy
    c = Cascade(FakeLLM(script=[['да', 'нет', 'да']]), CLS, VER, n_runs=3)
    c.policy = RoutingPolicy(.5, .5, .5)
    assert c.predict_proba(['x'], META1).tolist() == [1]
    assert c.cost.llm_calls == 3


@pytest.mark.parametrize("script", [[['да', 'не знаю', 'да']], [['да', 'нет', 'да'], ['не знаю', 'да', 'нет']]])
def test_incomplete_stages_abort(script):
    from appeals.eval.routing import RoutingPolicy
    c = Cascade(FakeLLM(script=script), CLS, VER, n_runs=3)
    c.policy = RoutingPolicy(-np.inf, np.inf, .5)
    with pytest.raises(ValueError, match='incomplete'):
        c.predict_proba(['x'], META1)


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




def test_prompt_and_token_limits_reach_both_stages():
    from appeals.eval.routing import RoutingPolicy
    sent = []
    class Spy(FakeLLM):
        def complete(self, messages, **kw):
            sent.append(kw.get('max_tokens'))
            return super().complete(messages, **kw)
    client = Spy()
    c = Cascade(client, CLS, VER, n_runs=3, max_tokens=8, verify_max_tokens=9, max_chars=5)
    c.policy = RoutingPolicy(-np.inf, np.inf, .5)
    c.predict_proba(['абвгдежзик'], META1)
    assert sent == [8, 8, 8, 9, 9, 9]
    assert all('абвгд' in m[-1]['content'] and 'абвгде' not in m[-1]['content'] for m in client.seen)
