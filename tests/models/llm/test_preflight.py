import pytest
import math
from pathlib import Path
from types import SimpleNamespace as NS

from appeals.models.llm.client import _p_yes, FakeLLM
from appeals.models.llm.prompting import LLMPrompt

PROMPT = Path("experiments/prompts/classify_v1.md")

def test_missing_other_label_is_unknown():
    choice = NS(logprobs=NS(content=[NS(top_logprobs=[NS(token="да", logprob=math.log(.02))])]))
    assert _p_yes(choice) is None

def test_partial_vote_is_refusal():
    model = LLMPrompt(FakeLLM(script=["да", "?", "?"]), PROMPT, n_runs=3, votes_only=True)
    assert math.isnan(model.score("Синтетический текст"))

def test_missing_logprob_is_refusal():
    model = LLMPrompt(FakeLLM(logprobs=False), PROMPT, scoring_mode="label_logprobs")
    assert math.isnan(model.score("Синтетический текст"))

def test_top_k_is_not_contract():
    from appeals.models.llm.preflight import check_label_scoring
    assert not check_label_scoring(FakeLLM(), {"labels": ["да", "нет"]})["eligible_logprobs"]


def test_check_llm_cli_is_synthetic_and_does_not_load_data(tmp_path, capsys):
    from appeals.cli import main
    cfg = tmp_path / "config.yaml"
    cfg.write_text("label_spec: {labels: [да, нет]}\n")
    assert main(["check-llm", str(cfg)]) == 0
    assert '"eligible_logprobs": false' in capsys.readouterr().out


def test_hybrid_does_not_replace_refusal():
    import numpy as np
    from appeals.models.base import CostLog
    from appeals.models.hybrid import Hybrid
    class Scores:
        cost = CostLog()
        def __init__(self, value): self.value = value
        def predict_proba(self, texts, meta): return np.full(len(texts), self.value)
    from appeals.eval.routing import RoutingPolicy
    import pandas as pd
    model = Hybrid(Scores(.5), Scores(float("nan")))
    model.policy = RoutingPolicy(.3, .7, .5)
    with pytest.raises(ValueError, match="incomplete"):
        model.predict_proba(["synthetic"], pd.DataFrame({"id": ["synthetic"]}))
