import numpy as np
import pytest

from appeals.models import registry
from appeals.models.base import CostLog
from appeals.models.registry import UnknownMethodError
from appeals.models.trivial import AllCB


def test_all_cb_returns_ones(sample_df):
    m = AllCB().fit(sample_df.text.tolist(), sample_df.label.to_numpy(), sample_df)
    assert (m.predict_proba(["x", "y"], sample_df.head(2)) == 1.0).all()


def test_all_cb_shape_and_state(sample_df):
    m = AllCB()
    p = m.predict_proba(sample_df.text.tolist()[:5], sample_df.head(5))
    assert p.shape == (5,) and p.dtype == float
    assert m.frozen_state() == {}
    assert m.cost == CostLog()


def test_cost_log_add_and_per_item():
    a = CostLog(llm_calls=2, tokens_in=100, tokens_out=10, failures=1, seconds=2.0)
    a.add(CostLog(llm_calls=2, tokens_in=100, tokens_out=30, failures=0, seconds=2.0))
    assert a == CostLog(4, 200, 40, 1, 4.0)
    assert a.per_item(4) == {"llm_calls": 1.0, "tokens_in": 50.0, "tokens_out": 10.0,
                             "failures": 0.25, "seconds": 1.0, "network_attempts": 0.0,
                             "cache_hits": 0.0, "retry_wait_seconds": 0.0, "historical_seconds": 0.0,
                             "calls_with_prompt_tokens": 0.0, "calls_with_completion_tokens": 0.0}
    assert a.per_item(0)["llm_calls"] == 0.0


def test_registry_builds_all_cb(settings):
    m = registry.build({"method": "all_cb"}, settings)
    assert isinstance(m, AllCB) and m.name == "all_cb"


def test_registry_unknown_name_lists_known(settings):
    with pytest.raises(UnknownMethodError, match="all_cb"):
        registry.build({"method": "nope"}, settings)


def test_registry_override_is_temporary(settings):
    class Other(AllCB):
        def predict_proba(self, texts, meta):
            return np.zeros(len(texts))

    with registry.override("other", Other):
        assert isinstance(registry.build({"method": "other"}, settings), Other)
    with pytest.raises(UnknownMethodError):
        registry.build({"method": "other"}, settings)
