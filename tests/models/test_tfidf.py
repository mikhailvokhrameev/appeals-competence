import numpy as np
from sklearn.metrics import roc_auc_score

from appeals.models import registry
from appeals.models.tfidf import TfidfLR


def test_tfidf_learns_synthetic(sample_df):
    tr, te = sample_df.iloc[::2], sample_df.iloc[1::2]
    m = TfidfLR().fit(tr.text.tolist(), tr.label.to_numpy(), tr)
    p = m.predict_proba(te.text.tolist(), te)
    assert p.shape == (len(te),) and roc_auc_score(te.label, p) > 0.8


def test_tfidf_deterministic(sample_df):
    tr, te = sample_df.iloc[::2], sample_df.iloc[1::2]
    a = TfidfLR(seed=7).fit(tr.text.tolist(), tr.label.to_numpy(), tr).predict_proba(te.text.tolist(), te)
    b = TfidfLR(seed=7).fit(tr.text.tolist(), tr.label.to_numpy(), tr).predict_proba(te.text.tolist(), te)
    assert np.array_equal(a, b)


def test_tfidf_state_and_inference_time(sample_df):
    m = TfidfLR().fit(sample_df.text.tolist(), sample_df.label.to_numpy(), sample_df)
    assert m.frozen_state() == {}
    p = m.predict_proba(sample_df.text.tolist()[:5], sample_df.head(5))
    assert p.dtype == float and ((0 <= p) & (p <= 1)).all()
    assert m.cost.seconds > 0.0


def test_registry_builds_tfidf_with_params(settings):
    m = registry.build({"method": "tfidf_lr", "C": 0.5}, settings)
    assert isinstance(m, TfidfLR) and m.name == "tfidf_lr" and m.C == 0.5
