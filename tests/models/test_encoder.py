import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from appeals.models import registry
from appeals.models.embeddings import Embedder, FakeEmbedder
from appeals.models.encoder import EncoderLR


class PathEmbedder(FakeEmbedder):
    model_path = "/srv/models/USER-bge-m3"


def test_encoder_lr_on_synthetic(sample_df):
    # при dim=32 (по умолчанию) AUC на синтетике ~0.71: слова склеиваются в 32 корзинах
    tr, te = sample_df.iloc[::2], sample_df.iloc[1::2]
    m = EncoderLR(FakeEmbedder(dim=256)).fit(tr.text.tolist(), tr.label.to_numpy(), tr)
    p = m.predict_proba(te.text.tolist(), te)
    assert p.shape == (len(te),) and roc_auc_score(te.label, p) > 0.8


def test_encoder_lr_cost_counts_inference_only(sample_df):
    tr, te = sample_df.iloc[::2], sample_df.iloc[1::2]
    m = EncoderLR(FakeEmbedder()).fit(tr.text.tolist(), tr.label.to_numpy(), tr)
    assert m.cost.seconds == 0.0
    m.predict_proba(te.text.tolist(), te)
    assert m.cost.seconds > 0.0


def test_encoder_lr_predict_before_fit(sample_df):
    with pytest.raises(RuntimeError):
        EncoderLR(FakeEmbedder()).predict_proba(["текст"], sample_df.head(1))


def test_encoder_lr_frozen_state_strips_directories():
    # PathEmbedder is a FakeEmbedder subclass: only its content contract is public.
    assert EncoderLR(PathEmbedder()).frozen_state() == EncoderLR(FakeEmbedder()).frozen_state()
    frozen = EncoderLR(FakeEmbedder()).frozen_state()
    assert len(frozen['embedder_fingerprint']) == 64
    assert 'fake' not in str(frozen)


def test_registry_builds_encoder_lr_with_fake_backend(settings):
    fake = dataclasses.replace(settings, fake_backends=True)
    m = registry.build({"method": "encoder_lr", "C": 0.5}, fake)
    assert isinstance(m, EncoderLR) and isinstance(m.embedder, FakeEmbedder) and m.C == 0.5


def test_encoder_lr_cost_same_on_cold_and_warm_cache(sample_df, tmp_path, monkeypatch):
    now = iter(10.0 * i for i in range(10_000))  # каждый замер эмбеддера — 10 с
    monkeypatch.setattr("appeals.models.embeddings.time", SimpleNamespace(perf_counter=lambda: next(now)))
    tr, te = sample_df.iloc[::2], sample_df.iloc[1::2]
    texts = te.text.tolist()

    def run() -> tuple[EncoderLR, float]:
        m = EncoderLR(Embedder("fake", tmp_path, backend=FakeEmbedder()))
        m.fit(tr.text.tolist(), tr.label.to_numpy(), tr)
        m.predict_proba(texts, te)
        return m, m.cost.seconds

    cold, cold_cost = run()  # обучающие тексты уже в кэше после fit, валидационные — промахи
    warm, warm_cost = run()  # всё из кэша
    assert warm.embedder.seconds == 0.0 and cold.embedder.seconds > 0.0
    assert cold_cost > 9.0 and warm_cost == pytest.approx(cold_cost, abs=0.5)  # разница — лишь время регрессии


def test_frozen_state_includes_max_length(tmp_path):
    e = Embedder("/srv/USER-bge-m3", tmp_path, max_length=512, backend=FakeEmbedder())
    frozen = EncoderLR(e).frozen_state()
    assert frozen['max_length'] == 512 and len(frozen['embedder_fingerprint']) == 64
    assert 'USER-bge-m3' not in str(frozen)


def test_registry_passes_embedder_params(settings, tmp_path):
    real = dataclasses.replace(settings, fake_backends=False, embedder_path="/m/x", cache_dir=tmp_path)
    m = registry.build(
        {"method": "encoder_lr", "max_length": 256, "batch_size": 4, "device": "cpu", "C": 0.5}, real
    )
    assert (m.embedder.max_length, m.embedder.batch_size, m.embedder.device) == (256, 4, "cpu")
    assert m.C == 0.5
