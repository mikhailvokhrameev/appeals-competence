from types import SimpleNamespace

import numpy as np

from appeals.models.embeddings import Embedder, FakeEmbedder


class CountingBackend:
    """Запоминает, какие тексты дошли до «модели»."""

    def __init__(self, dim: int = 4) -> None:
        self.encoded: list[str] = []
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        self.encoded.extend(texts)
        out = np.zeros((len(texts), self.dim))
        for i, t in enumerate(texts):
            out[i, len(t) % self.dim] = 3.0
            out[i, 0] += 1.0
        return out


def test_embedder_cache_avoids_recompute(tmp_path):
    e = Embedder("fake", tmp_path, backend=CountingBackend())
    e.encode(["a", "b"])
    e.encode(["b", "c"])
    assert e.backend.encoded == ["a", "b", "c"]


def test_embedder_output_normalised_float32_in_input_order(tmp_path):
    e = Embedder("fake", tmp_path, backend=CountingBackend())
    first = e.encode(["aa", "b", "aa"])
    assert first.dtype == np.float32 and first.shape == (3, 4)
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-6)
    assert np.array_equal(first[0], first[2])
    again = e.encode(["b", "aa"])  # целиком из кэша, порядок входа сохраняется
    assert np.array_equal(again[0], first[1]) and np.array_equal(again[1], first[0])


def test_embedder_deduplicates_misses_within_call(tmp_path):
    e = Embedder("fake", tmp_path, backend=CountingBackend())
    e.encode(["x", "y", "x"])
    assert e.backend.encoded == ["x", "y"]


def test_embedder_cache_persists_across_instances(tmp_path):
    Embedder("fake", tmp_path, backend=CountingBackend()).encode(["a", "b"])
    second = Embedder("fake", tmp_path, backend=CountingBackend())
    v = second.encode(["b", "a"])
    assert second.backend.encoded == [] and v.shape == (2, 4)


def test_embedder_cache_keyed_by_model_path(tmp_path):
    Embedder("model-1", tmp_path, backend=CountingBackend()).encode(["a"])
    other = Embedder("model-2", tmp_path, backend=CountingBackend())
    other.encode(["a"])
    assert other.backend.encoded == ["a"]


def test_embedder_counts_backend_seconds_only(tmp_path):
    e = Embedder("fake", tmp_path, backend=CountingBackend())
    e.encode(["a"])
    spent = e.seconds
    assert spent > 0.0
    e.encode(["a"])  # кэш: бэкенд не вызывался
    assert e.seconds == spent


def test_embedder_empty_input(tmp_path):
    e = Embedder("fake", tmp_path, backend=CountingBackend())
    assert e.encode([]).shape[0] == 0 and e.backend.encoded == []


def test_fake_embedder_similarity():
    v = FakeEmbedder().encode(["банк кредит карта", "банк кредит", "мусор подъезд"])
    assert v[0] @ v[1] > v[0] @ v[2]


def test_fake_embedder_deterministic_normalised():
    a = FakeEmbedder().encode(["Банк кредит", "мусор"])
    b = FakeEmbedder().encode(["банк КРЕДИТ", "мусор"])
    assert a.dtype == np.float32 and a.shape == (2, 32)
    assert np.array_equal(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-6)


def slow_clock(monkeypatch, step: float = 10.0) -> None:
    """Часы эмбеддера: каждый вызов perf_counter сдвигает время на `step` с."""
    now = iter(step * i for i in range(10_000))
    monkeypatch.setattr("appeals.models.embeddings.time", SimpleNamespace(perf_counter=lambda: next(now)))


def test_charged_seconds_same_on_cache_hits(tmp_path, monkeypatch):
    slow_clock(monkeypatch)
    cold = Embedder("fake", tmp_path, backend=CountingBackend())
    cold.encode(["a", "b"])  # один вызов бэкенда: 10 с на два текста
    assert cold.seconds == 10.0 and cold.charged_seconds == 10.0
    warm = Embedder("fake", tmp_path, backend=CountingBackend())
    warm.encode(["a", "b"])
    assert warm.backend.encoded == [] and warm.seconds == 0.0
    assert warm.charged_seconds == cold.charged_seconds


def test_charged_seconds_mixes_hits_and_misses(tmp_path, monkeypatch):
    slow_clock(monkeypatch)
    e = Embedder("fake", tmp_path, backend=CountingBackend())
    e.encode(["a", "b"])  # по 5 с на текст
    e.encode(["b", "c"])  # b из кэша (5 с), c — промах (10 с)
    assert e.seconds == 20.0 and e.charged_seconds == 10.0 + 15.0


def test_fake_embedder_charged_equals_measured():
    f = FakeEmbedder()
    f.encode(["банк", "кредит"])
    assert f.charged_seconds == f.seconds > 0.0


def test_backend_construction_time_not_charged(tmp_path, monkeypatch):
    now = iter(float(i) for i in range(10_000))  # каждый замер — +1 с
    monkeypatch.setattr("appeals.models.embeddings.time", SimpleNamespace(perf_counter=lambda: next(now)))
    ticks = []

    class SlowBuild(Embedder):
        def _backend(self):
            if self.backend is None:
                for _ in range(100):  # «загрузка модели» съедает 100 замеров часов
                    ticks.append(next(now))
                self.backend = CountingBackend()
            return self.backend

    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "weights").write_bytes(b"synthetic")
    e = SlowBuild(str(artifact), tmp_path / "cache")
    e.encode(["a", "b"])
    assert e.seconds < 5 and e.charged_seconds < 5


def test_max_length_changes_cache_key(tmp_path):
    a = Embedder("m", tmp_path, max_length=128, backend=CountingBackend())
    b = Embedder("m", tmp_path, max_length=256, backend=CountingBackend())
    assert a._key("t") != b._key("t")
    a.encode(["t"])
    b.encode(["t"])
    assert b.backend.encoded == ["t"]  # кэш a не использован


def test_missing_sentence_transformers_gives_clear_error(tmp_path, monkeypatch):
    import sys

    import pytest

    from appeals.config import ConfigError

    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import -> ImportError
    with pytest.raises(ConfigError, match="uv sync --extra embed"):
        from appeals.models.embeddings import _SentenceTransformersBackend
        _SentenceTransformersBackend("m", 16, 128, None)


def test_loaded_backend_cannot_poison_replaced_artifact_cache(tmp_path):
    from appeals.experiments.protocol import ProtocolError
    import pytest
    artifact = tmp_path/'artifact'
    artifact.mkdir()
    weights = artifact/'weights'
    weights.write_text('A')
    class WeightsBackend:
        def __init__(self):
            self.version = weights.read_text()
        def encode(self, texts):
            return np.array([[1., 0.] if self.version == 'A' else [0., 1.] for _ in texts])
    cache = tmp_path/'cache'
    original = Embedder(str(artifact), cache, backend=WeightsBackend())
    np.testing.assert_array_equal(original.encode(['old']), [[1., 0.]])
    weights.write_text('B')
    with pytest.raises(ProtocolError, match='changed'):
        original.encode(['new'])
    fresh = Embedder(str(artifact), cache, backend=WeightsBackend())
    np.testing.assert_array_equal(fresh.encode(['new']), [[0., 1.]])
