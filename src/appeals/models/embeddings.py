"""Эмбеддер текстов с дисковым кэшем и детерминированная подделка для тестов."""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from appeals.config import ConfigError


class Backend(Protocol):
    """Всё, что умеет превращать список текстов в матрицу (n, d)."""

    def encode(self, texts: list[str]) -> np.ndarray: ...


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norms > 0, norms, 1.0)


class _SentenceTransformersBackend:
    """Настоящая модель; sentence-transformers импортируется только здесь (extra `embed`)."""

    def __init__(self, model_path: str, batch_size: int, max_length: int, device: str | None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as err:
            raise ConfigError("не найден sentence-transformers: установите extra (uv sync --extra embed)") from err

        self.model = SentenceTransformer(model_path, device=device)
        self.model.max_seq_length = max_length
        self.batch_size = batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True
        )


class Embedder:
    """Нормированные эмбеддинги с кэшем на диске: на модель уходят только промахи.

    Ключ кэша — sha256 от пути к модели, `max_length` и текста, один небольшой `.npz` на ключ в `cache_dir`:
    вектор и время его вычисления (время вызова бэкенда на пачку промахов, поделённое на её размер).
    Кэш лежит вне git (под `APPEALS_CACHE_DIR`) и содержит производные от текстов обращений.

    Два счётчика (с): `seconds` — фактическое время бэкенда в этом процессе (кэш-попадания его не
    увеличивают); `charged_seconds` — сумма сохранённых времён вычисления по всем запрошенным текстам
    (каждое вхождение текста в запросе, включая повторы, тарифицируется отдельно), попадания и промахи вместе. Для учёта стоимости методов
    нужен второй: он не зависит от того, лежит ли вектор уже в кэше.
    """

    def __init__(
        self,
        model_path: str,
        cache_dir: Path,
        batch_size: int = 16,
        max_length: int = 8192,
        device: str | None = None,
        *,
        backend: Backend | None = None,
    ) -> None:
        self.model_path = model_path
        self.cache_dir = Path(cache_dir)
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self.backend = backend
        from appeals.experiments.protocol import runtime_identity
        self._cache_runtime = runtime_identity()
        self._active_fingerprint = None
        self._backend_fingerprint = self.artifact_fingerprint() if backend is not None else None
        self.seconds = 0.0
        self.charged_seconds = 0.0

    def artifact_fingerprint(self) -> str:
        from appeals.experiments.protocol import artifact_identity, digest
        if self.backend is not None and not isinstance(self.backend, _SentenceTransformersBackend):
            if not Path(self.model_path).exists():
                return digest({'test_backend': type(self.backend).__qualname__, 'path': self.model_path})
        return artifact_identity(Path(self.model_path))['fingerprint']

    def _key(self, text: str) -> str:
        from appeals.experiments.protocol import digest, runtime_identity
        return digest([self._active_fingerprint or self.artifact_fingerprint(), self._cache_runtime, self.max_length,
                       self.batch_size, self.device, 'l2_float32', text])

    def _path(self, text: str) -> Path:
        return self.cache_dir / f"{self._key(text)}.npz"

    def _backend(self) -> Backend:
        if self.backend is None:
            self.backend = _SentenceTransformersBackend(
                self.model_path, self.batch_size, self.max_length, self.device
            )
        return self.backend

    def encode(self, texts: list[str]) -> np.ndarray:
        """Матрица float32 (n, d), строки — в порядке `texts`, нормированы по L2."""
        from appeals.experiments.protocol import ProtocolError
        current = self.artifact_fingerprint()
        if self.backend is not None and self._backend_fingerprint != current:
            raise ProtocolError('embedder artifact changed after backend load; create a new instance')
        self._active_fingerprint = current
        found: dict[str, tuple[np.ndarray, float]] = {}
        misses: list[str] = []
        for t in dict.fromkeys(texts):  # без повторов, в порядке появления
            path = self._path(t)
            if path.exists():
                with np.load(path) as z:
                    found[t] = (z["vec"], float(z["seconds"]))
            else:
                misses.append(t)
        if misses:
            backend = self._backend()  # загрузка модели — до таймера: в кэш попадает только время вычисления
            if self.artifact_fingerprint() != current:
                raise ProtocolError('embedder artifact changed during backend load')
            self._backend_fingerprint = current
            start = time.perf_counter()
            fresh = _normalise(backend.encode(misses))
            if self.artifact_fingerprint() != current:
                raise ProtocolError('embedder artifact changed during inference; cache was not written')
            spent = time.perf_counter() - start
            self.seconds += spent
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            for t, vec in zip(misses, fresh, strict=True):
                found[t] = (vec, spent / len(misses))
                tmp = self._path(t).with_suffix(".tmp.npz")
                np.savez(tmp, vec=vec, seconds=found[t][1])
                tmp.replace(self._path(t))
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        self.charged_seconds += sum(found[t][1] for t in texts)
        return np.stack([found[t][0] for t in texts])


class FakeEmbedder:
    """Мешок хэшированных слов: детерминированно, без модели; близкие по словам тексты близки."""

    model_path = "fake"

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim
        self.seconds = 0.0
        self.charged_seconds = 0.0  # кэша нет: учтённое время совпадает с фактическим

    def _bucket(self, token: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big")
        return h % self.dim, 1.0 if (h >> 32) & 1 else -1.0

    def encode(self, texts: list[str]) -> np.ndarray:
        start = time.perf_counter()
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in re.findall(r"\w+", text.lower()):
                j, sign = self._bucket(token)
                out[i, j] += sign
        out = _normalise(out)
        spent = time.perf_counter() - start
        self.seconds += spent
        self.charged_seconds += spent
        return out
