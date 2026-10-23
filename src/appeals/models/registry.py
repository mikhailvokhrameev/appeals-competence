"""Реестр методов: спецификация `{"method": имя, **параметры}` -> экземпляр метода."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

from appeals.config import Settings
from appeals.models.base import Method
from appeals.models.embeddings import Embedder, FakeEmbedder
from appeals.models.encoder import EncoderLR
from appeals.models.keywords import Keywords
from appeals.models.tfidf import TfidfLR
from appeals.models.trivial import AllCB

# Значение — фабрика `(settings=..., **параметры) -> Method`; класс, конструктор которого
# принимает `settings=None`, сам является фабрикой.
# Остальные методы (llm_zero, llm_few, cascade, hybrid) регистрируются по мере реализации.


def _encoder_lr(
    settings: Settings,
    max_length: int | None = None,
    batch_size: int | None = None,
    device: str | None = None,
    **params,
) -> Method:
    """Эмбеддер — подделка при `fake_backends`, иначе настоящий с кэшем в `<cache_dir>/embeddings`.

    `max_length`, `batch_size`, `device` — параметры эмбеддера; остальное уходит в `EncoderLR`.
    """
    if settings.fake_backends:
        embedder = FakeEmbedder()
    else:
        given = {"max_length": max_length, "batch_size": batch_size, "device": device}
        embedder = Embedder(
            settings.embedder_path,
            settings.cache_dir / "embeddings",
            **{k: v for k, v in given.items() if v is not None},
        )
    return EncoderLR(embedder, **params)


_METHODS: dict[str, Callable[..., Method]] = {
    "all_cb": AllCB,
    "keywords": Keywords,
    "tfidf_lr": TfidfLR,
    "encoder_lr": _encoder_lr,
}


class UnknownMethodError(KeyError):
    """Имени метода нет в реестре."""

    def __str__(self) -> str:  # KeyError по умолчанию печатает repr
        return str(self.args[0])


def known() -> list[str]:
    return sorted(_METHODS)


def build(spec: dict, settings: Settings) -> Method:
    """Новый экземпляр метода `spec["method"]` с параметрами из остальных ключей `spec`."""
    name = spec.get("method")
    if name not in _METHODS:
        raise UnknownMethodError(f"неизвестный метод {name!r}; известные: {', '.join(known())}")
    params = {k: v for k, v in spec.items() if k != "method"}
    return _METHODS[name](settings=settings, **params)


@contextmanager
def override(name: str, cls: Callable[..., Method]) -> Iterator[None]:
    """Временно зарегистрировать фабрику `cls` под именем `name` (для тестов)."""
    missing = object()
    previous = _METHODS.get(name, missing)
    _METHODS[name] = cls
    try:
        yield
    finally:
        if previous is missing:
            del _METHODS[name]
        else:
            _METHODS[name] = previous
