"""Реестр методов: спецификация `{"method": имя, **параметры}` -> экземпляр метода."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from appeals.config import Settings
from appeals.models.base import Method
from appeals.models.trivial import AllCB

# Остальные методы (keywords, tfidf_lr, encoder_lr, llm_zero, llm_few, cascade, hybrid)
# регистрируются по мере реализации.
_METHODS: dict[str, type] = {"all_cb": AllCB}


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
def override(name: str, cls: type) -> Iterator[None]:
    """Временно зарегистрировать `cls` под именем `name` (для тестов)."""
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
