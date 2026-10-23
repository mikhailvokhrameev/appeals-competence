"""Реестр методов: спецификация `{"method": имя, **параметры}` -> экземпляр метода."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

from appeals.config import Settings
from appeals.models.base import Method
from appeals.models.embeddings import Embedder, FakeEmbedder
from appeals.models.encoder import EncoderLR
from appeals.models.hybrid import Hybrid
from appeals.models.keywords import REPO_ROOT, Keywords
from appeals.models.llm.cascade import Cascade
from appeals.models.llm.client import FakeLLM, LLMClient
from appeals.models.llm.prompting import LLMPrompt
from appeals.models.tfidf import TfidfLR
from appeals.models.trivial import AllCB

# Значение — фабрика `(settings=..., **параметры) -> Method`; класс, конструктор которого
# принимает `settings=None`, сам является фабрикой.

DEFAULT_PROMPT = "experiments/prompts/classify_v1.md"
DEFAULT_VERIFY_PROMPT = "experiments/prompts/verify_v1.md"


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


def _llm_client(settings: Settings):
    """Заглушка при `fake_backends`, иначе клиент с кэшем ответов в `<cache_dir>/llm/cache.sqlite`."""
    if settings.fake_backends:
        return FakeLLM()
    return LLMClient(settings, settings.cache_dir / "llm" / "cache.sqlite")


def _llm_prompt(name: str, settings: Settings, prompt: str, k_shot: int, **params) -> Method:
    method = LLMPrompt(_llm_client(settings), REPO_ROOT / prompt, k_shot=k_shot, **params)
    method.name = name
    return method


def _llm_zero(settings: Settings, prompt: str = DEFAULT_PROMPT, k_shot: int = 0, **params) -> Method:
    """`prompt` — путь от корня репозитория; примеров нет."""
    if k_shot != 0:
        raise ValueError(f"llm_zero: k_shot должно быть 0, получено {k_shot} (для примеров — llm_few)")
    return _llm_prompt("llm_zero", settings, prompt, 0, **params)


def _llm_few(settings: Settings, prompt: str = DEFAULT_PROMPT, k_shot: int | None = None, **params) -> Method:
    """`prompt` — путь от корня репозитория; `k_shot` ≥ 1 обязателен."""
    if k_shot is None or k_shot < 1:
        raise ValueError(f"llm_few: нужен k_shot ≥ 1, получено {k_shot}")
    return _llm_prompt("llm_few", settings, prompt, k_shot, **params)


def _cascade(
    settings: Settings, prompt: str = DEFAULT_PROMPT, verify_prompt: str = DEFAULT_VERIFY_PROMPT, **params
) -> Method:
    """`prompt` и `verify_prompt` — пути от корня репозитория; один клиент на оба этапа."""
    return Cascade(_llm_client(settings), REPO_ROOT / prompt, REPO_ROOT / verify_prompt, **params)


def _hybrid(settings: Settings, cheap: dict, llm: dict, band: list[float] | None = None, **params) -> Method:
    """`cheap` и `llm` — вложенные спецификации методов реестра; `band` — [lo, hi].

    Кандидаты `bands` разворачивает харнесс на dev (`run_dev`), сюда приходит одна выбранная полоса.
    """
    if "bands" in params:
        raise ValueError("hybrid: `bands` разворачивает харнесс (run_dev), в метод передаётся одна полоса `band`")
    if params:
        raise ValueError(f"hybrid: неизвестные параметры {', '.join(sorted(params))}")
    if band is None:
        raise ValueError("hybrid: нужна полоса `band` = [lo, hi] (или кандидаты `bands` в конфиге)")
    return Hybrid(build(cheap, settings), build(llm, settings), band)


_METHODS: dict[str, Callable[..., Method]] = {
    "all_cb": AllCB,
    "keywords": Keywords,
    "tfidf_lr": TfidfLR,
    "encoder_lr": _encoder_lr,
    "llm_zero": _llm_zero,
    "llm_few": _llm_few,
    "cascade": _cascade,
    "hybrid": _hybrid,
}


LLM_METHODS = frozenset({"llm_zero", "llm_few", "cascade"})


def uses_llm(spec: dict) -> bool:
    """Вызывает ли метод LLM (сам или во вложенной спецификации, как `hybrid.llm`)."""
    if spec.get("method") in LLM_METHODS:
        return True
    return any(isinstance(v, dict) and uses_llm(v) for v in spec.values())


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
