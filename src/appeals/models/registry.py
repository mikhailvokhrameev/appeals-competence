"""Реестр методов: спецификация `{"method": имя, **параметры}` -> экземпляр метода."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from contextlib import contextmanager

from appeals.config import Settings
from appeals.experiments.execution import planned
from appeals.models.base import Method
from appeals.models.embeddings import Embedder, FakeEmbedder
from appeals.models.encoder import EncoderLR
from appeals.models.hybrid import Hybrid
from appeals.models.onejev import synthetic_onejev
from appeals.models.llm.cascade import Cascade
from appeals.models.llm.client import FakeLLM, LLMClient
from appeals.models.llm.prompting import LLMPrompt
from appeals.models.tfidf import TfidfLR
from appeals.models.trivial import AllCB

REPO_ROOT = Path(__file__).resolve().parents[3]

# Значение — фабрика `(settings=..., **параметры) -> Method`; класс, конструктор которого
# принимает `settings=None`, сам является фабрикой.

DEFAULT_PROMPT = "experiments/prompts/classify_v1.md"
DEFAULT_VERIFY_PROMPT = "experiments/prompts/verify_v1.md"


def _embedder(settings: Settings, *, artifact=None, **options) -> Embedder | FakeEmbedder:
    if settings.fake_backends:
        if artifact not in (None, "fake"):
            raise ValueError("embedder_artifact mismatch")
        return FakeEmbedder()
    if artifact is not None:
        from appeals.experiments.protocol import embedder_fingerprint
        if artifact != embedder_fingerprint(Path(settings.embedder_path)):
            raise ValueError("embedder_artifact fingerprint mismatch; repeat dev")
    return Embedder(settings.embedder_path, settings.cache_dir / "embeddings",
                    **{k: v for k, v in options.items() if v is not None})


def _encoder_lr(
    settings: Settings,
    max_length: int | None = None,
    batch_size: int | None = None,
    device: str | None = None,
    **params,
) -> Method:
    embedder = _embedder(settings, artifact=params.pop("embedder_artifact", None),
                         max_length=max_length, batch_size=batch_size, device=device)
    return EncoderLR(embedder, **params)


def _llm_client(settings: Settings):
    """Заглушка при `fake_backends`, иначе клиент с кэшем ответов в `<cache_dir>/llm/cache.sqlite`."""
    if settings.fake_backends:
        return FakeLLM()
    cache = settings.cache_dir / "llm" / "cache.sqlite"
    if settings.protected_nested:
        from appeals.experiments.nested_transport import NestedLLMClient

        return NestedLLMClient(settings, cache)
    return LLMClient(settings, cache)


def _llm_prompt(name: str, settings: Settings, prompt: str, k_shot: int, **params) -> Method:
    import hashlib
    from appeals.models.llm import client as client_module
    from appeals.models.llm.prompting import RENDER_VERSION
    import inspect
    checks = {
        "prompt_sha": hashlib.sha256((REPO_ROOT / prompt).read_bytes()).hexdigest(),
        "parser_version": hashlib.sha256(Path(inspect.getfile(client_module)).read_bytes()).hexdigest(),
        "render_version": RENDER_VERSION,
        "selection_policy": "seeded_equal_classes_without_replacement_train_only",
    }
    for field, expected in checks.items():
        if field in params and params.pop(field) != expected:
            raise ValueError(f"{field}: declared contract does not match implementation")
    if "scoring" in params:
        scoring = params.pop("scoring")
        if "scoring_mode" in params and params["scoring_mode"] != scoring:
            raise ValueError("scoring conflicts with scoring_mode")
        params["scoring_mode"] = scoring
    artifact = params.pop("embedder_artifact", None)
    if artifact is not None and params.get("example_selection") != "nearest":
        raise ValueError("embedder_artifact requires nearest example selection")
    embedder = (
        _embedder(settings, artifact=artifact, device="cuda:0" if settings.protected_nested else None)
        if params.get("example_selection") == "nearest" else None
    )
    method = LLMPrompt(_llm_client(settings), REPO_ROOT / prompt, k_shot=k_shot,
                       embedder=embedder, **params)
    method.name = name
    return method


def _llm_zero(settings: Settings, prompt: str = DEFAULT_PROMPT, k_shot: int = 0, **params) -> Method:
    """`prompt` — путь от корня репозитория; примеров нет."""
    if k_shot != 0:
        raise ValueError(f"llm_zero: k_shot должно быть 0, получено {k_shot} (для примеров — llm_few)")
    return _llm_prompt("llm_zero", settings, prompt, 0, **params)


def _llm_verify(settings: Settings, prompt: str = DEFAULT_VERIFY_PROMPT, k_shot: int = 0, **params) -> Method:
    if k_shot != 0:
        raise ValueError("verification control does not use examples")
    return _llm_prompt("llm_verify", settings, prompt, 0, **params)


def _llm_few(settings: Settings, prompt: str = DEFAULT_PROMPT, k_shot: int | None = None, **params) -> Method:
    """`prompt` — путь от корня репозитория; `k_shot` ≥ 1 обязателен."""
    if k_shot is None or k_shot < 1:
        raise ValueError(f"llm_few: нужен k_shot ≥ 1, получено {k_shot}")
    return _llm_prompt("llm_few", settings, prompt, k_shot, **params)


def _cascade(
    settings: Settings, prompt: str = DEFAULT_PROMPT, verify_prompt: str = DEFAULT_VERIFY_PROMPT, **params
) -> Method:
    """`prompt` и `verify_prompt` — пути от корня репозитория; один клиент на оба этапа."""
    if "first_stage_spec" in params or "second_stage_spec" in params:
        if set(params) != {"first_stage_spec", "second_stage_spec"}:
            raise ValueError("cascade requires exactly both component specifications")
        first, second = params["first_stage_spec"], params["second_stage_spec"]
        if not isinstance(first, dict) or not isinstance(second, dict):
            raise ValueError("cascade requires component specifications")
        if (first.get("method") not in {"llm_zero", "llm_few"}
                or first.get("scoring", first.get("scoring_mode")) != "votes"
                or (REPO_ROOT / first.get("prompt", DEFAULT_PROMPT)).resolve() != (REPO_ROOT / prompt).resolve()):
            raise ValueError("cascade first stage requires classification-prompt votes")
        second_default = DEFAULT_VERIFY_PROMPT if second.get("method") == "llm_verify" else DEFAULT_PROMPT
        if (second.get("method") not in {"llm_zero", "llm_verify"}
                or second.get("k_shot", 0) != 0
                or second.get("scoring", second.get("scoring_mode")) not in {"votes", "label_logprobs"}
                or (REPO_ROOT / second.get("prompt", second_default)).resolve() != (REPO_ROOT / verify_prompt).resolve()):
            raise ValueError("cascade second stage requires the declared verification prompt and scoring mode")
        method = Hybrid(planned("0", "build", 0, build, first, settings),
                        planned("1", "build", 0, build, second, settings),
                        cheap_factory=lambda: build(first, settings), llm_factory=lambda: build(second, settings))
        method.name = "cascade"
        return method
    return Cascade(_llm_client(settings), REPO_ROOT / prompt, REPO_ROOT / verify_prompt, **params)


def _hybrid(settings: Settings, cheap: dict, llm: dict, n_splits: int = 3,
            seed: int = 20261022, beta: float = .5) -> Method:
    if cheap.get("method") != "encoder_lr" or llm.get("method") != "llm_few":
        raise ValueError("hybrid requires encoder_lr and llm_few")
    return Hybrid(planned("0", "build", 0, build, cheap, settings),
                  planned("1", "build", 0, build, llm, settings), n_splits=n_splits,
                  seed=seed, beta=beta, cheap_factory=lambda: build(cheap, settings),
                  llm_factory=lambda: build(llm, settings))


_METHODS: dict[str, Callable[..., Method]] = {
    "onejev": synthetic_onejev,
    "all_cb": AllCB,
    "tfidf_lr": TfidfLR,
    "encoder_lr": _encoder_lr,
    "llm_zero": _llm_zero,
    "llm_verify": _llm_verify,
    "llm_few": _llm_few,
    "cascade": _cascade,
    "hybrid": _hybrid,
}


LLM_METHODS = frozenset({"llm_zero", "llm_few", "llm_verify", "cascade"})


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


def resolve_spec(spec: dict) -> dict:
    """Materialize explicit constructor defaults, including values equal to defaults."""
    import inspect
    from copy import deepcopy

    resolved = deepcopy(spec)
    if "scoring" in resolved:
        resolved.setdefault("scoring_mode", resolved["scoring"])
    factory = _METHODS.get(spec.get("method"))
    if factory is None:
        raise UnknownMethodError("неизвестный метод")
    wrapped = {"encoder_lr": EncoderLR, "llm_zero": LLMPrompt, "llm_few": LLMPrompt, "llm_verify": LLMPrompt,
               "cascade": Cascade}.get(spec.get("method"))
    if spec.get("method") == "cascade" and "first_stage_spec" in spec:
        wrapped = None
    if wrapped:
        for name, parameter in inspect.signature(wrapped).parameters.items():
            if name not in {"settings", "embedder", "example_selection"} and parameter.default is not inspect.Parameter.empty:
                resolved.setdefault(name, deepcopy(parameter.default))
    if spec.get("method") in {"llm_zero", "llm_few", "llm_verify", "cascade"} and "first_stage_spec" not in spec and resolved.get("temperature") is None:
        resolved["temperature"] = 0.0 if resolved.get("n_runs", 1) == 1 else 0.7
    for name, parameter in inspect.signature(factory).parameters.items():
        if name != "settings" and parameter.default is not inspect.Parameter.empty:
            resolved.setdefault(name, deepcopy(parameter.default))
    for key, value in list(resolved.items()):
        if isinstance(value, dict) and "method" in value:
            resolved[key] = resolve_spec(value)
    if spec.get('method') in {'llm_zero', 'llm_few', 'llm_verify'}:
        import hashlib
        import inspect
        from appeals.models.llm import client as client_module
        from appeals.models.llm.prompting import RENDER_VERSION
        resolved.setdefault('prompt_sha', hashlib.sha256((REPO_ROOT / resolved['prompt']).read_bytes()).hexdigest())
        resolved.setdefault('parser_version', hashlib.sha256(Path(inspect.getfile(client_module)).read_bytes()).hexdigest())
        resolved.setdefault('render_version', RENDER_VERSION)
    return resolved
