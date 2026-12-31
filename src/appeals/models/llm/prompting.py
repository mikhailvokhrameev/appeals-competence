"""LLM zero-shot / few-shot: один вопрос «да/нет» на обращение по замороженному промпту."""

from __future__ import annotations

import hashlib
import json
import re
from time import perf_counter
from pathlib import Path

import numpy as np
import pandas as pd

from appeals.models.base import CostLog
from appeals.models.embeddings import Backend, _normalise
from appeals.models.llm import client as llm_client
from appeals.models.llm.client import LLMReply, reply_vote, vote_share

USER_MARKER = "<!-- user -->"
MAX_RUNS = llm_client.VOTES
VOTE_TEMPERATURE = llm_client.VOTE_TEMPERATURE
_ANSWER = {1: "да", 0: "нет"}
_BLANK_RUN = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)+")
# Версия сборки сообщений в коде (блок примеров, сжатие пустых строк шаблона); не входит в prompt_sha,
# поэтому — во frozen: изменили сборку — увеличить, и отложенная выборка откажет до нового dev.
RENDER_VERSION = 2


def _cut(text: str, max_chars: int | None) -> str:
    return text if max_chars is None else text[:max_chars]


class LLMPrompt:
    """Оценка P(ЦБ) одним промптом; few-shot — `k_shot` примеров из обучающих текстов.

    Файл промпта делится строкой `<!-- user -->`: до неё — system-сообщение (в `{examples}`
    подставляются примеры, при `k_shot=0` — пусто), после — user-сообщение (в `{text}` — текст
    обращения). Подстановка — `str.replace`: в текстах бывают фигурные скобки.

    Исследовательский запуск требует явного scoring_mode после preflight.
    Голосование использует все запланированные ответы; неполный набор — NaN.
    Нарушение контракта logprobs — NaN без переключения способа скоринга.
    seconds — измеренное время, historical_seconds — прежние затраты из кэша.
    """

    name = "llm_prompt"

    def __init__(
        self,
        client,
        prompt_path: str | Path,
        k_shot: int = 0,
        n_runs: int = 3,
        temperature: float | None = None,
        max_chars: int | None = None,
        seed: int = 20261022,
        votes_only: bool = False,
        scoring_mode: str | None = None,
        max_tokens: int = llm_client.MAX_OUTPUT_TOKENS,
        example_selection: str | None = None,
        *,
        embedder: Backend | None = None,
    ) -> None:
        if example_selection not in (None, "random", "nearest"):
            raise ValueError("example_selection must be random or nearest")
        if example_selection and (k_shot != 4 or max_chars is not None):
            raise ValueError("example_selection requires k_shot=4 and full texts")
        if (example_selection == "nearest") != (embedder is not None):
            raise ValueError("nearest requires an embedder")
        if scoring_mode not in (None, "label_logprobs", "votes"):
            raise ValueError("scoring_mode must be label_logprobs or votes")
        if scoring_mode is None and not isinstance(client, llm_client.FakeLLM):
            raise ValueError("scoring_mode is required after preflight")
        if votes_only and scoring_mode not in (None, "votes"):
            raise ValueError("votes_only conflicts with scoring_mode")
        if scoring_mode == "label_logprobs" and not isinstance(client, llm_client.FakeLLM):
            from appeals.models.llm.preflight import check_label_scoring
            if not check_label_scoring(client, {"labels": ["да", "нет"]})["eligible_logprobs"]:
                raise ValueError("label_logprobs contract is unavailable; run check-llm")
        if not 1 <= n_runs <= MAX_RUNS:
            raise ValueError(f"n_runs должно быть от 1 до {MAX_RUNS}, получено {n_runs}")
        if k_shot < 0:
            raise ValueError(f"k_shot не может быть отрицательным, получено {k_shot}")
        if scoring_mode == "votes" or votes_only or (scoring_mode is None and not client.logprobs):
            if (n_runs != MAX_RUNS or temperature not in (None, VOTE_TEMPERATURE)
                    or max_tokens != llm_client.MAX_OUTPUT_TOKENS):
                raise ValueError("голосование требует 3 запросов при температуре 0.7 и лимите 64 токена")
        if temperature is None:
            temperature = 0.0 if n_runs == 1 else VOTE_TEMPERATURE
        elif n_runs > 1 and temperature <= 0:
            raise ValueError("при n_runs > 1 нужна температура > 0, иначе прогоны совпадают")
        self.client = client
        self.cost = CostLog()
        self.vote_failures: dict[str, int] = {}
        self.prompt_path = Path(prompt_path)
        raw = self.prompt_path.read_bytes()
        self._prompt_sha = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8")
        if text.count(USER_MARKER) != 1:
            raise ValueError(f"в промпте {self.prompt_path.name} должна быть ровно одна строка {USER_MARKER}")
        system, user = text.split(USER_MARKER)
        self._system, self._user = system.strip(), user.strip()
        if example_selection and (self._system.count("{examples}") != 1
                                  or self._user.count("{text}") != 1):
            raise ValueError("example_selection requires one examples slot and one text slot")
        self.example_selection = example_selection
        self.embedder = embedder
        self._pool: list[tuple[str, int]] = []
        self._class_indices: list[np.ndarray] = []
        self._vectors: np.ndarray | None = None
        self._pool_sha: str | None = None
        self.k_shot = k_shot
        self.n_runs = n_runs
        self.temperature = float(temperature)
        self.max_chars = max_chars
        self.seed = seed
        self.max_tokens = max_tokens
        self.stage_counts = {"n": 0, "logprob_missing": 0}
        self.examples: list[tuple[str, int]] = []
        self._scoring: str | None = ("logprobs" if scoring_mode == "label_logprobs" else scoring_mode) or ("votes" if votes_only else None)
        self._probe_status: int | None = None

    @property
    def examples_texts(self) -> list[str]:
        return [text for text, _ in self.examples]

    def fit(self, texts: list[str], labels: np.ndarray, meta: pd.DataFrame | None) -> LLMPrompt:
        """Подготовить кандидатов для каждого запроса или фиксированный набор прежнего профиля."""
        if self.example_selection:
            self._pool = []
            self._pool_sha = None
            self._class_indices = []
            self._vectors = None
        if self.k_shot == 0:
            self.examples = []
            return self
        labels = np.asarray(labels)
        if self.example_selection and (labels.shape != (len(texts),) or not np.isin(labels, (0, 1)).all()):
            raise ValueError("example_selection requires aligned binary labels")
        labels = labels.astype(int)
        class_examples = [
            (cls, np.flatnonzero(labels == cls), need)
            for cls, need in ((1, (self.k_shot + 1) // 2), (0, self.k_shot // 2))
        ]
        for cls, indices, need in class_examples:
            if len(indices) < need:
                raise ValueError(
                    f"k_shot={self.k_shot} requires {need} examples of class {cls}, found {len(indices)}"
                )
        if self.example_selection:
            if meta is None or "id" not in meta or len(meta) != len(texts) or meta["id"].isna().any():
                raise ValueError("example_selection requires training IDs")
            ids = meta["id"].astype(str).tolist()
            if len(set(ids)) != len(ids):
                raise ValueError("example_selection requires unique training IDs")
            order = sorted(range(len(ids)), key=ids.__getitem__)
            pool = [(texts[i], int(labels[i])) for i in order]
            vectors = self._encode([text for text, _ in pool]) if self.embedder is not None else None
            self._pool = pool
            self._class_indices = [np.flatnonzero(labels[order] == cls) for cls in (1, 0)]
            self._vectors = vectors
            payload = json.dumps([(ids[i], texts[i], int(labels[i])) for i in order], ensure_ascii=False)
            self._pool_sha = hashlib.sha256(payload.encode()).hexdigest()
            return self
        rng = np.random.default_rng(self.seed)
        picked: list[int] = []
        for _, indices, need in class_examples:
            picked.extend(rng.choice(indices, size=need, replace=False).tolist())
        picked = [picked[i] for i in rng.permutation(len(picked))]  # классы вперемешку
        self.examples = [(texts[i], int(labels[i])) for i in picked]
        return self

    def _encode(self, texts: list[str]) -> np.ndarray:
        assert self.embedder is not None
        vectors = np.asarray(self.embedder.encode(texts))
        if vectors.ndim != 2 or vectors.shape[0] != len(texts) or not np.isfinite(vectors).all():
            raise ValueError("invalid few-shot embeddings")
        return _normalise(vectors)

    def _select_examples(self, text: str) -> list[tuple[str, int]]:
        if not self._pool:
            raise ValueError("fit is required before selecting examples")
        start = perf_counter()
        if self._vectors is None:
            query_seed = int.from_bytes(hashlib.sha256(text.encode()).digest(), "big")
            rng = np.random.default_rng([self.seed, query_seed])
            picked = [rng.choice(indices, size=2, replace=False) for indices in self._class_indices]
        else:
            before = getattr(self.embedder, "charged_seconds", 0.0)
            query = self._encode([text])[0]
            self.cost.seconds += getattr(self.embedder, "charged_seconds", 0.0) - before
            start = perf_counter()
            similarity = self._vectors @ query
            picked = [indices[np.argsort(-similarity[indices], kind="stable")[:2]]
                      for indices in self._class_indices]
        # Both policies render the same class slots and use ascending IDs within each class.
        examples = [self._pool[i] for pair in zip(*(sorted(indices) for indices in picked), strict=True)
                    for i in pair]
        self.cost.seconds += perf_counter() - start
        return examples

    def selected_examples(self, text: str) -> list[tuple[str, int]]:
        return self._select_examples(text) if self.example_selection else self.examples

    def _messages(self, text: str) -> list[dict]:
        messages = self.render_messages(text, self.selected_examples(text))
        if self.example_selection:
            from appeals.experiments.budget import validate_request_size
            validate_request_size(messages, self.max_tokens, required=True)
        return messages

    def render_messages(self, text: str, examples: list[tuple[str, int]]) -> list[dict]:
        """Render explicit examples for size planning or for scoring."""
        block = ""
        if examples:
            shots = [f"Обращение:\n{_cut(t, self.max_chars)}\nОтвет: {_ANSWER[y]}" for t, y in examples]
            block = "Примеры с правильными ответами:\n\n" + "\n\n".join(shots)
        # без примеров на месте {examples} не остаётся лишних пустых строк; сжимается только шаблон,
        # пустые строки внутри текстов примеров не трогаются
        template = self._system if block else self._system.replace("{examples}", "")
        system = _BLANK_RUN.sub("\n\n", template).replace("{examples}", block)
        user = self._user.replace("{text}", _cut(text, self.max_chars))
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _scoring_mode(self) -> str:
        if self._scoring is None:
            use_logprobs = self.client.supports_logprobs()
            self._probe_status = getattr(self.client, 'logprobs_probe_status', None)
            self._scoring = "logprobs" if use_logprobs else "votes"
        return self._scoring

    def _charge(self, reply: LLMReply) -> None:
        self.cost.llm_calls += 1
        self.cost.tokens_in += reply.tokens_in
        self.cost.tokens_out += reply.tokens_out
        self.cost.calls_with_prompt_tokens += int(reply.prompt_tokens is not None)
        self.cost.calls_with_completion_tokens += int(reply.completion_tokens is not None)
        self.cost.seconds += 0.0 if reply.cached else reply.seconds
        self.cost.historical_seconds += reply.seconds if reply.cached else 0.0
        self.cost.network_attempts += reply.network_attempts
        self.cost.cache_hits += int(reply.cached)
        self.cost.retry_wait_seconds += reply.retry_wait_seconds
        self.cost.failures += int(reply.failed)

    def _complete(self, messages, **kwargs) -> LLMReply:
        try:
            reply = self.client.complete(messages, **kwargs)
        except Exception as exc:
            accounting = getattr(exc, "llm_reply", None)
            if accounting is not None:
                self._charge(accounting)
            raise
        self._charge(reply)
        return reply

    def _score(self, text: str, scoring: str) -> float:
        self.stage_counts["n"] += 1
        if scoring == "logprobs":
            messages = self._messages(text)
            reply = self._complete(
                messages, temperature=self.temperature, logprobs=True, max_tokens=self.max_tokens
            )
            if reply.failed:
                return float("nan")
            if reply.p_yes is not None:
                return float(reply.p_yes)
            self.stage_counts["logprob_missing"] += 1
            return float("nan")
        votes = self.votes(text)
        share = vote_share(votes)
        return share if share is not None else float("nan")

    def votes(self, text: str) -> list[int]:
        """Полный набор `n_runs` голосов; при любом отказе возвращается пустой список."""
        messages = self._messages(text)
        votes = []
        for run in range(self.n_runs):
            reply = self._complete(
                messages, temperature=self.temperature, run=run, logprobs=False, max_tokens=self.max_tokens
            )
            answer, reason = reply_vote(reply)
            if reason:
                self.vote_failures[reason] = self.vote_failures.get(reason, 0) + 1
            if answer is not None:
                votes.append(answer)
        return votes if len(votes) == self.n_runs else []

    def score(self, text: str) -> float:
        """Оценка одного обращения способом из `frozen_state()["scoring"]`; `NaN` — отказ."""
        return self._score(text, self._scoring_mode())

    def predict_proba(self, texts: list[str], meta: pd.DataFrame | None) -> np.ndarray:
        return np.array([self.score(t) for t in texts], dtype=float)

    def frozen_state(self) -> dict:
        examples_sha = None
        if self.examples:
            payload = json.dumps(self.examples, ensure_ascii=False)
            examples_sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        selection = {}
        if self.example_selection:
            selection = {"example_selection": self.example_selection, "selection_seed": self.seed,
                         "example_pool_sha": self._pool_sha}
        return {
            **selection,
            "prompt_sha": self._prompt_sha,
            "k_shot": self.k_shot,
            "examples_sha": examples_sha,
            "n_runs": self.n_runs,
            "scoring": self._scoring_mode(),
            "max_tokens": self.max_tokens,
            "render_version": RENDER_VERSION,
            "parse_version": llm_client.PARSE_VERSION,
            "logprobs_probe_status": self._probe_status,
        }
