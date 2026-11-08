"""LLM zero-shot / few-shot: один вопрос «да/нет» на обращение по замороженному промпту."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from appeals.models.base import CostLog
from appeals.models.llm import client as llm_client
from appeals.models.llm.client import DEFAULT_MAX_TOKENS, LLMReply, parse_yes_no

USER_MARKER = "<!-- user -->"
MAX_RUNS = 3
VOTE_TEMPERATURE = 0.7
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

    Оценка: при поддержке logprobs и одном прогоне — P(да) первого токена; иначе `n_runs` прогонов
    (при нескольких — с температурой > 0) и доля ответов «да» среди разобранных. Нет ни одного
    разобранного ответа — `NaN` (отказ). `votes_only=True` — всегда голоса, без пробы logprobs.
    `max_tokens` — предел длины ответа (в запросе, ключе кэша и frozen). `stage_counts`: `n` — оценённых
    обращений, `logprob_missing` — в режиме logprobs среди вероятных токенов не было ни «да», ни «нет»
    (оценка — разобранный ответ, 0 или 1).
    Стоимость списывается за каждый ответ, включая попадания в кэш (токены и исходное время из
    кэша), `failures` — за каждый упавший вызов.
    """

    name = "llm_prompt"

    def __init__(
        self,
        client,
        prompt_path: str | Path,
        k_shot: int = 0,
        n_runs: int = 1,
        temperature: float | None = None,
        max_chars: int | None = None,
        seed: int = 20261022,
        votes_only: bool = False,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        if not 1 <= n_runs <= MAX_RUNS:
            raise ValueError(f"n_runs должно быть от 1 до {MAX_RUNS}, получено {n_runs}")
        if k_shot < 0:
            raise ValueError(f"k_shot не может быть отрицательным, получено {k_shot}")
        if temperature is None:
            temperature = 0.0 if n_runs == 1 else VOTE_TEMPERATURE
        elif n_runs > 1 and temperature <= 0:
            raise ValueError("при n_runs > 1 нужна температура > 0, иначе прогоны совпадают")
        self.client = client
        self.cost = CostLog()
        self.prompt_path = Path(prompt_path)
        raw = self.prompt_path.read_bytes()
        self._prompt_sha = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8")
        if text.count(USER_MARKER) != 1:
            raise ValueError(f"в промпте {self.prompt_path.name} должна быть ровно одна строка {USER_MARKER}")
        system, user = text.split(USER_MARKER)
        self._system, self._user = system.strip(), user.strip()
        self.k_shot = k_shot
        self.n_runs = n_runs
        self.temperature = float(temperature)
        self.max_chars = max_chars
        self.seed = seed
        self.max_tokens = max_tokens
        self.stage_counts = {"n": 0, "logprob_missing": 0}
        self.examples: list[tuple[str, int]] = []
        self._scoring: str | None = "votes" if votes_only else None
        self._probe_status: int | None = None

    @property
    def examples_texts(self) -> list[str]:
        return [text for text, _ in self.examples]

    def fit(self, texts: list[str], labels: np.ndarray, meta: pd.DataFrame) -> LLMPrompt:
        """Выбрать `k_shot` примеров поровну по классам (нечётное — лишний «ЦБ»); больше ничего."""
        self.examples = []
        if self.k_shot == 0:
            return self
        labels = np.asarray(labels).astype(int)
        rng = np.random.default_rng(self.seed)
        picked: list[int] = []
        for cls, need in ((1, (self.k_shot + 1) // 2), (0, self.k_shot // 2)):
            idx = np.flatnonzero(labels == cls)
            picked.extend(rng.choice(idx, size=min(need, len(idx)), replace=False).tolist())
        picked = [picked[i] for i in rng.permutation(len(picked))]  # классы вперемешку
        self.examples = [(texts[i], int(labels[i])) for i in picked]
        return self

    def _messages(self, text: str) -> list[dict]:
        block = ""
        if self.examples:
            shots = [f"Обращение:\n{_cut(t, self.max_chars)}\nОтвет: {_ANSWER[y]}" for t, y in self.examples]
            block = "Примеры с правильными ответами:\n\n" + "\n\n".join(shots)
        # без примеров на месте {examples} не остаётся лишних пустых строк; сжимается только шаблон,
        # пустые строки внутри текстов примеров не трогаются
        template = self._system if block else self._system.replace("{examples}", "")
        system = _BLANK_RUN.sub("\n\n", template).replace("{examples}", block)
        user = self._user.replace("{text}", _cut(text, self.max_chars))
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _scoring_mode(self) -> str:
        if self._scoring is None:
            use_logprobs = self.n_runs == 1 and self.client.supports_logprobs()
            if self.n_runs == 1:
                self._probe_status = getattr(self.client, 'logprobs_probe_status', None)
            self._scoring = "logprobs" if use_logprobs else "votes"
        return self._scoring

    def _charge(self, reply: LLMReply) -> None:
        self.cost.llm_calls += 1
        self.cost.tokens_in += reply.tokens_in
        self.cost.tokens_out += reply.tokens_out
        self.cost.seconds += reply.seconds
        self.cost.failures += int(reply.failed)

    def _score(self, text: str, scoring: str) -> float:
        self.stage_counts["n"] += 1
        if scoring == "logprobs":
            messages = self._messages(text)
            reply = self.client.complete(
                messages, temperature=self.temperature, logprobs=True, max_tokens=self.max_tokens
            )
            self._charge(reply)
            if reply.failed:
                return float("nan")
            if reply.p_yes is not None:
                return float(reply.p_yes)
            self.stage_counts["logprob_missing"] += 1
            answer = parse_yes_no(reply.text)  # «да/нет» нет среди top_logprobs — берём сам ответ
            return float("nan") if answer is None else float(answer)
        votes = self.votes(text)
        return float(np.mean(votes)) if votes else float("nan")

    def votes(self, text: str) -> list[int]:
        """Разобранные ответы `n_runs` прогонов (1 — «да», 0 — «нет»); упавшие и неразборчивые пропущены."""
        messages = self._messages(text)
        votes = []
        for run in range(self.n_runs):
            reply = self.client.complete(
                messages, temperature=self.temperature, run=run, logprobs=False, max_tokens=self.max_tokens
            )
            self._charge(reply)
            answer = None if reply.failed else parse_yes_no(reply.text)
            if answer is not None:
                votes.append(answer)
        return votes

    def score(self, text: str) -> float:
        """Оценка одного обращения способом из `frozen_state()["scoring"]`; `NaN` — отказ."""
        return self._score(text, self._scoring_mode())

    def predict_proba(self, texts: list[str], meta: pd.DataFrame) -> np.ndarray:
        return np.array([self.score(t) for t in texts], dtype=float)

    def frozen_state(self) -> dict:
        examples_sha = None
        if self.examples:
            payload = json.dumps(self.examples, ensure_ascii=False)
            examples_sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return {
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
