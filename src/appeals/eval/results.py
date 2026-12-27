"""Запись агрегатов прогона (`metrics.json`, `manifest.json`) с проверкой на утечку сырых данных.

В `experiments/results/` попадают только агрегаты: перед записью `check_no_raw` ищет в
payload любой ID набора (как целый токен или целое число) и любой фрагмент текста обращения длиной
`WINDOW` символов. Поштучные оценки сюда не пишутся — они хранятся вне git (`<APPEALS_DATA_DIR>/runs`).
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

WINDOW = 30
_TOKEN = re.compile(r"[^\W_]+")  # буквы и цифры; границы ID — всё остальное


class RawLeakError(ValueError):
    """В результатах есть ID или фрагмент текста обращения."""


@dataclass(frozen=True)
class RawDataIndex:
    """Приватные строки для проверки публикации, отделённые от данных обучения."""

    ids: tuple[str, ...] = field(repr=False)
    texts: tuple[str, ...] = field(repr=False)

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> RawDataIndex:
        return cls(tuple(df["id"].astype(str)), tuple(df["text"].astype(str)))


def _strings(obj) -> list[str]:
    """Все строки (ключи и значения) вложенной структуры."""
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for k, v in obj.items() for s in (*_strings(k), *_strings(v))]
    if isinstance(obj, (list, tuple, set)):
        return [s for item in obj for s in _strings(item)]
    return []


def _ints(obj) -> set[int]:
    """Все целые значения вложенной структуры (bool и float не считаются)."""
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        obj = obj.item()
    if isinstance(obj, int) and not isinstance(obj, bool):
        return {obj}
    if isinstance(obj, dict):
        return {i for v in obj.values() for i in _ints(v)}
    if isinstance(obj, (list, tuple, set)):
        return {i for item in obj for i in _ints(item)}
    return set()


def _dumps(obj) -> str:
    return json.dumps(_clean(obj), ensure_ascii=False, indent=2, allow_nan=False, default=str)


def _clean(obj):
    """NaN/inf -> None (строгий JSON), numpy-скаляры -> Python."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def check_no_raw(payload: dict, df: pd.DataFrame | RawDataIndex) -> None:
    """`RawLeakError`, если в payload есть ID из набора или фрагмент текста длиной `WINDOW`.

    Тексты ищутся в сериализованном JSON и в самих строках payload (до экранирования). ID ищутся
    только в строках и ключах (как целый токен) и среди целых значений: цифры метрик вроде `0.750`
    не совпадают с числовым ID `750`. Короткий числовой ID ещё может совпасть с частью строки
    (например, даты в timestamp) — это ложный отказ, а не пропуск утечки. Время — O(суммарной
    длины текстов + размера payload): окна payload кладутся в множество, окна текстов ищутся в нём.
    Тексты короче `WINDOW` не проверяются. Сообщение об ошибке не содержит ID и текстов.
    """
    strings = _strings(payload)
    sources = [_dumps(payload), *strings]
    tokens = {t for s in strings for t in _TOKEN.findall(s)}
    ints = _ints(payload)
    windows = {s[i:i + WINDOW] for s in sources for i in range(len(s) - WINDOW + 1)}
    joined = "\n".join(strings)

    raw = df if isinstance(df, RawDataIndex) else RawDataIndex.from_frame(df)
    leaked_ids = 0
    for record_id in raw.ids:
        if _TOKEN.fullmatch(record_id):
            leaked_ids += record_id in tokens or (record_id.isdecimal() and int(record_id) in ints)
        else:  # ID с разделителями: ищем с границами «не буква/цифра»
            pattern = rf"(?<![^\W_]){re.escape(record_id)}(?![^\W_])"
            leaked_ids += re.search(pattern, joined) is not None
    leaked_texts = 0
    for text in raw.texts:
        leaked_texts += any(text[i:i + WINDOW] in windows for i in range(len(text) - WINDOW + 1))
    if leaked_ids or leaked_texts:
        raise RawLeakError(
            f"в результатах сырые данные: ID — {leaked_ids}, фрагменты текстов — {leaked_texts}; запись отменена"
        )


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                             cwd=Path(__file__).resolve().parent)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def git_dirty() -> bool | None:
    """Есть ли незакоммиченные изменения в отслеживаемых файлах; None, если git недоступен."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                             text=True, check=True, cwd=Path(__file__).resolve().parent)
        return bool(out.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def check_no_private(obj):
    """Fail closed before exporting runtime identities, endpoints or credentials."""
    forbidden = {'endpoint', 'base_url', 'llm_base_url', 'llm_model', 'model_path', 'api_key',
                 'llm_api_key', 'deployment_version', 'final_state', 'directory', 'host', 'model'}
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key).lower() in forbidden:
                raise RawLeakError('private runtime field in exported results')
            check_no_private(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            check_no_private(value)
    elif isinstance(obj, str) and ('://' in obj or obj.startswith('/')):
        raise RawLeakError('private address/path in exported results')


def write_results(out_dir: Path, payload: dict, df: pd.DataFrame | RawDataIndex) -> Path:
    """Записать `metrics.json` (payload без ключа `manifest`) и `manifest.json`.

    Манифест — `payload["manifest"]` (data_hash, split_fingerprint, config_hash, seed, beta,
    cost_per_item, …) плюс `git_commit`, `git_dirty` и `timestamp` (ISO, UTC). Сначала проверка `check_no_raw`
    для обоих файлов; при утечке ничего не пишется.
    """
    metrics = {k: v for k, v in payload.items() if k != "manifest"}
    manifest = {
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **payload.get("manifest", {}),
    }
    check_no_private({"metrics": metrics, "manifest": manifest})
    check_no_raw({"metrics": metrics, "manifest": manifest}, df)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(_dumps(metrics) + "\n", encoding="utf-8")
    (out_dir / "manifest.json").write_text(_dumps(manifest) + "\n", encoding="utf-8")
    return out_dir
