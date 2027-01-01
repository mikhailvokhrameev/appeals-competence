"""Загрузка выгрузок (JSONL, XLSX), проверка полей и хэш версии данных."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from appeals.data.labels import LabelRule
from appeals.data.schema import COLUMNS, JSONL_RENAMES, REQUIRED_FIELDS, DataValidationError

_ROW = "_row"
_SOURCE = "_source"
_MAX_ROWS_SHOWN = 20


def _rows_text(entries: pd.DataFrame) -> str:
    """«файл: строки 3, 7» — по номерам строк файла."""
    parts = []
    for source, group in entries.groupby(_SOURCE, sort=False):
        rows = group[_ROW].tolist()
        shown = ", ".join(map(str, rows[:_MAX_ROWS_SHOWN])) + (", ..." if len(rows) > _MAX_ROWS_SHOWN else "")
        parts.append(f"{source}: строки {shown}")
    return "; ".join(parts)


def _is_blank(series: pd.Series) -> pd.Series:
    return series.isna() | series.astype(str).str.strip().eq("")


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key == "outcome_code" and key in result:
            raise DataValidationError("Неоднозначный код итога")
        result[key] = value
    return result


def _read_jsonl(path: Path) -> pd.DataFrame:
    rows, numbers = [], []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=_json_object)
            except json.JSONDecodeError:
                raise DataValidationError(f"{path.name}: строка {number} не является корректным JSON") from None
            if not isinstance(row, dict):
                raise DataValidationError(f"{path.name}: строка {number} не является JSON-объектом")
            rows.append(row)
            numbers.append(number)
    df = pd.DataFrame(rows).rename(columns=JSONL_RENAMES)
    df[_ROW] = numbers
    return df


def _read_xlsx(path: Path, rule: LabelRule | None) -> pd.DataFrame:
    if rule is None or not rule.columns:
        raise DataValidationError(f"{path.name}: для xlsx нужен маппинг колонок (ключ columns в правиле)")
    df = pd.read_excel(path, dtype=object)
    missing = [name for name in rule.columns if name not in df.columns]
    if missing:
        raise DataValidationError(f"{path.name}: в файле нет колонок {missing}")
    df = df[list(rule.columns)].rename(columns=rule.columns)
    df[_ROW] = range(2, len(df) + 2)  # строка 1 — заголовок
    return df


def _read_one(path: Path, rule: LabelRule | None, require_code: bool) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        df = _read_jsonl(path)
    elif suffix == ".xlsx":
        df = _read_xlsx(path, rule)
    else:
        raise DataValidationError(f"{path.name}: формат {suffix!r} не поддерживается (нужен .jsonl или .xlsx)")
    required = [f for f in REQUIRED_FIELDS if f != "outcome_code" or require_code]
    missing = [f for f in required if f not in df.columns]
    if missing:
        raise DataValidationError(f"{path.name}: нет обязательных полей {missing}")
    if "outcome_code" not in df.columns:
        df["outcome_code"] = None
    df[_SOURCE] = path.name
    return df


def _validate_banks(df: pd.DataFrame) -> pd.Series:
    def ok(v):
        return isinstance(v, bool) or v in (0, 1) and not isinstance(v, str)

    bad = ~df["banks"].map(ok).astype(bool)
    if bad.any():
        raise DataValidationError(f"Признак banks не булев: {bad.sum()} шт., {_rows_text(df[bad])}")
    return df["banks"].astype(bool)


def _finalize(df: pd.DataFrame, rule: LabelRule | None, require_code: bool) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    for name, title in (("id", "Пустой id"), ("text", "Пустой текст")):
        blank = _is_blank(df[name])
        if blank.any():
            raise DataValidationError(f"{title}: {blank.sum()} шт., {_rows_text(df[blank])}")
    df["id"] = df["id"].astype(str)
    df["text"] = df["text"].astype(str)
    dup = df["id"].duplicated(keep=False)
    if dup.any():
        repeats = df[df["id"].duplicated(keep="first")]
        raise DataValidationError(
            f"Повтор id: {dup.sum()} записей в {df.loc[dup, 'id'].nunique()} группах; "
            f"повторные вхождения: {_rows_text(repeats)}"
        )
    if require_code:
        assert rule is not None
        blank = _is_blank(df["outcome_code"])
        if blank.any():
            raise DataValidationError(f"Пропущен код итога: {blank.sum()} шт., {_rows_text(df[blank])}")
        df["label"] = rule.apply(df["outcome_code"])
        df["outcome_code"] = df["outcome_code"].astype(str)
    else:
        df["outcome_code"] = None
        df["label"] = pd.Series([pd.NA] * len(df), dtype="Int8")
    df["category"] = df["category"].astype(object)
    df["banks"] = _validate_banks(df)
    result = df[COLUMNS]
    if rule is not None:
        payload = {"other_body_codes": sorted(rule.other_body_codes), "known_codes": sorted(rule.known_codes),
                   "columns": rule.columns}
        result.attrs["label_rule_version"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return result


def load_labeled(paths: list[Path], rule: LabelRule) -> pd.DataFrame:
    """Объединить размеченные выгрузки (.jsonl / .xlsx), проверить и добавить метку."""
    frames = [_read_one(Path(p), rule, require_code=True) for p in paths]
    return _finalize(pd.concat(frames, ignore_index=True), rule, require_code=True)


def load_unlabeled(path: Path) -> pd.DataFrame:
    """Неразмеченная выгрузка: код итога игнорируется, label = <NA>."""
    return _finalize(_read_one(Path(path), None, require_code=False), None, require_code=False)


def data_hash(df: pd.DataFrame) -> str:
    """sha256 по строкам, отсортированным по id: id, text, label, banks, category, outcome_code (<NA> -> null)."""
    ordered = df.sort_values("id", kind="stable")
    h = hashlib.sha256()
    for row in ordered.reindex(columns=["id", "text", "label", "banks", "category", "outcome_code"]).itertuples(index=False, name=None):
        item = [None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in row]
        h.update(json.dumps(item, ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()
