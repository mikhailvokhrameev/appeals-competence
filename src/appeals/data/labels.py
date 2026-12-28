"""Правило метки: «не ЦБ» — только итог «рассмотрение другим органом», остальное — «ЦБ»."""

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from appeals.data.schema import DataValidationError, UnknownCodeError

LABEL_CB = 1
LABEL_NOT_CB = 0


def _code_str(code):
    """Код итога -> str; целое в float (12.0 — колонка с пропусками) -> "12"; пропуск не трогаем."""
    if not pd.api.types.is_scalar(code) or isinstance(code, bool):
        raise DataValidationError("Неоднозначный код итога")
    if pd.isna(code):
        return code
    if isinstance(code, float) and code.is_integer():
        return str(int(code))
    return str(code)


@dataclass(frozen=True)
class LabelRule:
    other_body_codes: frozenset[str]
    known_codes: frozenset[str]
    columns: dict[str, str] = field(default_factory=dict)  # имя колонки xlsx -> имя колонки набора

    def __post_init__(self):
        # YAML читает `12` как int, а коды в выгрузках — строки: всё приводим к str.
        object.__setattr__(self, "other_body_codes", frozenset(map(_code_str, self.other_body_codes)))
        object.__setattr__(self, "known_codes", frozenset(map(_code_str, self.known_codes)))
        stray = self.other_body_codes - self.known_codes
        if stray:
            raise ValueError(f"Коды «другого органа» не входят в known_codes: {len(stray)} шт.")

    @classmethod
    def from_yaml(cls, path: Path) -> "LabelRule":
        with Path(path).open(encoding="utf-8") as stream:
            try:
                data = yaml.safe_load(stream)
            except yaml.YAMLError:
                # текст ошибки YAML цитирует строки файла — наружу не отдаём
                raise ValueError("файл не разбирается как YAML") from None
        if not isinstance(data, dict):
            raise ValueError("ожидается словарь с ключами other_body_codes и known_codes")
        for key in ("other_body_codes", "known_codes"):
            if not isinstance(data.get(key), (list, tuple, set, frozenset)):
                raise ValueError(f"{key} должен быть списком кодов")
        columns = data.get("columns") or {}
        if not isinstance(columns, dict):
            raise ValueError("columns должен быть словарём")
        return cls(
            other_body_codes=data["other_body_codes"],
            known_codes=data["known_codes"],
            columns=columns,
        )

    def apply(self, codes: pd.Series) -> pd.Series:
        """Коды итога (приводятся к str) -> метка Int8 (1 — ЦБ, 0 — не ЦБ). Пропуски остаются <NA>."""
        codes = codes.map(_code_str)
        present = codes.dropna()
        unknown = sorted(set(present) - self.known_codes)
        if unknown:
            raise UnknownCodeError(f"Неизвестные коды итога ({len(unknown)})")
        label = codes.map(lambda c: pd.NA if pd.isna(c) else (LABEL_NOT_CB if c in self.other_body_codes else LABEL_CB))
        return label.astype("Int8")
