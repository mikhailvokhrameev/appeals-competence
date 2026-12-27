"""Схема набора данных и ошибки загрузки.

Сообщения об ошибках не содержат ни текстов, ни идентификаторов обращений:
только количества, имена файлов и номера строк.
"""

COLUMNS = ["id", "text", "outcome_code", "category", "banks", "label"]
REQUIRED_FIELDS = ["id", "text", "outcome_code", "category", "banks"]
JSONL_RENAMES = {"banks_and_credit": "banks"}


class DataValidationError(ValueError):
    """Выгрузка не прошла проверку."""


class UnknownCodeError(DataValidationError):
    """В выгрузке есть коды итога, которых нет в правиле метки."""
