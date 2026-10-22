"""Проверка файлов на запрещённые строки (внутренние хосты, имена моделей, ID).

Использование: python scripts/check_forbidden.py FILE...

Шаблоны (регулярки, по одной в строке) читаются из файла, путь к которому
задан переменной окружения FORBIDDEN_PATTERNS_FILE; файл лежит вне git.
Пустые строки и строки, начинающиеся с «#», пропускаются; номер шаблона
(#0, #1, ...) считается по оставшимся строкам.

В вывод попадают только файл, номер строки и номер шаблона — ни сам шаблон,
ни найденный текст не печатаются. Нет переменной — предупреждение и код 0;
пустой файл шаблонов — тоже предупреждение и код 0; есть совпадения — код 1; нечитаемый файл шаблонов или
невалидная регулярка (печатается только её номер) — код 2.
"""

import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


def find_forbidden(
    paths: list[Path], patterns: list[str]
) -> list[tuple[Path, int, str]]:
    compiled = []
    for i, p in enumerate(patterns):
        try:
            compiled.append(re.compile(p))
        except re.error:
            # сообщение re.error содержит текст шаблона — не пробрасываем его
            raise ValueError(f"invalid pattern #{i}") from None
    hits: list[tuple[Path, int, str]] = []
    for path in paths:
        try:
            text = Path(path).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for i, rx in enumerate(compiled):
                if rx.search(line):
                    hits.append((path, lineno, f"#{i}"))
    return hits


def _load_patterns(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln for ln in lines if ln.strip() and not ln.startswith("#")]


def main(argv: list[str] | None = None, env_file: Path | None = None) -> int:
    files = [Path(a) for a in (sys.argv[1:] if argv is None else argv)]
    load_dotenv(ROOT / ".env" if env_file is None else env_file, override=False)
    patterns_file = os.environ.get("FORBIDDEN_PATTERNS_FILE")
    if not patterns_file:
        print(
            "WARNING: FORBIDDEN_PATTERNS_FILE не задан, проверка запрещённых строк пропущена",
            file=sys.stderr,
        )
        return 0
    try:
        patterns = _load_patterns(Path(patterns_file))
        if not patterns:
            print(
                "WARNING: FORBIDDEN_PATTERNS_FILE не содержит шаблонов, проверка запрещённых строк пропущена",
                file=sys.stderr,
            )
            return 0
        hits = find_forbidden(files, patterns)
    except OSError:
        print("ERROR: не удалось прочитать FORBIDDEN_PATTERNS_FILE", file=sys.stderr)
        return 2
    except UnicodeDecodeError:
        print("ERROR: FORBIDDEN_PATTERNS_FILE не в UTF-8", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    for path, lineno, pattern in hits:
        print(f"{path}:{lineno}: {pattern}")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
