#!/usr/bin/env bash
# Техническая проверка на синтетике; длительная кривая обучения запускается отдельно.
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo 'Использование: bash scripts/server-smoke.sh НОВЫЙ_КАТАЛОГ' >&2
  exit 2
fi

out=$1
if [ -e "$out" ]; then
  echo 'Каталог результата уже существует; укажите новый путь.' >&2
  exit 2
fi
mkdir -p "$out"
out=$(cd "$out" && pwd)
export UV_CACHE_DIR="${UV_CACHE_DIR:-$out/uv-cache}"

echo 'Этап 1/5: проверка синтетических данных.'
uv run --no-sync python -m appeals.cli check-data experiments/configs/exp1.yaml --data synthetic
echo 'Этап 2/5: dev; вложенная кросс-валидация может выполняться долго.'
uv run --no-sync python -m appeals.cli run experiments/configs/exp1.yaml --stage dev --data synthetic --fake --out "$out/exp1"
echo 'Этап 3/5: синтетический holdout.'
uv run --no-sync python -m appeals.cli run experiments/configs/exp1.yaml --stage holdout --data synthetic --fake --out "$out/exp1"
echo 'Этап 4/5: сравнение и формирование таблиц и рисунков.'
uv run --no-sync python -m appeals.cli compare exp1 --data synthetic --out "$out/exp1"
uv run --no-sync python -m appeals.cli figures exp1 --results-dir "$out/exp1" --out "$out/figures" --tables-out "$out/tables"
echo 'Этап 5/5: сценарий трёх исходов.'
uv run --no-sync python -m appeals.cli exp3-smoke --out "$out/exp3"

echo 'Синтетическая проверка завершена, кроме кривой обучения. Это не результаты исследования и не допуск к реальным данным.'
echo 'Кривая обучения запускается отдельно: uv run --no-sync python -m appeals.cli curve experiments/configs/exp2.yaml --data synthetic --fake --out НОВЫЙ_КАТАЛОГ'
