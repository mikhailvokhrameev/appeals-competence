#!/usr/bin/env bash
# Run the fixed synthetic pilot while sampling whole-device GPU memory.
set -euo pipefail
if [ "$#" -ne 5 ]; then
  echo 'usage: onejev-pilot.sh OUTPUT_JSON MODEL_REVISION ENGINE_REVISION QUANTIZATION CONTEXT_TOKENS' >&2
  exit 2
fi
output=$1
model_revision=$2
engine_revision=$3
quantization=$4
context_tokens=$5
gpu_log="${output}.gpu.csv"
if [ -e "$output" ] || [ -e "$gpu_log" ]; then
  echo 'output or GPU log already exists' >&2
  exit 2
fi
command -v nvidia-smi >/dev/null || { echo 'nvidia-smi not found' >&2; exit 2; }
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv > "$gpu_log"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -l 1 >> "$gpu_log" &
monitor_pid=$!
cleanup() { kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true; }
trap cleanup EXIT
uv run --no-sync python -m appeals.cli onejev-pilot --out "$output" \
  --model-revision "$model_revision" --engine-revision "$engine_revision" --quantization "$quantization" --context-limit "$context_tokens"
if ! kill -0 "$monitor_pid" 2>/dev/null; then
  echo 'GPU monitoring stopped prematurely; memory criterion is not verified' >&2
  exit 2
fi
cleanup
trap - EXIT
uv run --no-sync python - "$output" "$gpu_log" <<'PYCODE'
import csv
import datetime
import json
import sys

with open(sys.argv[1], encoding='utf-8') as f:
    result = json.load(f)
with open(sys.argv[2], encoding='utf-8', newline='') as f:
    rows = list(csv.reader(f))[1:]
samples = []
for row in rows:
    try:
        timestamp = datetime.datetime.strptime(row[0].strip(), '%Y/%m/%d %H:%M:%S.%f').timestamp()
        if result['started_unix'] <= timestamp <= result['finished_unix']:
            samples.append(timestamp)
    except (ValueError, IndexError):
        continue
if not samples:
    raise SystemExit('No GPU samples during inference; memory criterion is not verified')
print(f'GPU samples during pilot: {len(samples)}')
PYCODE
