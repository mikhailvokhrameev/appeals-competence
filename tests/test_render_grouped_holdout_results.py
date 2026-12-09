import json
import os
import subprocess
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/render_grouped_holdout_results.py"


def test_render_accepts_explicit_aggregate_in_empty_directory(tmp_path):
    aggregate = tmp_path / "input.json"
    aggregate.write_text(json.dumps({
        "methods": {"all_cb": {"metrics": {"fbeta": [0.8, 0.7, 0.9], "precision": [0.8], "recall": [1.0]}}},
        "confirmatory_pairs": {},
        "three_outcomes": {},
    }))
    result = subprocess.run([sys.executable, str(SCRIPT), "--input", "input.json"], cwd=tmp_path,
                            env={**os.environ, "MPLCONFIGDIR": str(tmp_path / "mpl")}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "Все — ЦБ" in (tmp_path / "build/generated/exp1-exp3-tables.md").read_text()
    assert (tmp_path / "build/generated/exp1-fbeta.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_render_reports_missing_default_aggregate(tmp_path):
    result = subprocess.run([sys.executable, str(SCRIPT)], cwd=tmp_path,
                            env={**os.environ, "MPLCONFIGDIR": str(tmp_path / "mpl")}, capture_output=True, text=True)
    assert result.returncode != 0
    assert "Входной агрегат не найден" in result.stderr
    assert "experiments/results/exp1-grouped-holdout.json" in result.stderr
