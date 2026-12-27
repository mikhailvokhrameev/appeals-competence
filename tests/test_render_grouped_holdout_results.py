import json
import os
import subprocess
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/render_grouped_holdout_results.py"


def test_render_accepts_explicit_aggregate_in_empty_directory(tmp_path):
    aggregate = tmp_path / "input.json"
    aggregate.write_text(json.dumps({
        "methods": {
            "all_cb": {
                "metrics": {
                    "fbeta": [0.8, 0.7, 0.9], "precision": [0.8], "recall": [1.0],
                    "class_1": {"f1": 0.875}, "macro_f1": 0.4375,
                },
                "subgroups": {
                    "banks": {"fbeta": [0.825, 0.65, 0.95], "n": 12, "n_groups": 11, "n_pos": 9},
                    "other": {"fbeta": [0.75, None, None], "n": 8, "n_pos": 6},
                },
            },
            "tfidf_lr": {"metrics": {
                "fbeta": [0.85, 0.75, 0.95], "precision": [0.9], "recall": [0.7], "f1": 0.79,
            }},
        },
        "confirmatory_pairs": {
            "tfidf_lr vs all_cb": {
                "fbeta_difference_ci": [0.05, -0.02, 0.12], "holm": {"adjusted_pvalue": 0.2},
            },
        },
        "three_outcomes": {},
    }))
    result = subprocess.run([sys.executable, str(SCRIPT), "--input", "input.json"], cwd=tmp_path,
                            env={**os.environ, "MPLCONFIGDIR": str(tmp_path / "mpl")}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    generated = tmp_path / "build/generated"
    tables = (generated / "exp1-exp3-tables.md").read_text()
    assert "| Все — ЦБ | 0,800 | 0,700–0,900 | 0,800 | 1,000 | 0,875 | 0,438 |" in tables
    assert "| TF-IDF + LR | 0,850 | 0,750–0,950 | 0,900 | 0,700 | 0,790 | — |" in tables
    assert "| TF-IDF + LR / Все — ЦБ | 0,050 | [-0,020; 0,120] | 0,200 |" in tables
    subgroups = (generated / "exp1-subgroups-table.md").read_text()
    assert "| Банки и кредиты | Все — ЦБ | 12 | 11 | 9 | 3 | 0,825 | [0,650; 0,950] |" in subgroups
    assert "| Остальные | Все — ЦБ | 8 | — | 6 | 2 | 0,750 | — |" in subgroups
    assert "| Банки и кредиты | TF-IDF + LR | — | — | — | — | — | — |" in subgroups
    assert "| Остальные | TF-IDF + LR | — | — | — | — | — | — |" in subgroups
    assert (tmp_path / "build/generated/exp1-fbeta.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_render_reports_missing_default_aggregate(tmp_path):
    result = subprocess.run([sys.executable, str(SCRIPT)], cwd=tmp_path,
                            env={**os.environ, "MPLCONFIGDIR": str(tmp_path / "mpl")}, capture_output=True, text=True)
    assert result.returncode != 0
    assert "Входной агрегат не найден" in result.stderr
    assert "experiments/results/exp1-grouped-holdout.json" in result.stderr
