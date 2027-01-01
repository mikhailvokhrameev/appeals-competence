"""Render explicitly selected aggregate fields as result tables."""

import csv
import io
from pathlib import Path

from appeals.experiments.protocol import atomic_bytes


def _csv(columns: tuple[str, ...], rows) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column) for column in columns})
    return stream.getvalue().encode("utf-8")


def render(report: dict, out: Path, *, protected: bool = False) -> None:
    expected = "protected_nested_comparison" if protected else "synthetic_nested_comparison"
    if not isinstance(report, dict) or report.get("kind") != expected:
        raise ValueError("несовместимый агрегат вложенного сравнения")
    if out.exists() and any(out.iterdir()):
        raise ValueError("укажите пустой каталог таблиц")
    costs = report.get("standalone_costs", {})
    binary = _csv(
        ("method", "status", "fbeta_1", "fbeta_2", "fbeta_3", "mean_repeat_fbeta",
         "llm_calls", "tokens_in", "refusals", "missing", "duplicates"),
        ({**row, **costs.get(row["method"], {}), "status": report["status"],
          **{f"fbeta_{r['repeat'] + 1}": r["fbeta"] for r in row["repeats"]},
          **{key: sum(r[key] for r in row["repeats"])
             for key in ("refusals", "missing", "duplicates")}}
         for row in report["rows"]),
    )
    pairs = _csv(
        ("left", "right", "difference", "interval_low", "interval_high", "unstable"),
        ({**pair, "interval_low": pair["interval"][0], "interval_high": pair["interval"][1]}
         for pair in report["pairs"]),
    )
    outcomes = _csv(
        ("min_keep_precision", "max_cb_among_cut", "method", "repeat", "fold", "status",
         "n", "keep", "cut", "review", "automatic_coverage", "manual_share",
         "precision_keep", "cb_share_cut", "cut_share_cb", "cut_share_not_cb",
         "missed_cb", "second_calls", "violations"),
        ({**case, **case.get("counts", {}), **scenario["scenario"], "method": method,
          "violations": ", ".join(case.get("violations", []))}
         for scenario in report["three_outcomes"]
         for method, procedure in scenario["procedures"].items()
         for case in procedure["folds"]),
    )

    for name, content in (("binary.csv", binary), ("pairs.csv", pairs),
                          ("three-outcomes.csv", outcomes)):
        atomic_bytes(out / name, content)
