"""Generate the report table from the approved dev learning-curve aggregate."""

import argparse
import json
from pathlib import Path


METHODS = ("all_cb", "tfidf_lr", "encoder_lr")
FRACTIONS = (25, 50, 75, 100)
HEADERS = ("Доля, %", "Число обращений", "Все — ЦБ", "TF-IDF + LR", "Энкодер + LR")
CAPTION = "Таблица 1.4 — Среднее F₀․₅ при разных объёмах обучения на рабочей выборке"


def render_table(result: dict) -> str:
    points = {(point["method"], point["target_percent"]): point for point in result["points"]}
    rows = [HEADERS, ("---",) * len(HEADERS)]
    for fraction in FRACTIONS:
        group = [points[method, fraction] for method in METHODS]
        sizes = group[0]["actual_train_size"]
        if any(point["actual_train_size"] != sizes for point in group):
            raise ValueError(f"Фактические размеры расходятся между методами для доли {fraction} %")
        size_range = f"{sizes['min']}–{sizes['max']}"
        scores = [f"{point['mean_outer_metrics']['fbeta']:.3f}".replace(".", ",") for point in group]
        rows.append((str(fraction), size_range, *scores))
    table = "\n".join("| " + " | ".join(row) + " |" for row in rows)
    return f"{CAPTION}\n\n{table}\n"


def render_zero_shot_table(result: dict) -> str:
    points = {point["target_percent"]: point for point in result["points"]}
    headers = ("Доля, %", *HEADERS[2:], "LLM без примеров")
    rows = [headers, ("---",) * len(headers)]
    for fraction in FRACTIONS:
        scores = points[fraction]["mean_outer_fbeta_on_common_subset"]
        rows.append((str(fraction), *(f"{scores[method]:.3f}".replace(".", ",")
                                      for method in (*METHODS, "llm_zero"))))
    table = "\n".join("| " + " | ".join(row) + " |" for row in rows)
    return f"Таблица 1.5 — Среднее F₀․₅ на обращениях с полным голосованием LLM\n\n{table}\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("experiments/results/exp2-reduced-dev.json"))
    parser.add_argument("--out", type=Path, default=Path("build/generated/exp2-table.md"))
    parser.add_argument("--zero-shot-input", type=Path,
                        default=Path("experiments/results/exp2-zero-shot-dev.json"))
    parser.add_argument("--zero-shot-out", type=Path,
                        default=Path("build/generated/exp2-zero-shot-table.md"))
    args = parser.parse_args()
    result = json.loads(args.input.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_table(result), encoding="utf-8")
    if args.zero_shot_input.is_file():
        zero_shot = json.loads(args.zero_shot_input.read_text(encoding="utf-8"))
        args.zero_shot_out.parent.mkdir(parents=True, exist_ok=True)
        args.zero_shot_out.write_text(render_zero_shot_table(zero_shot), encoding="utf-8")


if __name__ == "__main__":
    main()
