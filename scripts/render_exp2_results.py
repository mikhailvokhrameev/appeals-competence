"""Generate report tables and a learning curve from approved dev aggregates."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ("all_cb", "tfidf_lr", "encoder_lr")
FRACTIONS = (25, 50, 75, 100)
HEADERS = ("Доля, %", "Число обращений", "Все — ЦБ", "TF-IDF + LR", "Энкодер + LR")
CAPTION = "Таблица 1.4 — Среднее F₀․₅ при разных объёмах обучения на рабочей выборке"

REDUCED_INPUT = "exp2-reduced-dev.json"
ZERO_SHOT_INPUT = "exp2-zero-shot-dev.json"
REDUCED_TABLE = "exp2-table.md"
ZERO_SHOT_TABLE = "exp2-zero-shot-table.md"
LEARNING_CURVE = "exp2-learning-curve.png"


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


def render_learning_curve(result: dict, output: Path) -> None:
    points = {point["target_percent"]: point for point in result["points"]}
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for method, label, style in zip(
        (*METHODS, "llm_zero"), (*HEADERS[2:], "LLM без примеров"),
        ("--", "s-", "o-", ":"),
    ):
        scores = [points[fraction]["mean_outer_fbeta_on_common_subset"][method]
                  for fraction in FRACTIONS]
        ax.plot(FRACTIONS, scores, style, label=label)
    ax.set(xlabel="Доля внешней обучающей части, %", ylabel="Среднее F₀․₅",
           xticks=FRACTIONS)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("experiments/results") / REDUCED_INPUT)
    parser.add_argument("--out", type=Path, default=Path("build/generated") / REDUCED_TABLE)
    parser.add_argument("--zero-shot-input", type=Path,
                        default=Path("experiments/results") / ZERO_SHOT_INPUT)
    parser.add_argument("--zero-shot-out", type=Path,
                        default=Path("build/generated") / ZERO_SHOT_TABLE)
    parser.add_argument("--curve-out", type=Path,
                        default=Path("build/generated") / LEARNING_CURVE)
    args = parser.parse_args()
    result = json.loads(args.input.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_table(result), encoding="utf-8")
    if args.zero_shot_input.is_file():
        zero_shot = json.loads(args.zero_shot_input.read_text(encoding="utf-8"))
        args.zero_shot_out.parent.mkdir(parents=True, exist_ok=True)
        args.zero_shot_out.write_text(render_zero_shot_table(zero_shot), encoding="utf-8")
        render_learning_curve(zero_shot, args.curve_out)


if __name__ == "__main__":
    main()
