"""Материалы сравнения №105 из согласованных агрегатов без доступа к моделям."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build/generated"
LABEL = {
    "all_cb": "Все – ЦБ", "tfidf_lr": "Векторизация TF-IDF",
    "encoder_lr": "Энкодер", "llm_zero": "Без примеров",
    "llm_few": "С примерами", "llm_verify": "С проверкой",
    "cascade": "Каскад", "hybrid": "Гибрид", "onejev": "Модель OneJev",
}


def decimal(x, digits=3):
    return f"{x:.{digits}f}".replace(".", ",")


def table(number, title, rows):
    lines = [f"Таблица 1.{number} – {title}", ""]
    for i, row in enumerate(rows):
        lines.append("| " + " | ".join(map(str, row)) + " |")
        if not i:
            lines.append("|" + "---|" * len(row))
    (OUT / f"nested-{number}.md").write_text("\n".join(lines) + "\n")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"nested-{name}.png", dpi=300)
    plt.close(fig)


def quality(data):
    rows = sorted(data["rows"], key=lambda r: -r["mean_repeat_fbeta"])
    scores = [["Метод", "Повтор 1", "Повтор 2", "Повтор 3", "Среднее"]]
    costs = [["Метод", "Запросы", "Входные токены"]]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for row in rows:
        key = row["method"]
        values = [r["fbeta"] for r in row["repeats"]]
        scores.append([LABEL[key], *map(decimal, values), decimal(row["mean_repeat_fbeta"])])
        cost = data["standalone_costs"][key]
        if cost["llm_calls"]:
            costs.append([LABEL[key], cost["llm_calls"], cost["tokens_in"] or "–"])
        ax.scatter(values, [LABEL[key]] * 3, marker="|", s=180, color="#164a72")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.3)
    ax.xaxis.set_major_formatter(lambda x, _: decimal(x, 2))
    ax.set_xlabel("Мера F₀․₅ в каждом повторе")
    save(fig, "scores")
    table(1, "Значения меры F₀․₅ класса «ЦБ» по повторам", scores)
    table(6, "Затраты на внешних проверках за три повтора", costs)


def differences(data):
    winner = data["selection"]["method"]
    rows = [["Метод сравнения", "Разность", "Нижняя граница", "Верхняя граница"]]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for pair in data["pairs"]:
        if winner not in (pair["left"], pair["right"]):
            continue
        sign = 1 if pair["left"] == winner else -1
        other = pair["right"] if sign == 1 else pair["left"]
        bounds = sorted(sign * x for x in pair["interval"])
        i = len(rows) - 1
        ax.plot(bounds, [i, i], color="#164a72")
        ax.scatter(sign * pair["difference"], i, color="black")
        rows.append([LABEL[other], decimal(sign * pair["difference"], 4),
                     *[decimal(x, 4) for x in bounds]])
    table(2, "Разность средних значений меры F₀․₅ и её 95%-й интервал", rows)
    ax.set_yticks(range(len(rows)-1), [r[0] for r in rows[1:]])
    ax.axvline(0, color="black", ls=":")
    ax.xaxis.set_major_formatter(lambda x, _: decimal(x, 2))
    ax.set_xlabel("Разность средних значений меры F₀․₅")
    save(fig, "pairs")


def workload(data):
    key = data["selection"]["method"]
    rows = [["X / Y, %", "Повтор", "Оставлено", "Исключено", "Вручную", "Пропуски"]]
    fig, ax = plt.subplots(figsize=(7, 3))
    for i, scenario in enumerate(data["three_outcomes"]):
        limits = scenario["scenario"]
        label = f"{limits['min_keep_precision']:.0%} / {limits['max_cb_among_cut']:.0%}"
        folds = scenario["procedures"][key]["folds"]
        manual = []
        for j in range(3):
            block = [f for f in folds if f["repeat"] == j]
            if len(block) != 5 or any(f["status"] != "fitted" for f in block):
                raise ValueError("Нет полного набора проверок выбранного метода")
            counts = [sum(f["counts"][k] for f in block) for k in ("keep", "cut", "review")]
            rows.append([label.replace("%", ""), j+1, *counts, sum(f["missed_cb"] for f in block)])
            manual.append(100 * counts[2] / sum(counts))
        ax.bar([j + (i-.5)*.36 for j in range(3)], manual, .36, label=label,
               color=["#214764", "#8bb6ce"][i])
    ax.set_xticks(range(3), ["Повтор 1", "Повтор 2", "Повтор 3"])
    ax.set_ylabel("Ручная проверка, %")
    ax.legend(loc="upper left", ncol=2)
    ax.set_ylim(0, 70)
    table(3, "Решения гибрида при двух парах ограничений", rows)
    save(fig, "manual")


def main():
    data = json.loads((ROOT / "experiments/results/onf-nested.json").read_text())
    if (data["status"] != "complete" or data["selection"]["method"] != "hybrid"
            or len(data["rows"]) != 9 or len(data["pairs"]) != 36):
        raise ValueError("Ожидается завершённое сравнение №105")
    OUT.mkdir(exist_ok=True, parents=True)
    quality(data)
    differences(data)
    workload(data)
    fig, ax = plt.subplots(figsize=(7, 3))
    for key, cost in data["standalone_costs"].items():
        if cost["llm_calls"]:
            ax.barh(LABEL[key], cost["llm_calls"], color="#214764")
    ax.set_xlabel("Число запросов за три повтора")
    save(fig, "calls")


if __name__ == "__main__":
    main()
