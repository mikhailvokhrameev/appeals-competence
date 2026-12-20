"""Render experiments 1 and 3 from the grouped holdout aggregate."""

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEFAULT_INPUT = Path('experiments/results/exp1-grouped-holdout.json')
DEFAULT_OUTPUT = Path('build/generated')

NAMES = {
    'all_cb': 'Все — ЦБ', 'tfidf_lr': 'TF-IDF + LR', 'encoder_lr': 'Энкодер + LR',
    'llm_zero': 'LLM zero-shot', 'llm_few': 'LLM few-shot', 'llm_verify': 'LLM-проверка',
    'cascade': 'Каскад', 'hybrid': 'Гибрид',
    'cascade_first_stage': 'Первый этап каскада', 'cascade_verify_all': 'Проверка всех обращений',
}


def format_metric(value: float | None) -> str:
    return '—' if value is None else f'{value:.3f}'.replace('.', ',')


def table(headers: list[str], rows: list[list[str]]) -> str:
    return '\n'.join('| ' + ' | '.join(row) + ' |' for row in [headers, ['---'] * len(headers), *rows])


def render_grouped_holdout(aggregate: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    quality_rows = []
    for method, result in aggregate['methods'].items():
        metrics = result['metrics']
        f1_cb = metrics.get('class_1', {}).get('f1', metrics.get('f1'))
        quality_rows.append([
            NAMES[method], format_metric(metrics['fbeta'][0]),
            '–'.join(map(format_metric, metrics['fbeta'][1:])),
            format_metric(metrics['precision'][0]), format_metric(metrics['recall'][0]),
            format_metric(f1_cb), format_metric(metrics.get('macro_f1')),
        ])

    comparison_rows = []
    for pair, result in aggregate.get('confirmatory_pairs', {}).items():
        first, second = pair.split(' vs ')
        difference, low, high = map(format_metric, result['fbeta_difference_ci'])
        comparison_rows.append([
            f'{NAMES[first]} / {NAMES[second]}', difference, f'[{low}; {high}]',
            format_metric(result['holm']['adjusted_pvalue']),
        ])

    policies = aggregate.get('three_outcomes', {})
    policy_rows = []
    for method, scenarios in policies.items():
        for scenario in scenarios:
            counts = scenario['counts']
            policy_rows.append([
                NAMES[method], f"{format_metric(scenario['x'])}/{format_metric(scenario['y_max'])}",
                str(counts['keep']), str(counts['cut']), str(counts['review']),
                format_metric(scenario['precision_keep']), format_metric(scenario['cb_share_cut']),
            ])

    parts = [
        'Таблица 1.1 — Качество бинарной классификации на отложенной выборке',
        table(['Метод', 'F₀․₅', '95%-й интервал F₀․₅', 'Точность ЦБ', 'Полнота ЦБ',
               'F₁ ЦБ', 'Macro-F₁'], quality_rows),
        'F₁ класса «ЦБ» и macro-F₁ приведены как точечные оценки. Прочерк означает отсутствие оценки.',
        'Таблица 1.2 — Парные разности F₀․₅ и скорректированные p-значения',
        table(['Пара', 'Разность', '95%-й интервал', 'p Холма'], comparison_rows),
        'Таблица 1.3 — Исследовательские сценарии трёх исходов',
        table(['Метод', 'X/Y', 'Оставить', 'Отсечь', 'Проверить', 'Точн.', 'Доля ЦБ'], policy_rows),
        'В таблице 1.3 приведены числа обращений по ветвям. Прочерк означает, что соответствующая ветвь пуста.',
    ]
    (output / 'exp1-exp3-tables.md').write_text('\n\n'.join(parts) + '\n', encoding='utf-8')

    subgroup_rows = []
    for subgroup, title in [('banks', 'Банки и кредиты'), ('other', 'Остальные')]:
        for method, result in aggregate['methods'].items():
            metrics = (result.get('subgroups') or {}).get(subgroup) or {}
            n = metrics.get('n')
            n_pos = metrics.get('n_pos')
            n_neg = n - n_pos if n is not None and n_pos is not None else None
            sizes = [str(value) if value is not None else '—'
                     for value in (n, metrics.get('n_groups'), n_pos, n_neg)]
            point, *bounds = metrics.get('fbeta') or [None]
            interval = '—'
            if len(bounds) == 2 and None not in bounds:
                low, high = bounds
                interval = f'[{format_metric(low)}; {format_metric(high)}]'
            subgroup_rows.append([title, NAMES[method], *sizes, format_metric(point), interval])
    subgroup_table = [
        'Таблица 1.6 — F₀․₅ по тематическим подгруппам',
        table(['Подгруппа', 'Метод', 'Всего', 'Группы', 'ЦБ', 'Не ЦБ',
               'F₀․₅', '95%-й интервал'], subgroup_rows),
        'Интервалы получены групповым бутстрепом. Прочерк означает отсутствие значения в агрегате.',
    ]
    (output / 'exp1-subgroups-table.md').write_text('\n\n'.join(subgroup_table) + '\n', encoding='utf-8')

    fig, ax = plt.subplots(figsize=(7, 4.2), layout='constrained')
    sorted_methods = sorted(aggregate['methods'].items(), key=lambda item: item[1]['metrics']['fbeta'][0])
    left, right = .69, .96
    for _, result in sorted_methods:
        _, low, high = result['metrics']['fbeta']
        left, right = min(left, low - .015), max(right, high + .015)
    label_x = .70 if left == .69 else left
    for index, (method, result) in enumerate(sorted_methods):
        point, low, high = result['metrics']['fbeta']
        ax.errorbar(point, index, xerr=[[point - low], [high - point]],
                    fmt='o', color='#173e54', capsize=3)
        ax.text(label_x, index, NAMES[method], ha='right', va='center')
    ax.set(xlabel='F₀․₅ и 95%-й групповой бутстреп-интервал', yticks=[], xlim=(left, right))
    ax.grid(axis='x', alpha=.25)
    fig.savefig(output / 'exp1-fbeta.png', dpi=300)
    plt.close(fig)

    # Keep method colors and markers consistent across the two comparison plots.
    styles = {
        'all_cb': ('C0', 's'), 'tfidf_lr': ('C1', 'D'), 'encoder_lr': ('C2', 'o'),
        'llm_zero': ('C3', 'x'), 'llm_few': ('C4', '+'), 'llm_verify': ('C5', '^'),
        'cascade': ('C6', 'o'), 'hybrid': ('C7', 'v'),
        'cascade_first_stage': ('C8', 's'), 'cascade_verify_all': ('C9', '^'),
    }

    # Standalone logical API calls: one three-vote component for each LLM-only method.
    fig, ax = plt.subplots(figsize=(7, 4.2), layout='constrained')
    for method, result in aggregate['methods'].items():
        if method in aggregate.get('base_cost', {}):
            calls = aggregate['base_cost'][method]['llm_calls']
        elif method in aggregate.get('usage', {}).get('components', {}):
            calls = 3 * aggregate['usage']['components'][method]['scored']
        elif 'logical_calls_if_executed_separately' in result:
            calls = result['logical_calls_if_executed_separately']
        else:
            continue
        if calls is None:
            continue
        color, marker = styles[method]
        ax.plot(calls, result['metrics']['fbeta'][0], marker=marker, color=color,
                linestyle='none', markerfacecolor='none', markersize=8, label=NAMES[method])
    ax.set(xlabel='Логические вызовы API при самостоятельном применении', ylabel='F₀․₅')
    ax.grid(alpha=0.25)
    if ax.has_data():
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1), ncols=3, fontsize=9)
        fig.savefig(output / 'exp1-quality-cost.png', dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7, 4.2), layout='constrained', sharex=True)
    for method, scenarios in policies.items():
        if not scenarios:
            continue
        ordered = sorted(scenarios, key=lambda scenario: scenario['automatic_share'])
        coverage = [scenario['automatic_share'] for scenario in ordered]
        for ax, metric in zip(axes, ('precision_keep', 'cb_share_cut')):
            scores = [scenario[metric] for scenario in ordered]
            color, marker = styles[method]
            ax.plot(coverage, scores, marker=marker, color=color, linestyle='none',
                    markerfacecolor='none', markersize=8, label=NAMES[method])
    for ax, label in zip(axes, ('Точность оставленных', 'Доля ЦБ среди отсечённых')):
        ax.set(xlabel='Доля автоматических решений', ylabel=label, ylim=(0, 1.05))
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc='outside upper center', ncols=3, fontsize=9)
        fig.savefig(output / 'exp3-coverage-quality.png', dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT,
                        help='Путь к входному агрегату JSON')
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f'Входной агрегат не найден: {args.input}')
    aggregate = json.loads(args.input.read_text(encoding='utf-8'))
    render_grouped_holdout(aggregate, DEFAULT_OUTPUT)


if __name__ == '__main__':
    main()
