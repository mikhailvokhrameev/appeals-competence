"""Render experiments 1 and 3 from the grouped holdout aggregate."""

import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from appeals.experiments.grouped import VOTES

DEFAULT_INPUT = Path('experiments/results/exp1-grouped-holdout.json')
DEFAULT_OUTPUT = Path('build/generated')


def load_aggregate(path: Path) -> dict:
    raw = path.read_bytes()
    result = json.loads(raw)
    metadata_path = path.with_suffix('.metadata.json')
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        if metadata['aggregate_sha256'] != hashlib.sha256(raw).hexdigest():
            raise ValueError('Метаданные не соответствуют агрегату')
        for name, kind in metadata['score_kinds'].items():
            result['methods'][name]['score_kind'] = kind
    return result

NAMES = {
    'all_cb': 'Все — ЦБ', 'tfidf_lr': 'TF-IDF + LR', 'encoder_lr': 'Энкодер + LR',
    'llm_zero': 'LLM zero-shot', 'llm_few': 'LLM few-shot', 'llm_verify': 'LLM-проверка',
    'cascade': 'Каскад', 'hybrid': 'Гибрид', 'onejev': 'OneJev',
    'cascade_first_stage': 'Первый этап каскада', 'cascade_verify_all': 'Проверка всех обращений',
}


def format_metric(value: float | None) -> str:
    return '—' if value is None else f'{value:.3f}'.replace('.', ',')


def table(headers: list[str], rows: list[list[str]]) -> str:
    return '\n'.join('| ' + ' | '.join(row) + ' |' for row in [headers, ['---'] * len(headers), *rows])


def standalone_calls(aggregate, method, result):
    if 'logical_calls_if_executed_separately' in result:
        return result['logical_calls_if_executed_separately']
    if method in aggregate.get('base_cost', {}):
        return aggregate['base_cost'][method].get('llm_calls')
    scored = aggregate.get('usage', {}).get('components', {}).get(method, {}).get('scored')
    return VOTES * scored if scored is not None else None


def render_diagnostics(aggregate: dict, output: Path) -> None:
    def count(value):
        return '—' if value is None else str(value)

    metrics_rows = []
    resource_rows = []
    usage = aggregate.get('usage', {})
    components = usage.get('components', {})
    for method, result in aggregate['methods'].items():
        metrics = result['metrics']
        negative = metrics.get('class_0', {})
        confusion = metrics.get('confusion_counts', {})
        average_precision = metrics.get('average_precision')
        if isinstance(average_precision, list):
            average_precision = average_precision[0]
        metrics_rows.append([
            NAMES[method], result.get('score_kind', 'не указан'),
            *(format_metric(negative.get(key)) for key in ('precision', 'recall', 'f1')),
            *(format_metric(metrics.get('class_1', {}).get(key)) for key in ('precision', 'recall', 'f1')),
            format_metric(metrics.get('macro_f1')),
            *(count(confusion.get(key)) for key in ('tn', 'fp', 'fn', 'tp')),
            format_metric(average_precision),
            count(metrics.get('n')), format_metric(result.get('coverage')),
        ])
        base = aggregate.get('base_cost', {}).get(method, {})
        component = components.get(method, {})
        calls = standalone_calls(aggregate, method, result)
        attempts = component.get('attempts')
        incomplete = component.get('incomplete_attempts')
        incomplete_share = incomplete / attempts if attempts and incomplete is not None else None
        resource_rows.append([
            NAMES[method], count(calls), format_metric(base.get('seconds', component.get('seconds'))),
            count(base.get('network_attempts', component.get('attempts'))),
            format_metric(incomplete_share),
        ])
    tokens = usage.get('usage', {})
    prompt, completion = (tokens.get(key) for key in ('prompt_tokens', 'completion_tokens'))
    prompt = prompt.get('reported_total') if isinstance(prompt, dict) else prompt
    completion = completion.get('reported_total') if isinstance(completion, dict) else completion
    logical_calls = usage.get('logical_llm_calls')
    if logical_calls is None and components and all(item.get('scored') is not None for item in components.values()):
        logical_calls = VOTES * sum(item['scored'] for item in components.values())
    parts = [
        '## Дополнительные метрики бинарной классификации',
        table(['Метод', 'Тип оценки', 'Точность не ЦБ', 'Полнота не ЦБ', 'F₁ не ЦБ', 'Точность ЦБ', 'Полнота ЦБ', 'F₁ ЦБ', 'macro-F1', 'TN', 'FP', 'FN', 'TP', 'Average precision', 'Всего', 'Покрытие'],
              metrics_rows),
        'Average precision рассчитывается по исходным оценкам; для бинарных решений она характеризует только двухуровневое ранжирование. При отсутствии положительного класса показатель не определён.',
        '## Ресурсы методов',
        table(['Метод', 'Логические вызовы отдельно', 'Время компонента, с', 'Сетевые попытки компонента',
               'Доля неполных голосов'], resource_rows),
        'Сетевые замеры относятся к общим компонентам. Составные методы переиспользуют их оценки. '
        'Для OneJev указаны локальные запросы System One и очистки слота.',
        '## Ресурсы общего прохода API',
        table(['Логические вызовы', 'Сетевые попытки', 'Время, с', 'Входные токены', 'Выходные токены'],
              [[count(logical_calls), count(usage.get('attempts')), format_metric(usage.get('seconds')),
                count(prompt), count(completion)]]),
        'Учтены токены, сообщённые API. Прочерк означает отсутствие значения.',
    ]
    for family, title in PAIR_FAMILIES.items():
        rows = []
        for pair, result in aggregate.get(family, {}).items():
            first, second = pair.split(' vs ')
            diff, low, high = map(format_metric, result['fbeta_difference_ci'])
            mc = result.get('mcnemar', {})
            rows.append([f'{NAMES[first]} / {NAMES[second]}', diff, f'[{low}; {high}]',
                         format_metric(result['holm']['adjusted_pvalue']),
                         count(mc.get('b')), count(mc.get('c')), format_metric(mc.get('pvalue'))])
        if rows:
            parts.extend([f'## {title}', table(['Пара', 'Разность', '95%-й интервал', 'p Холма',
                                               'b', 'c', 'p МакНемара'], rows)])
    if aggregate.get("confirmatory_pairs"):
        parts.append("b — первая процедура верна, вторая ошибочна; c — первая ошибочна, вторая верна. "
                     "При повторяющихся группах p МакНемара отсутствует. Первый этап каскада соответствует "
                     "zero-shot, проверка всех обращений — проверочной инструкции.")
    resources = aggregate.get('onejev_resources')
    if resources:
        gpu = resources['gpu']
        parts.extend([
            '## Локальный проход OneJev',
            table(['Запросы System One', 'HTTP-запросы локально', 'Время, с',
                   'Верхняя оценка вызовов llama.cpp', 'Пиковая занятая память GPU, МиБ'],
                  [[count(resources['requests']), count(resources['transport_requests']),
                    format_metric(resources['elapsed_seconds']),
                    count(resources['calculated_llama_calls_upper_bound']), count(gpu['peak_device_mib'])]]),
            f"Устройство: {gpu['name']}, драйвер {gpu['driver']}. Последовательный проход, "
            'время включает запросы и контрольные точки. Память устройства измерена с частотой 1 Гц; '
            'внутренние вызовы оценены по профилю, токены не измерялись.',
        ])
    (output / 'exp1-diagnostics.md').write_text('\n\n'.join(parts) + '\n', encoding='utf-8')


PAIR_FAMILIES = {
    'confirmatory_pairs': 'Подтверждающие',
    'exploratory_pairs': 'Исходные разведочные',
    'additional_exploratory_pairs': 'Дополнительные разведочные OneJev',
}


def render_grouped_holdout(aggregate: dict, output: Path, *, report: bool = False) -> None:
    output.mkdir(parents=True, exist_ok=True)
    render_diagnostics(aggregate, output)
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

    families = {'confirmatory_pairs': PAIR_FAMILIES['confirmatory_pairs']} if report else PAIR_FAMILIES
    extended = any(family in aggregate for family in families if family != 'confirmatory_pairs')
    comparison_headers = ['Пара', 'Разность', '95%-й интервал', 'p Холма']
    if extended:
        comparison_headers.insert(0, 'Семейство')
    comparison_rows = []
    for family, title in families.items():
        for pair, result in aggregate.get(family, {}).items():
            first, second = pair.split(' vs ')
            difference, low, high = map(format_metric, result['fbeta_difference_ci'])
            row = [
                f'{NAMES[first]} / {NAMES[second]}', difference, f'[{low}; {high}]',
                format_metric(result['holm']['adjusted_pvalue']),
            ]
            if extended:
                row.insert(0, title)
            comparison_rows.append(row)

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
        table(['Метод', 'F₀․₅', '95%-й интервал F₀․₅', 'Точн. ЦБ', 'Полнота ЦБ',
               'F₁ ЦБ', 'Macro-F₁'], quality_rows),
        'F₁ класса «ЦБ» и macro-F₁ приведены как точечные оценки. Прочерк означает отсутствие оценки.',
        'Таблица 1.2 — Парные разности F₀․₅ и скорректированные p-значения',
        table(comparison_headers, comparison_rows),
    ]
    if policies:
        parts.extend([
            'Таблица 1.3 — Исследовательские сценарии трёх исходов',
            table(['Метод', 'X/Y', 'Оставить', 'Отсечь', 'Проверить', 'Точн.', 'Доля ЦБ'], policy_rows),
            'В таблице 1.3 приведены числа обращений по ветвям. Прочерк означает, что соответствующая ветвь пуста.',
        ])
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
        table(['Подгруппа', 'Метод', 'Всего', 'Групп', 'ЦБ', 'Не ЦБ',
               'F₀․₅', '95%-й интервал'], subgroup_rows),
        'Интервалы получены групповым бутстрепом. Прочерк означает отсутствие значения в агрегате.',
    ]
    (output / 'exp1-subgroups-table.md').write_text('\n\n'.join(subgroup_table) + '\n', encoding='utf-8')

    fig, ax = plt.subplots(figsize=(7, 4.2), layout='constrained')
    sorted_methods = sorted(
        ((method, result['metrics']['fbeta']) for method, result in aggregate['methods'].items()
         if result['metrics']['fbeta'][0] is not None),
        key=lambda item: item[1][0],
    )
    left, right = .69, .96
    for _, (point, low, high) in sorted_methods:
        left = min(left, (point if low is None else low) - .015)
        right = max(right, (point if high is None else high) + .015)
    for index, (method, (point, low, high)) in enumerate(sorted_methods):
        interval = None if low is None or high is None else [[max(0, point - low)], [max(0, high - point)]]
        ax.errorbar(point, index, xerr=interval,
                    fmt='o', color='#173e54', capsize=3)
    ax.set(xlabel='F₀․₅ и 95%-й групповой бутстреп-интервал',
           yticks=range(len(sorted_methods)),
           yticklabels=[NAMES[method] for method, _ in sorted_methods], xlim=(left, right))
    ax.grid(axis='x', alpha=.25)
    fig.savefig(output / 'exp1-fbeta.png', dpi=300)
    plt.close(fig)

    # Keep method colors and markers consistent across the two comparison plots.
    styles = {
        'all_cb': ('C0', 's'), 'tfidf_lr': ('C1', 'D'), 'encoder_lr': ('C2', 'o'),
        'llm_zero': ('C3', 'x'), 'llm_few': ('C4', '+'), 'llm_verify': ('C5', '^'),
        'cascade': ('C6', 'o'), 'hybrid': ('C7', 'v'), 'onejev': ('C8', 'P'),
        'cascade_first_stage': ('C8', 's'), 'cascade_verify_all': ('C9', '^'),
    }

    # Standalone logical API calls: one three-vote component for each LLM-only method.
    fig, ax = plt.subplots(figsize=(7, 4.2), layout='constrained')
    for method, result in aggregate['methods'].items():
        if method == 'onejev':
            continue  # Local System One requests are a different resource measure.
        calls = standalone_calls(aggregate, method, result)
        point = result['metrics']['fbeta'][0]
        if calls is None or point is None:
            continue
        color, marker = styles[method]
        ax.plot(calls, point, marker=marker, color=color,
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
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f'Входной агрегат не найден: {args.input}')
    aggregate = load_aggregate(args.input)
    render_grouped_holdout(aggregate, args.out_dir)


if __name__ == '__main__':
    main()
