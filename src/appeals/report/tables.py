"""Markdown-таблицы метрик и подгрупп из агрегатов эксп. 1."""

from pathlib import Path

from appeals.report import REPO_ROOT, load_report


def _cell(value):
    if isinstance(value, list):
        return ' / '.join('—' if v is None else f'{v:.3f}' for v in value)
    return '—' if value is None else f'{value:.3f}'


def build_tables(experiment: str, *, results_root=REPO_ROOT / 'experiments/results',
                 out=REPO_ROOT / 'docs/chapter1/generated') -> list[Path]:
    data, config, synthetic = load_report(experiment, results_root)
    number = config['tables']['metrics']
    lines = [f'Таблица {number} — Качество методов (оценка / границы 95 % ДИ)', '',
             *(['**СИНТЕТИКА — проверка контура; числа не являются результатами исследования.**', ''] if synthetic else []),
             '| Метод | Подвыборка | n | Точность | Полнота | Fβ | Average precision | Доля потока | macro-F1 | P₀ / R₀ / F1₀ | P₁ / R₁ / F1₁ | TP / FP / FN / TN |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|']
    for name, entry in data['methods'].items():
        for title, metrics in [('Все', entry['metrics']), ('Банки', entry['subgroups']['banks']),
                               ('Прочие', entry['subgroups']['other'])]:
            metrics = dict(metrics)
            metrics.setdefault('average_precision', metrics.get('pr_auc'))
            cells = [_cell(metrics.get(k)) for k in ['precision', 'recall', 'fbeta', 'average_precision', 'keep_share']]
            cells.append(_cell(metrics.get('macro_f1')))
            for key in ('class_0', 'class_1'):
                cells.append(' / '.join(_cell(metrics.get(key, {}).get(k)) for k in ('precision', 'recall', 'f1')))
            cells.append(' / '.join(str(metrics.get('confusion_counts', {}).get(k, '—')) for k in ('tp', 'fp', 'fn', 'tn')))
            lines.append(f"| {name} | {title} | {metrics['n']} | " + ' | '.join(cells) + ' |')
    lines.extend(['', f"β = {data['beta']}; пороги выбраны на dev. Интервалы — групповой бутстреп.",
                  'Выбранный по holdout ориентир — описательный; его пары разведочные. Подтверждающая семья: 8 заранее заданных пар, Holm, α = 0,05.',
                  'Вырожденный ДИ, включая [1; 1], не гарантирует качество потока. Пустая precision не определена. Average precision не является трапецеидальной площадью.',
                  'МакНемар относится к частоте ошибок; обычное p-value неприменимо как групповое свидетельство при зависимых строках.', ''])
    lines.extend(['', '| Метод | Тип скора | Стоимость на 1000 обращений |',
                  '|---|---|---|'])
    for name, entry in data['methods'].items():
        cost = '; '.join(f'{key}: {value:.3f}' for key, value in entry.get('cost_per_1000', {}).items()) or '—'
        lines.append(f"| {name} | {entry.get('score_kind', 'unspecified')} | {cost} |")
    lines.extend(['', 'Тип скора не доказывает калибровку вероятности компетенции; время и токены не являются денежной ценой.', ''])
    lines.extend(['', '| Метод | Подвыборка | Метрика ДИ | Знаменатель | Определение знаменателя | Группы | Валидные ресэмплы | Вырождение |',
                  '|---|---|---|---:|---|---:|---:|---|'])
    for name, entry in data['methods'].items():
        for title, metrics in [('Все', entry['metrics']), ('Банки', entry['subgroups']['banks']),
                               ('Прочие', entry['subgroups']['other'])]:
            for metric, diag in metrics.get('interval_diagnostics', {}).items():
                lines.append(f"| {name} | {title} | {metric} | {diag['denominator']} | {diag.get('denominator_definition', '—')} | {diag['n_groups']} | {diag['n_valid']} | {diag['degenerate']} |")
    for key, title in [('confirmatory_pairs', 'Подтверждающие сравнения Fβ (Holm)'),
                       ('exploratory_dictionary_pairs', 'Разведочные сравнения словаря')]:
        lines.extend(['', title, '', '| Пара | Статус | Разность / ДИ | p | p Holm |', '|---|---|---|---|---|'])
        for pair, record in data.get(key, {}).items():
            lines.append(f"| {pair} | {record['status']} | {_cell(record.get('diff_fbeta_ci'))} | {_cell(record.get('permutation', {}).get('pvalue'))} | {_cell(record.get('holm', {}).get('adjusted_pvalue'))} |")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"table-{number.replace('.', '-')}-metrics.md"
    path.write_text('\n'.join(lines), encoding='utf-8')
    return [path]
