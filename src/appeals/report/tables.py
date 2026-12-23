"""Markdown-таблицы метрик и подгрупп из агрегатов эксп. 1."""

from pathlib import Path

from appeals.report import REPO_ROOT, load_report


def _cell(value):
    if isinstance(value, list):
        return ' / '.join('—' if v is None else f'{v:.3f}' for v in value)
    return '—' if value is None else f'{value:.3f}'


def build_tables(experiment: str, *, results_root=REPO_ROOT / 'experiments/results',
                 out=REPO_ROOT / 'docs/chapter1/generated', report_config=None) -> list[Path]:
    data, config, synthetic = load_report(experiment, results_root, report_config)
    number = config['tables']['metrics']
    lines = [f'Таблица {number} — Качество методов (оценка / границы 95 % ДИ)', '',
             *(['**СИНТЕТИКА — проверка контура; числа не являются результатами исследования.**', ''] if synthetic else []),
             '| Метод | Подвыборка | n | Точность | Полнота | Fβ | Average precision | Доля потока | Accuracy | macro-F1 | P₀ / R₀ / F1₀ | P₁ / R₁ / F1₁ | TP / FP / FN / TN |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|']
    for name, entry in data['methods'].items():
        for title, metrics in [('Все', entry['metrics']), ('Банки', entry['subgroups']['banks']),
                               ('Прочие', entry['subgroups']['other'])]:
            metrics = dict(metrics)
            metrics.setdefault('average_precision', metrics.get('pr_auc'))
            cells = [_cell(metrics.get(k)) for k in ['precision', 'recall', 'fbeta', 'average_precision', 'keep_share']]
            cells.extend(_cell(metrics.get(key)) for key in ('accuracy', 'macro_f1'))
            for key in ('class_0', 'class_1'):
                cells.append(' / '.join(_cell(metrics.get(key, {}).get(k)) for k in ('precision', 'recall', 'f1')))
            cells.append(' / '.join(str(metrics.get('confusion_counts', {}).get(k, '—')) for k in ('tp', 'fp', 'fn', 'tn')))
            lines.append(f"| {name} | {title} | {metrics['n']} | " + ' | '.join(cells) + ' |')
    lines.extend(['', f"β = {data['beta']}; пороги выбраны на dev. Интервалы — групповой бутстреп.",
                  'Выбранный по holdout ориентир — описательный; его пары разведочные. Подтверждающая семья: 8 заранее заданных пар, Holm, α = 0,05.',
                  'Вырожденный ДИ, включая [1; 1], не гарантирует качество потока. Пустая precision не определена. Average precision не является трапецеидальной площадью.',
                  'Average precision вычисляется по исходной оценке; для бинарных решений она характеризует только двухуровневое ранжирование. При отсутствии положительного класса показатель не определён.',
                  'МакНемар относится к частоте ошибок; обычное p-value неприменимо как групповое свидетельство при зависимых строках.', ''])
    lines.extend(['', '| Метод | Тип скора | Время, с | Сетевые попытки | Логические вызовы | Входные токены | Выходные токены |',
                  '|---|---|---:|---:|---:|---:|---:|'])
    for name, entry in data['methods'].items():
        cost = entry.get('cost_per_1000', {})
        calls = cost.get('llm_calls')
        cells = [_cell(cost.get(key)) for key in ('seconds', 'network_attempts', 'llm_calls')]
        for tokens, measured in [('tokens_in', 'calls_with_prompt_tokens'),
                                 ('tokens_out', 'calls_with_completion_tokens')]:
            reported = cost.get(measured)
            cells.append(f'{_cell(cost.get(tokens))} ({reported / calls:.1%})'
                         if calls and reported else '—')
        lines.append(f"| {name} | {entry.get('score_kind', 'unspecified')} | " + ' | '.join(cells) + ' |')
    lines.extend(['', 'Затраты приведены на 1000 обращений. Для токенов указана сумма по вызовам, для которых API сообщил соответствующее поле. В скобках приведена доля таких вызовов среди логических вызовов LLM.', ''])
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
    if data.get('routing_policies') and data.get('three_outcomes'):
        lines.extend(['', '| Метод | X | Y max | Keep | Cut | Review | Precision keep | Доля ЦБ среди cut |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for name, entries in data['three_outcomes'].items():
            for entry in entries:
                policy = entry['policy']
                values = [policy['x'], policy['y_max'], *(entry[key] for key in
                          ('keep', 'cut', 'review', 'precision_keep', 'cb_share_cut'))]
                lines.append(f"| {name} | " + ' | '.join(_cell(value) for value in values) + ' |')
    if data.get('routing_policies'):
        lines.extend(['', '| Метод | Нижняя граница | Верхняя граница | Порог второго этапа | Передано на второй этап | Логические вызовы при отдельном применении |',
                      '|---|---:|---:|---:|---:|---:|'])
        for name, entry in data['routing_policies'].items():
            policy = entry['policy']
            bounds = [str(policy[key]) for key in ('low', 'high', 'second_threshold')]
            lines.append(f"| {name} | " + ' | '.join(bounds) + f" | {entry['routes_to_second_stage']} | {entry['logical_calls_if_executed_separately']} |")
    if data.get('shared_component_cost_per_1000'):
        cost = data['shared_component_cost_per_1000']
        lines.extend(['', 'Общие затраты компонентов на 1000 обращений при совместном прогоне:',
                      '', '| Время, с | Логические вызовы | Сетевые попытки |', '|---:|---:|---:|',
                      '| ' + ' | '.join(_cell(cost.get(key)) for key in
                                        ('seconds', 'llm_calls', 'network_attempts')) + ' |', ''])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"table-{number.replace('.', '-')}-metrics.md"
    path.write_text('\n'.join(lines), encoding='utf-8')
    return [path]
