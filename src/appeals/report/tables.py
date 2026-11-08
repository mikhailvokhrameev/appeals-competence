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
             '| Метод | Подвыборка | n | Точность | Полнота | Fβ | PR-AUC | Доля потока |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for name, entry in data['methods'].items():
        for title, metrics in [('Все', entry['metrics']), ('Банки', entry['subgroups']['banks']),
                               ('Прочие', entry['subgroups']['other'])]:
            cells = [_cell(metrics.get(k)) for k in ['precision', 'recall', 'fbeta', 'pr_auc', 'keep_share']]
            lines.append(f"| {name} | {title} | {metrics['n']} | " + ' | '.join(cells) + ' |')
    lines.extend(['', f"β = {data['beta']}; пороги выбраны на dev. Интервалы — групповой бутстреп.",
                  'Парные сравнения с выбранным ориентиром являются разведочными; поправка на множественность не применена.', ''])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"table-{number.replace('.', '-')}-metrics.md"
    path.write_text('\n'.join(lines), encoding='utf-8')
    return [path]
