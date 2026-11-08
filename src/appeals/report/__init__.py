"""Рисунки и таблицы из агрегатов; сырые данные не требуются."""

import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


def load_report(experiment, results_root):
    """Единая проверка источника и чтение нумерации из конфига эксперимента."""
    if Path(experiment).name != experiment or experiment in {'.', '..'}:
        raise ValueError('ожидалось имя эксперимента')
    result = json.loads((Path(results_root) / experiment / 'comparison.json').read_text(encoding='utf-8'))
    manifest = result['manifest']
    if manifest.get('data_source') not in {'synthetic', 'real'}:
        raise ValueError('неизвестный источник данных')
    if manifest['data_source'] == 'real' and manifest.get('bank_approved') is not True:
        raise ValueError('результаты должны быть согласованы с Банком до включения в отчёт')
    cfg = yaml.safe_load((REPO_ROOT / 'experiments' / 'configs' / f'{experiment}.yaml').read_text(encoding='utf-8'))
    return result, cfg['report'], manifest['data_source'] == 'synthetic'
