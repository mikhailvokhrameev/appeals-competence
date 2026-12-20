"""Рисунки и таблицы из агрегатов; сырые данные не требуются."""

import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


def load_report(experiment, results_root, report_config=None):
    """Единая проверка источника и чтение нумерации из конфига эксперимента."""
    if Path(experiment).name != experiment or experiment in {'.', '..'}:
        raise ValueError('ожидалось имя эксперимента')
    result = json.loads((Path(results_root) / experiment / 'comparison.json').read_text(encoding='utf-8'))
    _mask_inapplicable_mcnemar(result)
    manifest = result['manifest']
    if manifest.get('data_source') not in {'synthetic', 'real'}:
        raise ValueError('неизвестный источник данных')
    if manifest['data_source'] == 'real' and manifest.get('bank_approved') is not True:
        raise ValueError('результаты должны быть согласованы с Банком до включения в отчёт')
    if report_config is not None:
        return result, report_config, manifest['data_source'] == 'synthetic'
    cfg = yaml.safe_load((REPO_ROOT / 'experiments' / 'configs' / f'{experiment}.yaml').read_text(encoding='utf-8'))
    return result, cfg['report'], manifest['data_source'] == 'synthetic'


def _mask_inapplicable_mcnemar(value):
    """Normalize historical reports in memory without modifying their source."""
    if isinstance(value, dict):
        mc = value.get('mcnemar')
        if isinstance(mc, dict) and mc.get('independent_rows') is False:
            mc['pvalue'] = None
            mc['valid_group_evidence'] = False
            mc.setdefault('reason', 'historical_dependent_rows')
            if 'mcnemar_p' in value:
                value['mcnemar_p'] = None
        for child in value.values():
            _mask_inapplicable_mcnemar(child)
    elif isinstance(value, list):
        for child in value:
            _mask_inapplicable_mcnemar(child)
