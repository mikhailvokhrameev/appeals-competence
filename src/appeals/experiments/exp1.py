"""Парное сравнение эксп. 1. Поштучные оценки остаются у автора, выход — агрегаты.

Лучший по точечной Fβ — описательный ориентир. Сравнения с ним после выбора на той же
выборке являются разведочными (без поправки на множественность), а не доказательством
превосходства. Изменение beta не меняет пороги, полученные на dev.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from appeals.data.groups import DEFAULT_THRESHOLD, near_duplicate_groups
from appeals.data.load import data_hash
from appeals.eval.bootstrap import mcnemar, paired_bootstrap_diff
from appeals.eval.harness import HarnessError, _metrics_with_ci
from appeals.eval.metrics import binary_metrics
from appeals.eval.results import _dumps, check_no_raw, write_results


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HarnessError("нет корректных агрегатов holdout для сравнения") from exc


def compare(results_dir: Path, holdout_scores: dict[str, pd.DataFrame], df, split, *,
            beta: float = .5, beta_robustness=(.25, 1.), n_boot: int = 2000) -> dict:
    """Сравнить методы на одном holdout; записать comparison.json и сводные metrics/manifest.

    По умолчанию манифест и порог читаются из `<results_dir>/<method>/holdout/`.
    Для результатов разных конфигов CLI передаёт `frame.attrs['result_dir']`: fingerprints
    всё равно обязаны совпасть с данными и split. ID выравниваются, дубли/пропуски запрещены.
    """
    if len(holdout_scores) < 2:
        raise HarnessError("для сравнения нужны хотя бы два метода")
    betas = [float(beta), *map(float, beta_robustness)]
    if any(not np.isfinite(b) or b <= 0 for b in betas) or n_boot < 1:
        raise HarnessError("beta и n_boot должны быть положительными")
    root = Path(results_dir)
    dhash, fingerprint = data_hash(df), split.fingerprint()
    if split.params.get("data_hash", dhash) != dhash:
        raise HarnessError("данные не соответствуют разбиению")
    by_id = df.set_index(df['id'].astype(str))
    if by_id.index.has_duplicates or not set(split.holdout_ids) <= set(by_id.index):
        raise HarnessError("данные не соответствуют составу отложенной выборки")
    rows = by_id.loc[split.holdout_ids]
    y = rows['label'].astype(int).to_numpy()
    all_groups = near_duplicate_groups(df.text.astype(str).tolist(),
                                      threshold=split.params.get('near_dup_threshold', DEFAULT_THRESHOLD))
    group_of = dict(zip(df.id.astype(str), all_groups))
    groups = np.array([group_of[i] for i in split.holdout_ids])
    banks = rows.banks.astype(bool).to_numpy()
    methods, manifests, predictions, sources = {}, {}, {}, set()
    for name, frame in sorted(holdout_scores.items()):
        directory = Path(frame.attrs.get('result_dir', root / name / 'holdout'))
        manifest, saved = _read(directory / 'manifest.json'), _read(directory / 'metrics.json')
        expected = {'data_hash': dhash, 'split_fingerprint': fingerprint, 'beta': beta}
        if any(manifest.get(k) != v for k, v in expected.items()):
            raise HarnessError("парное сравнение требует одинаковых данных, разбиения и beta dev")
        if manifest.get('scores_sha256') and frame.attrs.get('scores_sha256') != manifest['scores_sha256']:
            raise HarnessError('оценки не соответствуют манифесту holdout')
        source = manifest.get('data_source')
        if source not in {'real', 'synthetic'}:
            raise HarnessError("не указан источник данных сравниваемого прогона")
        sources.add(source)
        if saved.get('stage') != 'holdout' or saved.get('method') != name:
            raise HarnessError("ожидались агрегаты holdout соответствующего метода")
        if not {'id', 'score'} <= set(frame.columns):
            raise HarnessError("в оценках holdout нет обязательных столбцов")
        ids = frame.id.astype(str)
        if ids.duplicated().any() or set(ids) != set(split.holdout_ids):
            raise HarnessError("состав оценок отличается от holdout или содержит дубли")
        try:
            p = frame.set_index(ids).loc[split.holdout_ids, 'score'].to_numpy(dtype=float)
            threshold = float(saved['threshold'])
        except (ValueError, TypeError, KeyError) as exc:
            raise HarnessError("некорректные оценки или порог dev") from exc
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() or not np.isfinite(threshold):
            raise HarnessError("оценки должны быть в [0; 1], порог dev — конечным")
        predictions[name] = (p, p >= threshold)
        manifests[name] = manifest
        costs = manifest.get('cost_per_item', {})
        # Фиксированная сетка: в отчёт не переносим оценки отдельных обращений.
        curve = [binary_metrics(y, p >= t, beta) for t in np.linspace(0, 1, 101)]
        methods[name] = {'threshold_dev': threshold,
                         'cost_per_1000': {k: 1000 * float(v) for k, v in costs.items()},
                         'precision_keep_curve': [{'precision': r['precision'], 'keep_share': r['keep_share']}
                                                  for r in curve if r['keep_share'] > 0]}
    if len(sources) != 1:
        raise HarnessError("нельзя сравнивать реальные и синтетические прогоны")

    def view(b):
        summaries = {}
        for name, (p, _) in predictions.items():
            threshold = methods[name]['threshold_dev']

            def evaluate(mask):
                return _metrics_with_ci(y[mask], p[mask], threshold, groups[mask], b, n_boot, split.seed)

            summaries[name] = {'metrics': evaluate(np.ones(len(y), dtype=bool)),
                               'subgroups': {'banks': evaluate(banks), 'other': evaluate(~banks)}}
        best = max(sorted(summaries), key=lambda m: summaries[m]['metrics']['fbeta'][0])
        pairs = {}
        for name in sorted(summaries):
            if name == best:
                continue
            def statistic(method):
                pred = predictions[method][1]
                return lambda idx: (binary_metrics(y[idx], pred[idx], b)['fbeta']
                                    if y[idx].sum() else float('nan'))
            diff = paired_bootstrap_diff(statistic(best), statistic(name), len(y), groups,
                                         n_boot=n_boot, seed=split.seed, return_n_valid=True)
            mc = mcnemar(y, predictions[best][1], predictions[name][1])
            pairs[f'{best} vs {name}'] = {'mcnemar_p': mc['pvalue'], 'b': mc['b'], 'c': mc['c'],
                                         'diff_fbeta_ci': list(diff[:3]), 'n_boot_valid': diff[3],
                                         'supports_positive_difference': bool(diff[1] > 0 and mc['pvalue'] < .05)}
        return {'beta': b, 'best_by_fbeta': best, 'methods': summaries, 'pairs': pairs}

    result = view(beta)
    for name in methods:
        result['methods'][name].update(methods[name])
    result['robustness'] = {str(float(b)): view(b) for b in beta_robustness}
    result['inference'] = 'exploratory_selected_reference_unadjusted'
    manifest = {'data_hash': dhash, 'split_fingerprint': fingerprint, 'seed': split.seed, 'beta': beta,
                'data_source': sources.pop(), 'n_boot': n_boot,
                'bank_approved': all(m.get('bank_approved') is True for m in manifests.values()),
                'method_config_hashes': {n: m.get('config_hash') for n, m in manifests.items()}}
    result['manifest'] = manifest
    check_no_raw(result, df)
    write_results(root, result, df)
    # Строгий JSON и значения None для вырожденных интервалов — как в write_results.
    serialized = _dumps(result) + '\n'
    (root / 'comparison.json').write_text(serialized, encoding='utf-8')
    return json.loads(serialized)
