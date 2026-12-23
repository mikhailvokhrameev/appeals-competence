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

from appeals.data.load import data_hash
from appeals.eval.bootstrap import mcnemar, paired_bootstrap_diff, paired_group_permutation, holm_adjust
from appeals.eval.harness import HarnessError, _metrics_with_ci
from appeals.eval.metrics import binary_metrics
from appeals.eval.results import _clean, _dumps, check_no_raw, write_results


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HarnessError("нет корректных агрегатов holdout для сравнения") from exc


CONFIRMATORY_PAIRS = (
    ('tfidf_lr', 'all_cb'), ('encoder_lr', 'all_cb'), ('encoder_lr', 'tfidf_lr'),
    ('llm_few', 'llm_zero'), ('cascade', 'cascade_first_stage'),
    ('cascade', 'cascade_verify_all'), ('hybrid', 'encoder_lr'), ('hybrid', 'llm_few'))


def comparison_family(pairs, assignments, labels, groups, *, beta, n_boot, n_permutations, seed, alpha=None):
    """Evaluate a declared family without selecting pairs from the observed results."""
    records, pvalues = {}, {}

    def statistic(prediction):
        return lambda idx: binary_metrics(labels[idx], prediction[idx], beta)['fbeta']

    for a, b in pairs:
        key = f'{a} vs {b}'
        if a not in assignments or b not in assignments:
            records[key] = {'status': 'unavailable'}
            pvalues[key] = 1.0
            continue
        pa, pb = assignments[a], assignments[b]
        ci = paired_bootstrap_diff(statistic(pa), statistic(pb), len(labels), groups,
                                   n_boot=n_boot, seed=seed, return_n_valid=True)
        test = paired_group_permutation(labels, pa, pb, groups, beta=beta,
                                        n_permutations=n_permutations, seed=seed)
        records[key] = {'status': 'evaluated', 'diff_fbeta_ci': list(ci[:3]),
                        'n_boot_valid': ci[3], 'permutation': test}
        pvalues[key] = test['pvalue']
    if alpha is not None:
        correction = holm_adjust(pvalues, alpha)
        for key, entry in records.items():
            entry['holm'] = correction[key]
            entry['supports_fbeta_difference'] = bool(entry['status'] == 'evaluated'
                and entry['diff_fbeta_ci'][1] > 0 and correction[key]['reject'])
    return records


def grouped_comparison_family(
    pairs, decisions, labels, groups, comparison, *, beta: float, seed: int, dependent_rows: bool = False,
) -> dict:
    """Serialize one grouped holdout family with its own Holm correction.

    `confirmatory_pairs` records the frozen protocol, `exploratory_pairs` the remaining
    historical pairs, and `additional_exploratory_pairs` the OneJev extension.
    All three use the same record format.
    """
    assignments = {**decisions, **{alias: decisions[source]
                                   for alias, source in comparison["controls"].items()}}
    family = comparison_family(
        pairs, assignments, labels, groups, beta=beta,
        n_boot=comparison["bootstrap"], n_permutations=comparison["permutations"],
        seed=seed, alpha=comparison["alpha"],
    )
    return _grouped_pair_records(pairs, family, assignments, labels, groups, dependent_rows)


def _grouped_pair_records(pairs, family, assignments, labels, groups, dependent_rows):
    records = {}
    for first, second in pairs:
        key = f"{first} vs {second}"
        entry = family[key]
        records[key] = {
            "fbeta_difference_ci": entry["diff_fbeta_ci"],
            "n_boot_valid": entry["n_boot_valid"],
            "permutation": entry["permutation"],
            "mcnemar": mcnemar(labels, assignments[first], assignments[second],
                               groups=groups, dependent=dependent_rows),
            "holm": entry["holm"],
        }
    return _clean(records)


def _validate_comparison_contract(frozen, requested):
    if frozen != requested:
        raise HarnessError('comparison protocol changed after freeze')


def _cascade_control_sources(manifests, declarations, identities=None):
    """Reuse only declared all-row controls with complete matching frozen contracts."""
    from appeals.models.registry import resolve_spec
    cascade = manifests.get('cascade', {}).get('selected_spec', {})
    sources = {}
    allowed_components = {'first_stage_spec', 'second_stage_spec'}
    for alias, declaration in declarations.items():
        if (not isinstance(declaration, dict) or set(declaration) != {'component', 'source'}
                or declaration['component'] not in allowed_components):
            raise HarnessError('invalid comparison control declaration')
        component, source = declaration['component'], declaration['source']
        expected = cascade.get(component)
        actual = manifests.get(source, {}).get('selected_spec')
        if not expected or not actual:
            continue
        def canonical(spec):
            result = resolve_spec(spec)
            if result.get('method') == 'llm_verify':
                result['method'] = 'llm_zero'
            return result
        if canonical(expected) != canonical(actual):
            continue
        if identities is not None:
            left, right = identities.get('cascade'), identities.get(source)
            if not left or not right:
                continue
            # Full endpoint/deployment/type identity and runtime, independent of
            # model snapshot bytes and method-specific external-file key paths.
            keys = ('runtime', 'fake', 'llm')
            if any(left.get(k) != right.get(k) for k in keys):
                continue
        sources[alias] = source
    return sources


def compare(results_dir: Path, holdout_scores: dict[str, pd.DataFrame], df, split, *,
            beta: float = .5, beta_robustness=(.25, 1.), n_boot: int = 2000, n_permutations: int = 99999, comparison_protocol=None, dependent_rows: bool = False, grouped_routes=None, three_way=None,
            synthetic_archive: Path | None = None) -> dict:
    """Сравнить методы на одном holdout; записать comparison.json и сводные metrics/manifest.

    По умолчанию манифест и порог читаются из `<results_dir>/<method>/holdout/`.
    Для результатов разных конфигов CLI передаёт `frame.attrs['result_dir']`: fingerprints
    всё равно обязаны совпасть с данными и split. ID выравниваются, дубли/пропуски запрещены.
    """
    if len(holdout_scores) < 2:
        raise HarnessError("для сравнения нужны хотя бы два метода")
    betas = [float(beta), *map(float, beta_robustness)]
    if any(not np.isfinite(b) or b <= 0 for b in betas) or n_boot < 1 or n_permutations < 1:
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
    dependent_rows = dependent_rows or split.params.get('dependent_rows') is True
    group_of = split.groups
    groups = np.array([group_of[i] for i in split.holdout_ids])
    banks = rows.banks.astype(bool).to_numpy()
    requested_contract = comparison_protocol or {
        'n_boot': n_boot, 'n_permutations': n_permutations,
        'beta_robustness': list(beta_robustness), 'pairs': [list(p) for p in CONFIRMATORY_PAIRS],
        'controls': {}, 'alpha': .05, 'correction': 'holm'}
    if (requested_contract['n_boot'] != n_boot or requested_contract['n_permutations'] != n_permutations
            or requested_contract.get('alpha') != .05 or requested_contract.get('correction') != 'holm'):
        raise HarnessError('unsupported comparison protocol')
    methods, manifests, predictions, sources, identities = {}, {}, {}, set(), {}
    for name, frame in sorted(holdout_scores.items()):
        directory = Path(frame.attrs.get('result_dir', root / name / 'holdout'))
        manifest, saved = _read(directory / 'manifest.json'), _read(directory / 'metrics.json')
        selection = None
        if manifest.get('protocol_hash'):
            from appeals.experiments.protocol import digest
            seal = frame.attrs.get('frozen_protocol')
            if (not seal or digest({k: v for k, v in seal.items() if k != 'protocol_hash'}) != manifest['protocol_hash']
                    or seal.get('protocol_hash') != manifest['protocol_hash']):
                raise HarnessError('frozen comparison protocol integrity failure')
            from appeals.experiments.protocol import public_protocol
            public = public_protocol(seal)
            if (manifest.get('selected_spec') != seal['config'].get('selected')
                    or any(manifest.get(k) != v for k, v in public.items())):
                raise HarnessError('frozen execution contract differs from holdout manifest')
            _validate_comparison_contract(seal['config'].get('comparison'), requested_contract)
            selection = seal['selection']
            if (saved.get('threshold') != selection['threshold']
                    or manifest.get('score_kind') != selection['frozen']['score_kind']):
                raise HarnessError('frozen selection contract differs from holdout results')
            identities[name] = seal['artifacts']['identity']
        elif (grouped_routes and name in grouped_routes and manifest.get('data_source') == 'synthetic'
              and manifest.get('components') == grouped_routes[name]['components']):
            if manifest.get('score_kind') != 'decision' or saved.get('threshold') is not None:
                raise HarnessError(f'holdout {name}: invalid grouped decisions')
        elif comparison_protocol is not None:
            raise HarnessError('missing frozen comparison protocol')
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
            frozen_threshold = selection['threshold'] if selection is not None else saved['threshold']
            threshold = None if frozen_threshold is None else float(frozen_threshold)
        except (ValueError, TypeError, KeyError) as exc:
            raise HarnessError("некорректные оценки или порог dev") from exc
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() or (threshold is not None and not np.isfinite(threshold)):
            raise HarnessError("оценки должны быть в [0; 1], порог dev — конечным")
        score_kind = selection['frozen']['score_kind'] if selection is not None else manifest.get('score_kind')
        if score_kind == 'decision':
            threshold = None
        if threshold is None and not np.isin(p, [0, 1]).all():
            raise HarnessError("двоичные решения должны быть 0 или 1")
        predictions[name] = (p, p.astype(int) if threshold is None else p >= threshold)
        manifests[name] = manifest
        costs = manifest.get('cost_per_item', {})
        # Фиксированная сетка: в отчёт не переносим оценки отдельных обращений.
        curve = ([binary_metrics(y, pred, beta) for pred in (np.ones(len(y), dtype=int), p.astype(int), np.zeros(len(y), dtype=int))]
                 if threshold is None else [binary_metrics(y, p >= t, beta) for t in np.linspace(0, 1, 101)])
        methods[name] = {'threshold_dev': threshold,
                         'score_kind': manifest.get('score_kind', 'unspecified'),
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

            summaries[name] = {'score_kind': methods[name]['score_kind'],
                               'metrics': evaluate(np.ones(len(y), dtype=bool)),
                               'subgroups': {'banks': evaluate(banks), 'other': evaluate(~banks)}}
        best = max(sorted(summaries), key=lambda m: summaries[m]['metrics']['fbeta'][0])
        pairs = {}
        for name in sorted(summaries):
            if name == best:
                continue
            def statistic(method):
                pred = predictions[method][1]
                return lambda idx: binary_metrics(y[idx], pred[idx], b)['fbeta']
            diff = paired_bootstrap_diff(statistic(best), statistic(name), len(y), groups,
                                         n_boot=n_boot, seed=split.seed, return_n_valid=True)
            mc = mcnemar(y, predictions[best][1], predictions[name][1], groups=groups, dependent=dependent_rows)
            pairs[f'{best} vs {name}'] = {'mcnemar_p': mc['pvalue'], 'b': mc['b'], 'c': mc['c'],
                                         'diff_fbeta_ci': list(diff[:3]), 'n_boot_valid': diff[3],
                                         'permutation': paired_group_permutation(y, predictions[best][1], predictions[name][1], groups, beta=b, n_permutations=n_permutations, seed=split.seed),
                                         'mcnemar': {**mc,
                                                     'error_rate_difference_a_minus_b': (mc['c'] - mc['b']) / len(y),
                                                     'metric': 'error_rate'}}
        return {'beta': b, 'best_by_fbeta': best, 'methods': summaries, 'pairs': pairs}

    result = view(beta)
    for name in methods:
        result['methods'][name].update(methods[name])
    result['robustness'] = {str(float(b)): view(b) for b in beta_robustness}
    control_sources = _cascade_control_sources(manifests, requested_contract['controls'], identities if identities else None)
    if grouped_routes and 'cascade' in grouped_routes:
        first, second = grouped_routes['cascade']['components']
        for alias, declaration in requested_contract['controls'].items():
            expected = {'first_stage_spec': first, 'second_stage_spec': second}
            if declaration['source'] == expected[declaration['component']]:
                control_sources[alias] = declaration['source']
    for alias, source in control_sources.items():
        predictions[alias] = predictions[source]
    result['control_sources'] = control_sources
    assignments = {name: pair[1] for name, pair in predictions.items()}
    result['confirmatory_pairs'] = comparison_family(
        requested_contract['pairs'], assignments, y, groups, beta=beta, n_boot=n_boot,
        n_permutations=n_permutations, seed=split.seed, alpha=.05)
    result['descriptive_ranking'] = sorted(methods, key=lambda n: -result['methods'][n]['metrics']['fbeta'][0])
    result['inference'] = 'prespecified_family_holm'
    result['limitations'] = ['Independent original groups and paired exchangeability required.',
                            'No population quality guarantee; nonsignificance is not equivalence.',
                            'Beta robustness keeps final predictions fixed; no holdout retuning.']
    manifest = {'data_hash': dhash, 'split_fingerprint': fingerprint, 'seed': split.seed, 'beta': beta,
                'data_source': next(iter(sources)), 'research_result': sources == {'real'},
                'n_boot': n_boot, 'n_permutations': n_permutations, 'alpha': .05,
                'resampling_parameters_require_pre_holdout_freeze': True,
                'bank_approved': all(m.get('bank_approved') is True for m in manifests.values()),
                'method_config_hashes': {n: m.get('config_hash') for n, m in manifests.items()}}
    if grouped_routes:
        if any(pair['status'] != 'evaluated' for pair in result['confirmatory_pairs'].values()):
            raise HarnessError('compare: неполная семья парных сравнений')
        component_costs = [entry['cost_per_1000'] for name, entry in methods.items()
                           if name not in grouped_routes]
        result['shared_component_cost_per_1000'] = {
            key: sum(cost[key] for cost in component_costs)
            for key in set.intersection(*(set(cost) for cost in component_costs))
        }
        result['routing_policies'] = grouped_routes
        result['three_outcomes'] = three_way
        manifest['complete'] = True
        manifest['comparison_protocol'] = requested_contract
    result['manifest'] = manifest
    if synthetic_archive is not None:
        if sources != {'synthetic'} or not grouped_routes:
            raise HarnessError('архив для синтетического дополнения требует групповой прогон с заглушками')
        from appeals.experiments.protocol import atomic_json

        contract = {
            'methods': sorted(methods), 'pairs': requested_contract['pairs'], 'controls': control_sources,
            'beta': beta, 'bootstrap': n_boot, 'permutations': n_permutations,
            'alpha': requested_contract['alpha'], 'correction': requested_contract['correction'],
        }
        original = _grouped_pair_records(
            contract['pairs'], result['confirmatory_pairs'], assignments, y, groups, dependent_rows,
        )
        cohort = [dict(id=row_id, label=int(label), group=group)
                  for row_id, label, group in zip(split.holdout_ids, y, groups.tolist(), strict=True)]
        atomic_json(synthetic_archive, _clean({
            'manifest': manifest, 'contract': contract, 'confirmatory_pairs': original,
            'predictions': {name: [{**row, 'decision': int(decision)}
                                   for row, decision in zip(cohort, predictions[name][1], strict=True)]
                            for name in methods},
            'methods': {
                name: {**{key: result['methods'][name][key] for key in ('metrics', 'subgroups', 'score_kind')},
                       'coverage': 1.0}
                for name in methods
            },
        }))
        return _clean(result)
    check_no_raw(result, df)
    write_results(root, result, df)
    # Строгий JSON и значения None для вырожденных интервалов — как в write_results.
    serialized = _dumps(result) + '\n'
    from appeals.experiments.protocol import atomic_bytes
    atomic_bytes(root / 'comparison.json', serialized.encode('utf-8'))
    return json.loads(serialized)
