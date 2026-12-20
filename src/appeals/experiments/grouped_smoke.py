"""Route synthetic component checkpoints through the grouped experiment policies."""

from dataclasses import asdict
import hashlib
from io import BytesIO
import json

import numpy as np
import pandas as pd

from appeals.data.load import data_hash
from appeals.eval.harness import HarnessError, _metrics_with_ci
from appeals.eval.metrics import binary_metrics
from appeals.eval.results import _clean, write_results
from appeals.experiments.grouped import ROUTES, combine_scores, fit_route
from appeals.experiments.protocol import atomic_json, digest, runtime_identity


def _component_scores(state, components, ids, stage):
    scores, hashes = {}, {}
    score_file = 'dev_oof.csv' if stage == 'dev' else 'holdout_scores.csv'
    for component in components:
        try:
            content = (state / component / score_file).read_bytes()
            frame = pd.read_csv(BytesIO(content), dtype={'id': str}).set_index('id')
            if frame.index.has_duplicates or set(frame.index) != set(ids):
                raise HarnessError(f'{stage} {component}: оценки не покрывают разбиение')
            scores[component] = frame.loc[ids, 'score'].to_numpy()
            hashes[component] = hashlib.sha256(content).hexdigest()
        except (OSError, KeyError, ValueError) as err:
            raise HarnessError(f'{stage} {component}: ошибка чтения оценок') from err
    return scores, hashes


def publish_routes(cfg, df, split, state_root, out, routes, stage):
    ids = split.dev_ids if stage == 'dev' else split.holdout_ids
    rows = df.set_index('id').loc[ids]
    labels = rows.label.to_numpy()
    groups = np.array([split.groups[row_id] for row_id in ids])
    beta = float(cfg.get('beta', .5))
    n_boot = int(cfg.get('bootstrap', {}).get('n_boot', 2000))
    state = state_root / 'runs' / cfg['name']
    for name in routes:
        try:
            scores, hashes = _component_scores(state, ROUTES[name], ids, stage)
            directory = out / cfg['name'] / name / stage
            checkpoint = state / name / f'{stage}.json'
            context = {
                'split': split.fingerprint(), 'config': digest(cfg), 'runtime': runtime_identity(),
                'scores': hashes,
            }
            if stage == 'holdout':
                dev = json.loads((state / name / 'dev.json').read_text())
                context['dev'] = digest(dev)
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text())
                if saved['context'] != context or saved.get('checksum') != digest({
                        key: value for key, value in saved.items() if key not in ('checksum', 'exports')}):
                    raise HarnessError(f'{stage} {name}: сохранённый результат несовместим')
                if 'exports' not in saved:
                    write_results(directory, saved['payload'], df)
                    saved['exports'] = _exports(directory)
                    atomic_json(checkpoint, saved)
                manifest = json.loads((directory / 'manifest.json').read_text())
                if (saved['exports'] != _exports(directory)
                        or manifest.get('policy_hash') != digest(saved['policy'])):
                    raise HarnessError(f'{stage} {name}: сохранённый результат повреждён')
                print(f'{stage} {name}: совместимый результат сохранён -> {directory}')
                continue
            if stage == 'dev':
                first, second = (scores[x] for x in ROUTES[name])
                fitted = fit_route(labels, first, second, beta)
                policy = {k: v if np.isfinite(v) else str(v) for k, v in asdict(fitted).items()}
            else:
                policy = dev['policy']
            result = combine_scores({name: {'policy': policy}}, scores, len(ids))[name]
            decisions = np.asarray(result['decisions'])
            if stage == 'holdout':
                metrics = _metrics_with_ci(labels, decisions, None, groups, beta, n_boot, split.seed)
                banks = rows.banks.to_numpy(dtype=bool)
                subgroups = {
                    key: _metrics_with_ci(labels[mask], decisions[mask], None, groups[mask],
                                          beta, n_boot, split.seed)
                    for key, mask in (('banks', banks), ('other', ~banks))
                }
            else:
                metrics = binary_metrics(labels, decisions, beta)
                subgroups = {}
            payload = {
                'stage': stage, 'method': name, 'threshold': None, 'metrics': metrics,
                'routes_to_second_stage': result['routed'],
                'manifest': {'data_source': 'synthetic', 'score_kind': 'decision',
                             'split_fingerprint': context['split'], 'config_hash': context['config'],
                             'beta': beta, 'components': list(ROUTES[name]),
                             'policy_hash': digest(policy)},
            }
            if stage == 'holdout':
                payload['subgroups'] = subgroups
            saved = {'context': context, 'policy': policy, 'payload': payload}
            if stage == 'holdout':
                saved['decisions'] = decisions.tolist()
                payload['manifest']['data_hash'] = data_hash(df)
            saved = _clean(saved)
            saved['checksum'] = digest(saved)
            atomic_json(checkpoint, saved)
            write_results(directory, payload, df)
            saved['exports'] = _exports(directory)
            atomic_json(checkpoint, saved)
            fbeta = metrics['fbeta'][0] if stage == 'holdout' else metrics['fbeta']
            print(f'{stage} {name}: F-beta={fbeta:.3f} -> {directory}')
        except (OSError, KeyError, ValueError) as err:
            raise HarnessError(f'{stage} {name}: не удалось проверить или записать групповой результат') from err


def _exports(directory):
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ('manifest.json', 'metrics.json')}


def publish_three_way(cfg, df, split, state_root, names, stage):
    """Freeze three-outcome policies on dev and evaluate them from shared scores."""
    from appeals.experiments.exp3 import ThreeWayPolicy, _quality, apply_three_way, fit_three_way, flow_estimate

    registry = cfg.get('three_way_registry', {})
    ids = split.dev_ids if stage == 'dev' else split.holdout_ids
    labels = df.set_index('id').loc[ids, 'label'].to_numpy()
    state = state_root / 'runs' / cfg['name']
    for name in registry.get('methods', []):
        if name not in names:
            continue
        try:
            scores, hashes = _component_scores(state, ROUTES.get(name, [name]), ids, stage)
            matrix = np.column_stack(list(scores.values()))
            context = {'split': split.fingerprint(), 'config': digest(cfg), 'scores': hashes,
                       'runtime': runtime_identity()}
            path = state / name / f'three-way-{stage}.json'
            if stage == 'holdout':
                dev = json.loads((state / name / 'three-way-dev.json').read_text())
                context['dev'] = digest(dev)
            if path.exists():
                saved = json.loads(path.read_text())
                if saved['context'] != context or saved['checksum'] != digest(saved['results']):
                    raise HarnessError(f'{stage} {name}: несовместимые политики трёх исходов')
                continue
            if stage == 'dev':
                results = []
                for scenario in registry['scenarios']:
                    policy = fit_three_way(labels, matrix, **scenario).to_dict()
                    policy['boundaries'] = [[value if np.isfinite(value) else str(value)
                                             for value in pair] for pair in policy['boundaries']]
                    results.append(policy)
            else:
                results = []
                for item in dev['results']:
                    bounds = tuple(tuple(float(value) for value in pair) for pair in item['boundaries'])
                    policy = ThreeWayPolicy(**{**item, 'boundaries': bounds})
                    decisions = apply_three_way(matrix, policy)
                    shares = flow_estimate(decisions)['shares']
                    results.append({'policy': item, **shares, **_quality(labels, decisions)})
            results = _clean(results)
            atomic_json(path, {'context': context, 'results': results, 'checksum': digest(results)})
        except (OSError, KeyError, ValueError) as err:
            raise HarnessError(f'{stage} {name}: ошибка политик трёх исходов') from err
