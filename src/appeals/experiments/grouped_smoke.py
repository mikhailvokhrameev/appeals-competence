"""Route synthetic component checkpoints through the grouped experiment policies."""

from dataclasses import asdict
import hashlib
from io import BytesIO
import json

import numpy as np
import pandas as pd

from appeals.eval.harness import HarnessError, _metrics_with_ci
from appeals.eval.metrics import binary_metrics
from appeals.eval.results import _clean, write_results
from appeals.experiments.grouped import ROUTES, combine_scores, fit_route
from appeals.experiments.protocol import atomic_json, digest, runtime_identity


def publish_routes(cfg, df, split, state_root, out, routes, stage):
    ids = split.dev_ids if stage == 'dev' else split.holdout_ids
    rows = df.set_index('id').loc[ids]
    labels = rows.label.to_numpy()
    groups = np.array([split.groups[row_id] for row_id in ids])
    beta = float(cfg.get('beta', .5))
    n_boot = int(cfg.get('bootstrap', {}).get('n_boot', 2000))
    score_file = 'dev_oof.csv' if stage == 'dev' else 'holdout_scores.csv'
    state = state_root / 'runs' / cfg['name']
    for name in routes:
        try:
            scores, hashes = {}, {}
            for component in ROUTES[name]:
                path = state / component / score_file
                content = path.read_bytes()
                hashes[component] = hashlib.sha256(content).hexdigest()
                frame = pd.read_csv(BytesIO(content), dtype={'id': str}).set_index('id')
                if frame.index.has_duplicates or set(frame.index) != set(ids):
                    raise HarnessError(f'{stage} {component}: оценки не покрывают разбиение')
                scores[component] = frame.loc[ids, 'score'].to_numpy()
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
                if saved['context'] != context:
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
            saved = _clean(saved)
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
