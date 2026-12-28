"""Estimate the fixed zero-shot line on the saved reduced dev curve."""
import argparse
import fcntl
import hashlib
import json
import logging
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from openai import DefaultHttpxClient, OpenAI

from appeals.cli import REPO_ROOT, _load_data, _split
from appeals.config import load_settings
from appeals.data.load import data_hash
from appeals.eval.harness import _part, _predict
from appeals.eval.metrics import binary_metrics
from appeals.experiments.curve_run import _publish_new, synthetic_curve_data
from appeals.experiments.exp2 import fractional_train_sizes, prepare_learning_curve
from appeals.experiments.nested_cv import build_nested_folds
from appeals.models.llm.client import reply_vote, vote_share
from appeals.models.registry import build
from run_exp1_llm_exploratory import ExploratoryClient, SyntheticCompletions, build_prompt

LIMIT_BYTES = 12_288
REAL_LIMIT = 573
KEYS = ('repeat', 'fold', 'size', 'actual_size', 'validation_size')


def prepare(settings, synthetic):
    split_path = settings.data_dir / 'splits/exp1.json'
    baseline = json.loads((settings.data_dir / 'runs/exp2_reduced/learning_curve.json').read_text())
    cfg = baseline['config']
    if (cfg['split_name'] != 'exp1' or baseline['fake_backends'] != synthetic
            or baseline['data_source'] != ('synthetic' if synthetic else 'real')):
        raise ValueError('baseline scope mismatch')
    frame = synthetic_curve_data() if synthetic else _load_data(cfg, settings)
    digest = data_hash(frame)
    split = _split(cfg, frame, split_path, digest, create=False)
    if (digest, split.fingerprint(), split.seed) != (
            baseline['data_hash'], baseline['split_fingerprint'], baseline['seed']):
        raise ValueError('baseline data or split mismatch')
    dev = frame.set_index(frame.id.astype(str), drop=False).loc[split.dev_ids].copy()
    dev['group'] = dev.index.map(split.groups)
    folds = build_nested_folds(dev, seed=split.seed)
    prepared = prepare_learning_curve(
        dev, outer_folds=folds, train_sizes=fractional_train_sizes,
        selection_protocol=lambda _: None, seed=split.seed,
    )
    expected = {tuple(base[key] for key in KEYS) for base, _, _, _ in prepared.parts}
    if set(baseline['curves']) != {'all_cb', 'tfidf_lr', 'encoder_lr'}:
        raise ValueError('baseline methods mismatch')
    for method, points in baseline['curves'].items():
        actual = {tuple(point[key] for key in KEYS) for point in points}
        if actual != expected or len(points) != len(expected) or any(
                point['status'] != 'evaluated' or point['selected_spec']['method'] != method
                for point in points):
            raise ValueError('baseline points mismatch')
    validated_ids = {idx for _, _, val, _ in prepared.parts for idx in val.index}
    if validated_ids != set(dev.index) or not dev.index.is_unique:
        raise ValueError('validation coverage mismatch')
    return baseline, dev, prepared.parts


def baseline_predictions(baseline, parts, settings, *, encoder_device=None):
    results = {}
    for method, points in baseline['curves'].items():
        if encoder_device is not None and method != 'encoder_lr':
            continue
        by_key = {tuple(point[key] for key in KEYS): point for point in points}
        for base, train, val, _ in parts:
            key = tuple(base[field] for field in KEYS)
            point = by_key[key]
            spec = point['selected_spec']
            if encoder_device is not None:
                spec = {**spec, 'device': encoder_device}
            model = build(spec, settings)
            model.fit(*_part(train, train.index.tolist()))
            texts, labels, meta = _part(val, val.index.tolist())
            scores = _predict(model, texts, meta)
            if not np.isfinite(scores).all():
                raise ValueError('baseline scores incomplete')
            threshold = point['threshold']
            predictions = scores.astype(int) if threshold is None else scores >= threshold
            if binary_metrics(labels, predictions, baseline['beta'])['confusion_counts'] != point['confusion_counts']:
                raise ValueError(f'baseline reproduction mismatch for {method}')
            results.setdefault(key, {})[method] = predictions
    return results


def restore_baseline(folder, baseline, parts, settings, identity, *, verify_gpu=False):
    checkpoint = folder / 'baseline_predictions.json'
    fold_identity = hashlib.sha256(json.dumps([
        [base, val.index.tolist()] for base, _, val, _ in parts
    ], sort_keys=True).encode()).hexdigest()
    expected = {'baseline': identity, 'validation': fold_identity}
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if saved['identity'] != expected or len(saved['predictions']) != len(parts):
            raise ValueError('baseline predictions identity mismatch')
        predictions = {}
        for (base, _, val, _), row in zip(parts, saved['predictions'], strict=True):
            if set(row) != set(baseline['curves']) or any(
                    len(values) != len(val) or not np.isin(values, [0, 1]).all()
                    for values in row.values()):
                raise ValueError('invalid saved baseline predictions')
            predictions[tuple(base[field] for field in KEYS)] = {
                method: np.asarray(values) for method, values in row.items()
            }
    else:
        print('Проверка воспроизводимости базовых методов', flush=True)
        predictions = baseline_predictions(baseline, parts, settings)
        rows = [predictions[tuple(base[field] for field in KEYS)] for base, _, _, _ in parts]
        _publish_new(checkpoint, json.dumps({
            'identity': expected,
            'predictions': [{method: values.astype(int).tolist() for method, values in row.items()}
                            for row in rows],
        }).encode())
    if verify_gpu:
        gpu = baseline_predictions(baseline, parts, settings, encoder_device='cuda')
        if any(not np.array_equal(row['encoder_lr'], predictions[key]['encoder_lr'])
               for key, row in gpu.items()):
            raise ValueError('CPU and GPU baseline predictions differ')
        print('Поштучные прогнозы CPU и GPU совпали', flush=True)
    return predictions


class CurveClient(ExploratoryClient):
    slot = None

    def record(self, **event):
        super().record(slot=self.slot, **event)


def collect(client, messages, previous):
    # A recorded start reserves its slot even when the response was lost.
    started = set()
    completed = {}
    for event in previous:
        position, vote = slot = tuple(event['slot'])
        if not (0 <= position < len(messages) and 0 <= vote < 3):
            raise ValueError('attempt slot outside plan')
        if event['status'] == 'started':
            if slot in started or event['attempt'] != len(started) + 1:
                raise ValueError('invalid reservation')
            started.add(slot)
        elif slot not in started:
            raise ValueError('event without reservation')
        elif event['status'] == 'label':
            if slot in completed or event['label'] not in (0, 1, None):
                raise ValueError('invalid saved vote')
            completed[slot] = event['label']
    client.attempts = len(started)
    for position, group in enumerate(messages):
        for vote in range(3):
            client.slot = position, vote
            if client.slot in started:
                continue
            reply = client.complete(group, temperature=.7, run=vote, logprobs=False, max_tokens=64)
            label, reason = reply_vote(reply)
            client.record(status='label', label=label, reason=reason)
            completed[client.slot] = label
        if (position + 1) % 25 == 0:
            print(f'Обработано обращений: {position + 1} из {len(messages)}', flush=True)
    predictions = []
    for position in range(len(messages)):
        votes = [completed.get((position, vote)) for vote in range(3)]
        predictions.append(vote_share(votes))
    return predictions


def read_journal(journal):
    journal.seek(0)
    events = []
    offset = 0
    while line := journal.readline():
        if not line.endswith('\n'):
            # A torn final reservation cannot have been sent: sending follows fsync.
            # A torn response still has its earlier reservation in the journal.
            journal.truncate(offset)
            break
        events.append(json.loads(line))
        offset = journal.tell()
    return events


def compare(parts, predictions, labels_by_id, beta):
    points = []
    for base, _, val, _ in parts:
        key = tuple(base[field] for field in KEYS)
        scores = [labels_by_id[idx] for idx in val.index]
        keep = np.array([label is not None for label in scores])
        labels = val.label.to_numpy()[keep]
        models = {'llm_zero': np.asarray(scores, dtype=float)[keep] >= .5}
        models.update({method: values[keep] for method, values in predictions[key].items()})
        points.append({**base, 'status': 'evaluated' if keep.all() else 'incomplete', 'scored': int(keep.sum()),
                       'coverage': float(keep.mean()),
                       'metrics': {method: binary_metrics(labels, values, beta) if keep.all() else None
                                   for method, values in models.items()}})
    return points


def execute(args):
    settings = load_settings(Path('.env'), state_dir=args.state)
    if args.state is not None:
        settings = replace(settings, fake_backends=True)
    baseline, dev, parts = prepare(settings, args.state is not None)
    prompt = build_prompt(SyntheticCompletions())
    messages = [prompt._messages(text) for text in dev.text]
    oversized = sum(sum(len(m['content'].encode('utf-8')) for m in group) > LIMIT_BYTES for group in messages)
    attempts = 3 * len(messages)
    print(json.dumps({'unique_dev': len(messages), 'reusable': 0, 'oversized': oversized,
                      'max_attempts': attempts}), flush=True)
    if args.plan:
        return
    if oversized or (args.state is None and (attempts > REAL_LIMIT or settings.fake_backends)):
        raise ValueError('execution outside the approved profile')

    probe = None
    if args.admit_real:
        url, key, model = settings.require_llm()
        probe = json.loads((args.probe / 'deployment.json').read_text())
        if ((url, model, settings.llm_deployment_version) !=
                (probe['endpoint'], probe['model'], probe['version'])
                or not json.loads((args.probe / 'summary.json').read_text())['passed']):
            raise ValueError('deployment does not match the successful probe')

    folder = settings.data_dir / 'runs/exp2_reduced/llm_zero'
    if args.state is None and folder.resolve().is_relative_to(REPO_ROOT):
        raise ValueError('real results require protected storage outside the checkout')
    folder.mkdir(mode=0o700, exist_ok=True)
    if folder.stat().st_mode & 0o077:
        raise ValueError('results directory must be private')
    with (folder / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / 'result.json').exists():
            raise ValueError('result already exists')
        baseline_digest = hashlib.sha256(json.dumps(baseline, sort_keys=True).encode()).hexdigest()
        identity = {'split': baseline['split_fingerprint'], 'data': baseline['data_hash'],
                    'baseline': baseline_digest, 'timeout_seconds': 30,
                    'prompt': prompt.frozen_state(), 'temperature': prompt.temperature,
                    'prompt_seed': prompt.seed, 'max_input_bytes': LIMIT_BYTES,
                    'deployment': probe, 'limit': attempts}
        manifest = folder / 'manifest.json'
        if args.prepare_baseline:
            restore_baseline(folder, baseline, parts, settings, baseline_digest,
                             verify_gpu=args.verify_gpu)
            return
        if manifest.exists():
            if json.loads(manifest.read_text()) != identity:
                raise ValueError('resume identity mismatch')
        else:
            _publish_new(manifest, json.dumps(identity).encode())
        predictions = restore_baseline(folder, baseline, parts, settings, baseline_digest)
        with (folder / 'attempts.jsonl').open('a+') as journal:
            previous = read_journal(journal)
            if args.state is not None:
                client = CurveClient(SyntheticCompletions(), None, journal, attempts, LIMIT_BYTES)
                labels = collect(client, messages, previous)
            else:
                with OpenAI(base_url=url, api_key=key, timeout=30, max_retries=0,
                            http_client=DefaultHttpxClient(follow_redirects=False)) as sdk:
                    client = CurveClient(sdk.chat.completions, model, journal, attempts, LIMIT_BYTES)
                    labels = collect(client, messages, previous)
        points = compare(parts, predictions, dict(zip(dev.index, labels)), baseline['beta'])
        payload = pd.DataFrame(points).to_json(orient='records').encode()
        _publish_new(folder / 'result.json', payload)
        print(json.dumps({'points': len(points), 'attempts': client.attempts,
                          'scored': sum(label is not None for label in labels)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('--synthetic', action='store_true')
    mode.add_argument('--admit-real', action='store_true')
    mode.add_argument('--prepare-baseline', action='store_true')
    parser.add_argument('--verify-gpu', action='store_true')
    parser.add_argument('--state', type=Path)
    parser.add_argument('--probe', type=Path)
    args = parser.parse_args()
    if args.synthetic != (args.state is not None) or args.admit_real != (args.probe is not None):
        parser.error('synthetic requires --state and real admission requires --probe')
    if args.verify_gpu and not args.prepare_baseline:
        parser.error('--verify-gpu requires --prepare-baseline')
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    try:
        execute(args)
    except Exception as error:
        parser.exit(1, f'Эксперимент остановлен: {type(error).__name__}\n')


if __name__ == '__main__':
    main()
