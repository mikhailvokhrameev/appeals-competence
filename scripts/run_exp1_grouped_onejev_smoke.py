"""Freeze and extend a completed synthetic grouped experiment using fake OneJev."""

from argparse import ArgumentParser, Namespace
import fcntl
import json
from pathlib import Path
import sys

import numpy as np

from appeals import cli
from appeals.config import ConfigError, Settings, load_experiment_config
from appeals.data.load import data_hash
from appeals.eval.harness import HarnessError, _append_access, _metrics_with_ci
from appeals.eval.metrics import best_threshold
from appeals.eval.results import _clean, check_no_raw
from appeals.experiments.protocol import ProtocolError, atomic_json, digest, freeze_protocol, reserve_holdout
from appeals.models.onejev import OneJevError, synthetic_onejev
from compare_exp1_grouped_pairs import METHODS, compare_pairs
from freeze_exp1_grouped_dev import FreezeError
from render_grouped_holdout_results import render_grouped_holdout

CONFIG = cli.REPO_ROOT / 'experiments/configs/exp1_grouped_smoke.yaml'
RUN = 'onejev-extension'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def aligned_decisions(archive, holdout, split):
    manifest = archive['manifest']
    if (manifest['data_source'] != 'synthetic' or not manifest['complete']
            or manifest['split_fingerprint'] != split.fingerprint()
            or manifest['data_hash'] != split.params['data_hash']
            or set(archive['predictions']) != METHODS or set(archive['methods']) != METHODS):
        raise FreezeError('архив не соответствует завершённому синтетическому групповому проходу')
    ids = split.holdout_ids
    expected_ids = set(ids)
    expected_labels = holdout.label.tolist()
    expected_groups = [split.groups[row_id] for row_id in ids]
    decisions = {}
    for name, rows in archive['predictions'].items():
        by_id = {row['id']: row for row in rows}
        if len(by_id) != len(rows):
            raise FreezeError(f'{name}: дубли в прогнозах')
        if by_id.keys() - expected_ids:
            raise FreezeError(f'{name}: чужое обращение')
        if expected_ids - by_id.keys():
            raise FreezeError(f'{name}: пропуск прогноза')
        ordered = [by_id[row_id] for row_id in ids]
        if [row['label'] for row in ordered] != expected_labels:
            raise FreezeError(f'{name}: несовпадение меток')
        if [row['group'] for row in ordered] != expected_groups:
            raise FreezeError(f'{name}: несовпадение групп')
        if any(type(row['decision']) is not int or row['decision'] not in (0, 1) for row in ordered):
            raise FreezeError(f'{name}: недопустимое решение')
        decisions[name] = np.array([row['decision'] for row in ordered])
    return decisions


def protocol(cfg, archive, split, model, threshold):
    sources = (Path(__file__), Path(__file__).with_name('compare_exp1_grouped_pairs.py'))
    return freeze_protocol(
        {'stage': RUN, 'data_source': 'synthetic', 'backend': 'fake', 'split': split.fingerprint(),
         'config_hash': digest(cfg), 'comparison': archive['contract'],
         'holdout_budget_rows': len(split.holdout_ids), 'decision': 'score_gte_threshold'},
        {'threshold': threshold, 'model': model.frozen_state()},
        {'archive_hash': digest(archive), 'executor_hash': digest([path.read_text(encoding='utf-8') for path in sources])},
    )


def extend(out, settings, split, frame, holdout, package, archive, decisions, model):
    fingerprint, dhash = split.fingerprint(), split.params['data_hash']
    run_hash = package['protocol_hash']
    locks = settings.data_dir / 'locks'
    reservation = reserve_holdout(run_hash, dhash, fingerprint, locks / 'reservations' / RUN)
    status = 'failed'
    try:
        log = locks / 'holdout_access.log'
        key = [RUN, run_hash, fingerprint, dhash]
        entries = log.read_text().splitlines() if log.exists() else []
        if not any(line.split('\t')[1:5] == key for line in entries):
            _append_access(locks, RUN, run_hash, fingerprint, dhash, False)

        checkpoint = reservation.directory / 'scores.json'
        saved = read(checkpoint) if checkpoint.exists() else {'protocol_hash': run_hash, 'scores': []}
        scores = saved['scores']
        if (saved['protocol_hash'] != run_hash or len(scores) > len(holdout)
                or any(not 0 <= score <= 1 for score in scores)):
            raise FreezeError('оценки OneJev не соответствуют резервации')
        for text in holdout.text.iloc[len(scores):]:
            score, = model.predict_proba([text], None)
            scores.append(float(score))
            atomic_json(checkpoint, saved)

        scores = np.asarray(scores)
        threshold = package['selection']['threshold']
        decisions['onejev'] = scores >= threshold
        groups = np.array([split.groups[row_id] for row_id in split.holdout_ids])
        labels = holdout.label.to_numpy(dtype=int)
        contract = archive['contract']
        banks = holdout.banks.to_numpy(dtype=bool)

        def metrics(mask):
            return _metrics_with_ci(labels[mask], scores[mask], threshold, groups[mask],
                                    contract['beta'], contract['bootstrap'], split.seed)

        aggregate = _clean({
            **compare_pairs(labels, groups, decisions, contract, archive['confirmatory_pairs'],
                            seed=split.seed, dependent_rows=split.params.get('dependent_rows') is True),
            'manifest': {'data_source': 'synthetic', 'research_result': False, 'protocol_hash': run_hash},
            'methods': {**archive['methods'], 'onejev': {
                'metrics': metrics(np.ones(len(labels), dtype=bool)), 'score_kind': 'uncalibrated_score',
                'threshold_dev': threshold, 'coverage': 1.0,
                'subgroups': {'banks': metrics(banks), 'other': metrics(~banks)},
            }},
        })
        check_no_raw(aggregate, frame)
        atomic_json(out / RUN / 'metrics.json', aggregate)
        render_grouped_holdout(aggregate, out / RUN / 'comparison')
        status = 'results_written'
    finally:
        reservation.finish(status)


def execute(stage, out):
    cli._check_synthetic_output(out)
    state = out / '_state' / RUN
    state.mkdir(parents=True, mode=0o700, exist_ok=True)
    settings = Settings(data_dir=state.parent, cache_dir=state.parent / 'cache', fake_backends=True)
    with (state / 'lease').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cfg = load_experiment_config(CONFIG)
        cli._prepare_grouped_config(cfg)
        frame = cli._load_data(cfg, settings, synthetic=True)
        split = cli._split(cfg, frame, state.parent / 'splits' / f"{cfg['name']}.json",
                           data_hash(frame), create=False)
        by_id = frame.set_index('id')
        holdout = by_id.loc[split.holdout_ids]
        path, seal = state / 'historical.json', state / 'protocol.json'
        model = synthetic_onejev(settings)
        if stage == 'freeze' and not seal.exists():
            cli.compare_results(Namespace(experiment=str(CONFIG), data='synthetic', results_dir=out,
                                          sources=None), synthetic_archive=path)
            archive = read(path)
            aligned_decisions(archive, holdout, split)
            dev = by_id.loc[split.dev_ids]
            scores = model.predict_proba(dev.text.tolist(), None)
            threshold = best_threshold(dev.label.to_numpy(), scores, archive['contract']['beta'])
            atomic_json(seal, protocol(cfg, archive, split, model, threshold))
            return
        archive = read(path)
        decisions = aligned_decisions(archive, holdout, split)
        package = read(seal)
        if package != protocol(cfg, archive, split, model, package['selection']['threshold']):
            raise FreezeError('замороженная конфигурация дополнительного прохода изменилась')
        if stage == 'holdout':
            extend(out, settings, split, frame, holdout, package, archive, decisions, model)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze', 'holdout'])
    parser.add_argument('--out', type=Path, required=True, help='каталог завершённого синтетического cycle')
    args = parser.parse_args(argv)
    try:
        execute(args.stage, args.out)
    except (ConfigError, FreezeError, HarnessError, OneJevError, ProtocolError) as error:
        print(f'Синтетическое дополнение остановлено: {error}', file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f'Синтетическое дополнение остановлено ({type(error).__name__})', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
