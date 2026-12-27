"""Configuration-driven learning curve; fold results stay in private state."""
from __future__ import annotations

import json
import hashlib
import os
import random
import string
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from appeals.data.load import data_hash
from appeals.config import ConfigError
from appeals.eval.results import git_commit
from appeals.eval.selection import declared_candidates
from appeals.experiments.exp2 import (GroupedSelectionProtocol, evaluate_learning_curves,
                                      fractional_train_sizes, prepare_learning_curve)
from appeals.experiments.nested_cv import build_nested_folds
from appeals.experiments.protocol import runtime_identity


class CurveEligibilityError(ConfigError):
    """Safe aggregate diagnostics for infeasible folds."""


def _publish_new(path: Path, payload: bytes) -> None:
    """Publish a complete result atomically without replacing a competing run."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.curve-')
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def synthetic_curve_data() -> pd.DataFrame:
    """A fixed, generated corpus large enough for the declared nested CV."""
    rng = random.Random(20261022)
    rows = []
    for i in range(800):
        words = [''.join(rng.choices(string.ascii_lowercase, k=10)) for _ in range(8)]
        rows.append({'id': f'curve-synthetic-{i:04d}', 'text': ' '.join(words),
                     'outcome_code': 'synthetic', 'category': 'synthetic',
                     'banks': bool((i // 2) % 2), 'label': i % 2})
    frame = pd.DataFrame(rows)
    frame.attrs['label_rule_version'] = 'synthetic-curve-v1'
    return frame


def execute(config_path: Path, settings, *, synthetic: bool, probe_context_path: Path | None = None,
            plan: bool = False) -> Path | dict[str, int]:
    from appeals import cli

    from appeals.config import load_experiment_config
    cfg = load_experiment_config(config_path)
    protocol = yaml.safe_load(Path(cfg['protocol']).read_text(encoding='utf-8'))
    if 'curve_candidates' in cfg:
        if protocol.get('protocol_version') not in cfg['base_protocol_versions']:
            raise ConfigError('версия общего протокола не предусмотрена профилем кривой')
        overrides = cfg['curve_candidates']
        lr_methods = {'tfidf_lr', 'encoder_lr'}
        if set(overrides) != lr_methods or not lr_methods <= set(cfg['methods']):
            raise ValueError('reduced curve requires candidate grids for both LR methods')
        for name, candidates in overrides.items():
            protocol['methods'][name]['candidates'] = candidates
        protocol['curve_protocol_version'] = cfg['protocol_version']
    elif cfg.get('protocol_version') != protocol.get('protocol_version'):
        raise ValueError('protocol version mismatch')
    if plan and probe_context_path is not None:
        raise ValueError('curve planning does not use a probe context')
    if not synthetic and not plan and (cfg.get('execution_admitted') is not True or
                          protocol.get('execution_admitted') is not True):
        raise ConfigError('для реального прогона кривой требуется допуск автора')
    probe_context = None
    if probe_context_path is not None:
        from appeals.models.llm.preflight import load_research_context

        if synthetic:
            raise ValueError("--probe-context requires a real research run")
        probe_context = load_research_context(probe_context_path, settings)
        cfg["tokenizer_fingerprint"] = probe_context.tokenizer_fingerprint
        cfg["context_window"] = probe_context.context_window
    declaration = protocol['learning_curve']
    expected = {'data': 'dev_only_nested_group_cv', 'target_fractions': [.25, .5, .75, 1.0],
                'basis': 'ceil_fraction_of_each_outer_train_last_all_nested_whole_groups',
                'shared_outer_validation': True}
    if declaration != expected:
        raise ValueError('unsupported learning curve declaration')
    cv = protocol['cv_proposal']
    if (cv.get('outer_folds'), cv.get('outer_repeats'), cv.get('inner_folds'),
        cv.get('inner_repeats'), cv.get('grouped')) != (5, 3, 5, 1, True):
        raise ValueError('unsupported CV declaration')
    beta = float(cfg.get('beta', .5))
    if beta != protocol['primary_metric']['beta']:
        raise ValueError('beta conflicts with protocol')
    names = cfg['methods']
    if not isinstance(names, list) or not names or any(not isinstance(n, str) for n in names) or len(set(names)) != len(names):
        raise ValueError('distinct method names required')
    if plan and set(names) - {'all_cb', 'tfidf_lr', 'encoder_lr'}:
        raise ValueError('curve planning requires baseline methods')
    run_name = cfg['name']
    split_name = cfg['split_name']
    if any(not isinstance(n, str) or not n or Path(n).name != n or n in ('.', '..')
           for n in (run_name, split_name)):
        raise ValueError('invalid run or split name')
    path = settings.data_dir / 'runs' / run_name / 'learning_curve.json'
    if not plan and path.exists():
        raise ValueError('learning curve result already exists')
    def progress(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    if not plan:
        progress('Подготовка данных и проверка фолдов')
    grids = [declared_candidates(name, protocol) for name in names]
    if synthetic and settings.fake_backends:
        grids = cli._synthetic_artifacts(grids)
    df = synthetic_curve_data() if synthetic else cli._load_data(cfg, settings)
    digest = data_hash(df)
    split_path = settings.data_dir / 'splits' / f'{split_name}.json'
    if not synthetic and not split_path.is_file():
        raise ConfigError('для кривой требуется сохранённое разбиение эксперимента 1')
    split = cli._split(cfg, df, None if synthetic and plan else split_path, digest,
                       create=synthetic)
    dev = df.set_index(df['id'].astype(str), drop=False).loc[split.dev_ids].copy()
    dev['group'] = dev.index.map(split.groups)
    folds = build_nested_folds(dev, seed=split.seed)
    try:
        prepared = [prepare_learning_curve(
            dev, outer_folds=folds, train_sizes=fractional_train_sizes, seed=split.seed,
            selection_protocol=GroupedSelectionProtocol(grid, settings, seed=split.seed, beta=beta),
        ) for grid in grids]
    except ValueError as exc:
        if str(exc).startswith('ineligible learning curve sizes:'):
            raise CurveEligibilityError(' '.join(str(exc).splitlines())) from exc
        raise
    if plan:
        return evaluate_learning_curves(prepared, protocol=protocol, beta=beta, plan=True)

    progress('Подготовка расчёта кривой обучения')
    runtime = runtime_identity()
    from appeals.eval.harness import _private_identity
    identities = {name: _private_identity(grid[0], settings) for name, grid in zip(names, grids)}
    frames = evaluate_learning_curves(prepared, protocol=protocol, beta=beta,
                                      probe_context=probe_context, progress=progress)
    progress('Расчёт завершён, подготовка итогового JSON')
    result = {'data_source': 'synthetic' if synthetic else 'real', 'data_hash': digest,
              'split_fingerprint': split.fingerprint(), 'seed': split.seed, 'beta': beta,
              'config': cfg, 'protocol': protocol, 'git_commit': git_commit(),
              'lock_sha256': hashlib.sha256((cli.REPO_ROOT / 'uv.lock').read_bytes()).hexdigest(),
              'fake_backends': settings.fake_backends, 'candidate_grids': dict(zip(names, grids)),
              'runtime': runtime, 'method_identities': identities,
              'curves': {name: json.loads(frame.to_json(orient='records'))
                         for name, frame in zip(names, frames)}}
    payload = json.dumps(result, ensure_ascii=False, indent=2).encode('utf-8')
    progress('Запись итогового JSON')
    _publish_new(path, payload)
    return path
