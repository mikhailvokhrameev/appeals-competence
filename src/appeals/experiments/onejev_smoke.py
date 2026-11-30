"""Synthetic-only paired comparison using the common grouped dev selector."""
import json
import time
from pathlib import Path

from appeals.config import Settings
from appeals.eval.metrics import binary_metrics
from appeals.experiments.curve_run import synthetic_curve_data
from appeals.experiments.exp2 import GroupedSelectionProtocol
from appeals.experiments.nested_cv import build_nested_folds
from appeals.models.onejev import OneJevError


def execute(out: Path):
    out.mkdir(parents=True, exist_ok=False)
    result = {'status': 'started', 'data_source': 'synthetic', 'backends': 'fake',
              'label_rule': 'synthetic-curve-v1', 'beta': .5,
              'latency_conditions': {'batch_size': 1, 'warmup': 0,
                  'scope': 'outer validation prediction including client and fake backend; no training',
                  'interpretation': 'technical smoke only, not real model latency'}, 'folds': []}
    try:
        dev = synthetic_curve_data().iloc[:120].copy()
        dev['group'] = dev.index // 4
        dev.attrs['stage'] = 'dev'
        folds = build_nested_folds(dev, seed=42)
        settings = Settings(data_dir=out / '_state', cache_dir=out / '_state' / 'cache', fake_backends=True)
        selectors = {name: GroupedSelectionProtocol([spec], settings, beta=.5) for name, spec in {
            'onejev': {'method': 'onejev'},
            'llm_zero': {'method': 'llm_zero', 'scoring_mode': 'votes'},
        }.items()}
        for fold in folds:
            train = dev.iloc[fold['train_idx']]
            val = dev.iloc[fold['val_idx']]
            row = {'repeat': fold['repeat'], 'fold': fold['fold'], 'validation_size': len(val)}
            for name, selector in selectors.items():
                predictor = selector(train, folds=fold['inner_folds'])
                start = time.perf_counter()
                predictions = predictor.predict(val)
                seconds = time.perf_counter() - start
                row[name] = {'threshold': predictor.threshold, 'seconds': seconds,
                             'fbeta': binary_metrics(val.label, predictions, .5)['fbeta']}
            row['delta_fbeta'] = row['onejev']['fbeta'] - row['llm_zero']['fbeta']
            result['folds'].append(row)
        result['status'] = 'completed'
    except Exception as exc:
        result['status'] = 'failed'
        result['error'] = 'onejev backend failure' if isinstance(exc, OneJevError) else 'evaluation failure'
        raise
    finally:
        (out / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return out / 'summary.json'
