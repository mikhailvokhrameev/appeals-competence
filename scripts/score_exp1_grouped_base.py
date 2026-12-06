"""Проверить расчёт оценок базовых снимков в исходной среде на синтетике."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from traceback import extract_tb

import numpy as np
import pandas as pd

from appeals.config import load_settings
from appeals.experiments.protocol import digest
from check_exp1_grouped_freeze import PROJECT_ROOT, checked_seal, private_bundle, restore_checked_bundle
from freeze_exp1_grouped_dev import BASE_METHODS, FreezeError

SYNTHETIC_TEXTS = [
    "Банк начислил плату за обслуживание счёта. Прошу проверить условия договора.",
    "Прошу коммунальную службу отремонтировать фонарь во дворе дома.",
]


def score_base_batch(models, texts):
    """Вернуть в порядке входа скоры и затраты этого пакета для каждого метода."""
    meta = pd.DataFrame(index=range(len(texts)))
    batch = {}
    for name in BASE_METHODS:
        model = models[name]
        before = asdict(model.cost)
        scores = np.asarray(model.predict_proba(texts, meta), dtype=float)
        if (scores.shape != (len(texts),) or not np.isfinite(scores).all()
                or ((scores < 0) | (scores > 1)).any()):
            raise FreezeError(f"{name}: получены некорректные оценки")
        if name == "all_cb" and not np.equal(scores, 1).all():
            raise FreezeError("all_cb: контрольный метод должен возвращать 1")
        cost = {key: value - before[key] for key, value in asdict(model.cost).items()}
        batch[name] = {"scores": scores.tolist(), "cost": cost}
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        settings = load_settings(PROJECT_ROOT / ".env")
        bundle, split = private_bundle(settings)
        protocol_hash = checked_seal(bundle / "protocol.json")["protocol_hash"]
        with TemporaryDirectory() as cache:
            isolated = replace(settings, cache_dir=Path(cache))
            models, _ = restore_checked_bundle(
                bundle, split, isolated, base_only=True, require_matching_runtime=True,
            )
            result = score_base_batch(models, SYNTHETIC_TEXTS)
    except Exception as error:
        if type(error) is FreezeError:
            detail = str(error)
        else:
            frames = extract_tb(error.__traceback__)
            step = next((frame for frame in reversed(frames) if frame.filename == __file__), frames[0])
            detail = f"{type(error).__name__} в {step.name}, строка {step.lineno}"
        print(f"Расчёт остановлен: {detail}.", file=sys.stderr)
        return 2
    print(json.dumps({"data": "synthetic", "records": len(SYNTHETIC_TEXTS), "methods": result,
                      "protocol_hash": protocol_hash, "fixture_hash": digest(SYNTHETIC_TEXTS)}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
