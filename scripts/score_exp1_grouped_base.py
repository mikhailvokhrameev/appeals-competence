"""Проверить расчёт оценок базовых снимков в исходной среде на синтетике."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import fcntl
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from traceback import extract_tb

import numpy as np
import pandas as pd

from appeals.config import load_settings
from appeals.experiments.protocol import digest, GROUPED_RESERVATION_NAME as RESERVATION_NAME
from check_exp1_grouped_freeze import PROJECT_ROOT, checked_seal, private_bundle, restore_checked_bundle
from freeze_exp1_grouped_dev import BASE_METHODS, FreezeError, read_json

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


def reserved_texts(settings, split, bundle_hash):
    request = json.load(sys.stdin)
    split_hash, data_hash = split.fingerprint(), split.params["data_hash"]
    directory = (settings.data_dir / "locks" / "reservations" / RESERVATION_NAME
                 / digest([data_hash, split_hash]))
    with (directory / "lease").open("r+b") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            state = read_json(directory / "reservation.json")
        else:
            raise FreezeError("нет активной общей резервации holdout")
    texts = request["texts"]
    binding = {"bundle": bundle_hash, "texts_sha256": digest(texts), "rows": len(split.holdout_ids)}
    if (state["status"] != "started" or state["split_hash"] != split_hash or state["data_hash"] != data_hash
            or state["protocol_hash"] != request["protocol_hash"] or state.get("base_request") != binding
            or not isinstance(texts, list) or len(texts) != binding["rows"]
            or not all(isinstance(text, str) for text in texts)):
        raise FreezeError("пакет базовых оценок не совпадает с резервацией")
    return texts, request["protocol_hash"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserved", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        settings = load_settings(PROJECT_ROOT / ".env")
        bundle, split = private_bundle(settings)
        protocol_hash = checked_seal(bundle / "protocol.json")["protocol_hash"]
        texts, run_hash = (reserved_texts(settings, split, protocol_hash)
                           if args.reserved else (SYNTHETIC_TEXTS, None))
        with TemporaryDirectory() as cache, redirect_stdout(sys.stderr):
            isolated = replace(settings, cache_dir=Path(cache))
            models, _ = restore_checked_bundle(
                bundle, split, isolated, base_only=True, require_matching_runtime=True,
            )
            result = score_base_batch(models, texts)
    except Exception as error:
        if type(error) is FreezeError:
            detail = str(error)
        else:
            frames = extract_tb(error.__traceback__)
            step = next((frame for frame in reversed(frames) if frame.filename == __file__), frames[0])
            detail = f"{type(error).__name__} в {step.name}, строка {step.lineno}"
        print(f"Расчёт остановлен: {detail}.", file=sys.stderr)
        return 2
    payload = {"data": "real" if args.reserved else "synthetic", "records": len(texts), "methods": result,
               "protocol_hash": protocol_hash, "fixture_hash": digest(texts)}
    if run_hash is not None:
        payload["reservation_hash"] = run_hash
    print(json.dumps(payload, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
