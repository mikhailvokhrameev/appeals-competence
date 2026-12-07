"""Проверить общий расчёт exp1 на синтетике в исходных окружениях."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from traceback import extract_tb

import numpy as np
import pandas as pd

from appeals.config import load_settings
from appeals.experiments.exp3 import apply_three_way
from appeals.eval.routing import RoutingPolicy, apply_routing
from appeals.experiments.protocol import digest
from appeals.models.llm.client import FakeLLM
from check_exp1_grouped_freeze import PROJECT_ROOT, ROUTES, SNAPSHOTS, checked_seal, private_bundle, restore_checked_bundle
from freeze_exp1_grouped_dev import BASE_METHODS, FreezeError
from freeze_exp1_grouped_three_outcomes import POLICY_FILE, load_bound_policies
from score_exp1_grouped_base import SYNTHETIC_TEXTS


def combine_scores(methods, component_scores, records):
    """Apply the frozen direct and routed decisions to aligned component scores."""
    if set(component_scores) != SNAPSHOTS:
        raise FreezeError("отсутствуют оценки зафиксированных компонентов")
    scores = {name: np.asarray(values, dtype=float) for name, values in component_scores.items()}
    for name, values in scores.items():
        if (values.shape != (records,) or not np.isfinite(values).all()
                or ((values < 0) | (values > 1)).any()
                or (name == "all_cb" and not np.equal(values, 1).all())):
            raise FreezeError(f"{name}: получены некорректные оценки")
    results = {}
    for name, values in scores.items():
        threshold = methods[name]["threshold"]
        decisions = values.astype(int) if threshold is None else (values >= threshold).astype(int)
        results[name] = {"decisions": decisions.tolist()}
    for name, (first, second) in ROUTES.items():
        route = RoutingPolicy(**{key: float(value) for key, value in methods[name]["policy"].items()})
        first_scores = scores[first]
        routed = (first_scores >= route.low) & (first_scores < route.high)
        decisions = apply_routing(first_scores, scores[second], route)
        results[name] = {"decisions": decisions.tolist(), "routed": int(routed.sum())}
    return results


def run_base(base_python, base_source, protocol_hash):
    # The worker scores only the built-in synthetic fixture and never accepts row text.
    env = {**os.environ, "PYTHONPATH": str(base_source.resolve())}
    worker = Path(__file__).with_name("score_exp1_grouped_base.py")
    run = subprocess.run([str(base_python.absolute()), str(worker)], env=env, text=True,
                         stdout=subprocess.PIPE, timeout=300, check=True)
    result = json.loads(run.stdout)
    if (result["data"] != "synthetic" or result["records"] != len(SYNTHETIC_TEXTS)
            or result["fixture_hash"] != digest(SYNTHETIC_TEXTS)
            or result["protocol_hash"] != protocol_hash or set(result["methods"]) != set(BASE_METHODS)):
        raise FreezeError("базовый процесс использовал другой комплект или другой набор строк")
    return {name: item["scores"] for name, item in result["methods"].items()}


def score_three_outcomes(policies, scores):
    results = {}
    for name, scenarios in policies.items():
        stages = ROUTES.get(name, [name])
        matrix = np.column_stack([scores[stage] for stage in stages])
        results[name] = [
            {"x": policy.x, "y_max": policy.y_max, "decisions": apply_three_way(matrix, policy).tolist()}
            for policy in scenarios
        ]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-python", type=Path, required=True, help="интерпретатор базового dev")
    parser.add_argument("--base-source", type=Path, required=True, help="каталог src базового dev")
    args = parser.parse_args()
    try:
        settings = load_settings(PROJECT_ROOT / ".env")
        bundle, split = private_bundle(settings)
        seal = checked_seal(bundle / "protocol.json")
        with TemporaryDirectory() as cache:
            models, _ = restore_checked_bundle(
                bundle, split, replace(settings, cache_dir=Path(cache)),
                llm_only=True, require_matching_runtime=True,
            )
            scores = run_base(args.base_python, args.base_source, seal["protocol_hash"])
            records = len(SYNTHETIC_TEXTS)
            for name, model in models.items():
                model.client = FakeLLM(not_cb_words=["коммунальную службу"])
                scores[name] = model.predict_proba(SYNTHETIC_TEXTS, pd.DataFrame(index=range(records)))
            methods = combine_scores(seal["selection"]["methods"], scores, records)
            result = {"data": "synthetic", "records": records, "llm_transport": "fake", "methods": methods}
            policy_path = bundle / POLICY_FILE
            if policy_path.exists() or policy_path.is_symlink():
                result["three_outcomes"] = score_three_outcomes(load_bound_policies(bundle, seal), scores)
    except Exception as error:
        if type(error) is FreezeError:
            detail = str(error)
        else:
            frames = extract_tb(error.__traceback__)
            step = next((frame for frame in reversed(frames) if frame.filename == __file__), frames[0])
            detail = f"{type(error).__name__} в {step.name}, строка {step.lineno}"
        print(f"Общая проверка остановлена: {detail}.", file=sys.stderr)
        return 2
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
