"""Зафиксировать итоговый комплект exp1 после одного группового прохода dev."""

from __future__ import annotations

import argparse
from contextlib import closing
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import yaml
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from appeals.cli import REPO_ROOT
from appeals.data.split import Split
from appeals.eval.harness import _freeze_lock
from appeals.experiments.protocol import (
    artifact_identity, atomic_bytes, atomic_json, digest, freeze_protocol, runtime_identity,
    snapshot_model,
)
from appeals.models.registry import build
from collect_exp1_dev_votes import COMPONENTS, schedule, vote_contract
from fit_exp1_dev_policies import fit, load_encoder_scores, load_vote_scores
from run_exp1_llm_exploratory import MAX_OUTPUT_TOKENS, TEMPERATURE, VOTES, positive_int, prepare_dev

from appeals.experiments.grouped import BASE_METHODS, ROUTES, comparison_plan
BETA = 0.5


class FreezeError(ValueError):
    """Ошибка проверки, текст которой можно печатать в консоли."""


def check_routes(methods):
    for route, stages in ROUTES.items():
        if methods.get(route, {}).get("components") != stages:
            raise FreezeError(f"{route}: состав маршрута изменился")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def base_artifacts(run_dir, split, settings):
    models, protocols, methods, states = {}, {}, {}, {}
    for name in BASE_METHODS:
        state = read_json(run_dir / name / "dev.json")
        final = state["final_state"]
        source = Path(final["directory"]).resolve()
        if not source.is_relative_to((settings.data_dir / "frozen").resolve()):
            raise FreezeError(f"{name}: состояние вне защищённого каталога")
        if (source / "holdout-opened.json").exists():
            raise FreezeError(f"{name}: для базового dev уже открыт holdout")
        seal = read_json(source / "protocol.json")
        payload = {key: value for key, value in seal.items() if key != "protocol_hash"}
        model = (source / "model.pkl").read_bytes()
        expected = {"split": split.fingerprint(), "data": split.params["data_hash"],
                    "beta": BETA, "selected": state["selected_spec"]}
        if (seal["protocol_hash"] != final["protocol_hash"] or digest(payload) != seal["protocol_hash"]
                or any(seal["config"][key] != value for key, value in expected.items())
                or state["selected_spec"]["method"] != name
                or seal["artifacts"]["identity"]["fake"] is not False
                or seal["selection"]["threshold"] != state["threshold"]
                or hashlib.sha256(model).hexdigest() != seal["artifacts"]["snapshot_sha256"]):
            raise FreezeError(f"{name}: состояние и печать базового dev расходятся")
        models[name], protocols[name] = model, seal
        methods[name] = {"threshold": state["threshold"]}
        states[name] = state
    encoder = protocols["encoder_lr"]["artifacts"]["identity"]["encoder"]
    if encoder != artifact_identity(Path(settings.embedder_path)):
        raise FreezeError("артефакт эмбеддера изменился после базового dev")
    return models, protocols, methods, states


def vote_evidence(votes_dir, frame, split, settings, max_input_bytes):
    jobs, contracts = schedule(frame, split)
    del jobs
    url, _, model = settings.require_llm()
    backend = digest([url, model, settings.llm_deployment_version])
    compatible = vote_contract(split.fingerprint(), backend, contracts, max_input_bytes)
    with (votes_dir / "run.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        with closing(sqlite3.connect((votes_dir / "votes.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute("SELECT identity FROM contract").fetchall()
            if len(rows) != 1 or rows[0][0] not in compatible:
                raise FreezeError("промпты, бэкенд или лимит отличаются от сбора голосов")
        scores = load_vote_scores(votes_dir, split.fingerprint(), len(frame))
    return scores, rows[0][0], backend


def final_prompts(frame, split, settings, max_input_bytes):
    blobs, specs, states = {}, {}, {}
    texts, labels = frame["text"].tolist(), frame["label"].to_numpy()
    for name, template, shots in COMPONENTS:
        spec = {"method": name, "prompt": f"experiments/prompts/{template}.md",
                "k_shot": shots, "n_runs": VOTES, "scoring_mode": "votes",
                "temperature": TEMPERATURE, "max_tokens": MAX_OUTPUT_TOKENS, "seed": split.seed}
        model = build(spec, settings)
        model.fit(texts, labels, frame)
        if any(sum(len(item["content"].encode("utf-8")) for item in model._messages(text))
               > max_input_bytes for text in texts):
            raise FreezeError(f"{name}: финальный промпт превышает лимит на dev")
        blobs[name], specs[name], states[name] = snapshot_model(model), spec, model.frozen_state()
    return blobs, specs, states


def check_access(settings, split, *, resume_hash=None, reservation_directory=None,
                 additional_reservation=None):
    lock_dir = settings.data_dir / "locks"
    target = split.fingerprint(), split.params["data_hash"]
    reservation_key = digest([target[1], target[0]])
    allowed = {reservation_directory: resume_hash}
    if additional_reservation is not None:
        directory, protocol_hash = additional_reservation
        allowed[directory] = protocol_hash
    allowed_hashes = {value for value in allowed.values() if value is not None}
    for directory in (lock_dir / "reservations").glob(f"*/{reservation_key}"):
        if any((directory / name).exists() for name in ("reservation.json", "access.jsonl")):
            if (allowed.get(directory) is None
                    or not (directory / "reservation.json").is_file()
                    or read_json(directory / "reservation.json").get("protocol_hash") != allowed[directory]):
                raise FreezeError("для этого разбиения уже зарезервирован holdout")
    for path in lock_dir.glob("*.lock"):
        state = read_json(path)
        if ((state["split_fingerprint"], state["data_hash"]) == target
                and (resume_hash is None or state.get("protocol_hash") != resume_hash)):
            raise FreezeError("для этого разбиения уже зарезервирован holdout")
    log = lock_dir / "holdout_access.log"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            fields = line.split("\t")
            if (len(fields) != 6 or (tuple(fields[3:5]) == target
                    and fields[2] not in allowed_hashes)):
                raise FreezeError("журнал доступа требует проверки")


def freeze(frame, split, settings, votes_dir, policy_path, max_input_bytes, protocol):
    fingerprint = split.fingerprint()
    root = settings.data_dir.resolve() / "frozen"
    output = root / f"exp1-grouped-{fingerprint}"
    if root.resolve().is_relative_to(REPO_ROOT):
        raise FreezeError("каталог фиксации должен находиться вне репозитория")
    run_dir = settings.data_dir / "runs" / "exp1_base"
    with _freeze_lock(settings):
        if output.exists():
            # Reuse only the same frozen dev evidence, without refitting policies.
            seal = read_json(output / "protocol.json")
            config, artifacts = seal["config"], seal["artifacts"]
            check_routes(seal["selection"]["methods"])
            if (digest({key: value for key, value in seal.items() if key != "protocol_hash"})
                    != seal["protocol_hash"] or config["split"] != fingerprint
                    or config["data"] != split.params["data_hash"]
                    or config["max_input_bytes"] != max_input_bytes
                    or config.get("comparison") != comparison_plan(seal["selection"]["methods"], protocol)
                    or digest(read_json(policy_path)) != artifacts["policy_report"]):
                raise FreezeError("сохранённый комплект не соответствует dev")
            scores, contract, backend = vote_evidence(votes_dir, frame, split, settings, max_input_bytes)
            encoder, _ = load_encoder_scores(run_dir / "encoder_lr", fingerprint, frame.index.tolist(), BETA)
            if (contract != artifacts["votes_contract"] or backend != config["llm_backend"]
                    or digest({**{name: score.tolist() for name, score in scores.items()},
                               "encoder_lr": encoder.tolist()}) != artifacts["dev_scores"]):
                raise FreezeError("сохранённые оценки dev изменились")
            return
        check_access(settings, split)
        models, base_seals, methods, base_states = base_artifacts(run_dir, split, settings)
        scores, vote_contract, backend = vote_evidence(votes_dir, frame, split, settings, max_input_bytes)
        encoder_oof = run_dir / "encoder_lr" / "dev_oof.csv"
        oof_sha256 = hashlib.sha256(encoder_oof.read_bytes()).hexdigest()
        encoder, encoder_spec = load_encoder_scores(
            run_dir / "encoder_lr", fingerprint, frame.index.tolist(), BETA,
        )
        if encoder_spec != base_seals["encoder_lr"]["config"]["selected"]:
            raise FreezeError("OOF и финальный эмбеддинговый классификатор расходятся")
        policies = fit(frame["label"].to_numpy(dtype=int), scores, encoder, BETA)
        expected = {"stage": "dev_oof_tuning", "split_fingerprint": fingerprint,
                    "records": len(frame), "beta": BETA, "encoder_spec": encoder_spec, "methods": policies}
        if read_json(policy_path) != expected:
            raise FreezeError("подобранные политики расходятся с сохранёнными dev-оценками")

        blobs, specs, prompt_states = final_prompts(frame, split, settings, max_input_bytes)
        if (any(read_json(run_dir / name / "dev.json") != state for name, state in base_states.items())
                or hashlib.sha256(encoder_oof.read_bytes()).hexdigest() != oof_sha256):
            raise FreezeError("базовый dev изменился во время фиксации")
        models.update(blobs)
        specs.update({name: seal["config"]["selected"] for name, seal in base_seals.items()})
        for source in base_seals.values():
            declared = source["config"].get("experiment", {}).get("declared_protocol", {})
            if (declared.get("statistics") != protocol.get("statistics")
                    or declared.get("comparison_controls") != protocol.get("comparison_controls")):
                raise FreezeError("базовый dev и выбранный протокол сравнения расходятся")
        methods.update({name: {"threshold": policies[name]["threshold"]} for name, _, _ in COMPONENTS})
        methods.update({name: {"components": stages, "policy": policies[name]["policy"], "threshold": 0.5}
                        for name, stages in ROUTES.items()})
        current_runtime = runtime_identity()
        # Base snapshots are copied as bytes. Their own seals govern restoration.
        runtime_differences = {
            name: sorted(key for key in current_runtime if source["runtime"].get(key) != current_runtime[key])
            for name, source in base_seals.items()
        }
        seal = freeze_protocol(
            {"experiment": "exp1", "stage": "grouped_dev_freeze", "holdout_admitted": False,
             "split": fingerprint, "data": split.params["data_hash"], "beta": BETA, "specs": specs,
             "llm_backend": backend, "max_input_bytes": max_input_bytes,
             "comparison": comparison_plan(methods, protocol)},
            {"methods": methods, "prompts": prompt_states},
            {"snapshots": {name: hashlib.sha256(blob).hexdigest() for name, blob in models.items()},
             "base_protocols": {name: source["protocol_hash"] for name, source in base_seals.items()},
             "base_runtime_differences": runtime_differences,
             "votes_contract": vote_contract, "policy_report": digest(expected),
             "encoder_oof_sha256": oof_sha256,
             "dev_scores": digest({**{name: score.tolist() for name, score in scores.items()},
                                   "encoder_lr": encoder.tolist()})},
        )
        with TemporaryDirectory(dir=root) as temporary:
            bundle = Path(temporary) / "bundle"
            for name, blob in models.items():
                atomic_bytes(bundle / f"{name}.pkl", blob)
            for name, source in base_seals.items():
                atomic_json(bundle / f"{name}.protocol.json", source)
            atomic_json(bundle / "protocol.json", seal)
            bundle.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="приватный конфиг базового dev")
    parser.add_argument("--votes", type=Path, required=True, help="каталог завершённого сбора голосов")
    parser.add_argument("--policies", type=Path, required=True, help="приватный файл dev-policies.json")
    parser.add_argument("--max-input-bytes", type=positive_int, required=True, help="тот же лимит, что при сборе")
    args = parser.parse_args()
    votes_dir, policy_path = args.votes.resolve(), args.policies.resolve()
    if any(path.is_relative_to(REPO_ROOT) for path in (votes_dir, policy_path)):
        parser.error("укажите каталог голосов и файл политик вне репозитория")
    try:
        frame, fingerprint, settings = prepare_dev(SimpleNamespace(config=args.config, synthetic=False), None)
        split = Split.load(settings.data_dir / "splits" / "exp1.json")
        if fingerprint != split.fingerprint():
            raise FreezeError("разбиение изменилось при чтении")
        from appeals.config import load_experiment_config
        config = load_experiment_config(args.config)
        protocol_path = Path(config["protocol"])
        if not protocol_path.is_absolute():
            protocol_path = REPO_ROOT / protocol_path
        protocol = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
        freeze(frame, split, settings, votes_dir, policy_path, args.max_input_bytes, protocol)
    except Exception as error:
        detail = f" {error}" if type(error) is FreezeError else ""
        print(f"Фиксация остановлена: {type(error).__name__}.{detail}", file=sys.stderr)
        return 2
    print("Комплект зафиксирован в APPEALS_DATA_DIR/frozen/exp1-grouped-<отпечаток разбиения>.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
