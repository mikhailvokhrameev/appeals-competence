"""Prepare and run the protected nine-procedure nested comparison."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
import logging
import os
import subprocess
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from traceback import extract_tb
from types import SimpleNamespace

import numpy as np
import yaml

from appeals.cli import REPO_ROOT, _data_config, _load_labeled_data
from appeals.config import load_settings
from appeals.experiments.budget import nested_byte_envelope
from appeals.experiments.nested_api_plan import schedule_bytes
from appeals.experiments.nested_baselines import run_baselines
from appeals.experiments.nested_cache import digest
from appeals.experiments.nested_comparison import collect
from appeals.experiments.nested_llm import run_llm
from appeals.experiments.nested_onejev import run_onejev
from appeals.experiments.nested_plan import build_plan, load_profile
from appeals.experiments.nested_render import render
from appeals.experiments.nested_routing import run_routing
from appeals.experiments.protocol import artifact_identity, atomic_json, digest as evidence_digest, embedder_fingerprint
from appeals.models.embeddings import Embedder
from appeals.models.onejev import system_one_request
import prepare_onejev_dev as onejev_service


def private_path(root: Path, path: Path) -> Path:
    resolved = path.resolve()
    if resolved == root or not resolved.is_relative_to(root) or path.is_symlink():
        raise ValueError("путь должен находиться в защищённом каталоге")
    return resolved


def read_mapping(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("требуется документ с именованными полями")
    return value


def new_record(path: Path, value: dict) -> None:
    with TemporaryDirectory(dir=path.parent) as temporary:
        candidate = Path(temporary) / "record.json"
        atomic_json(candidate, value)
        path.hardlink_to(candidate)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def approval_matches(approval: dict, manifest: dict) -> bool:
    return (
        approval.get("execution_admitted") is True
        and approval.get("manifest_sha256") == digest(manifest)
        and all(isinstance(approval.get(key), str) and approval[key].strip()
                for key in ("author", "date", "reference"))
    )


@contextmanager
def execution_lock(root: Path, data_sha256: str):
    directory = root / ".nested-protected"
    directory.mkdir(mode=0o700, exist_ok=True)
    private_path(root, directory)
    lock = private_path(root, directory / f"{data_sha256}.lock")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield directory / f"{data_sha256}.json"


def gpu_identity() -> dict:
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("требуется одна доступная GPU")
    properties = torch.cuda.get_device_properties(0)
    return {
        "device": "cuda:0", "uuid": str(properties.uuid), "name": properties.name,
        "memory": properties.total_memory, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
    }


def service_environment(profile: dict, library: Path) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items()
           if key in {"PATH", "LANG", "LC_ALL", "CUDA_VISIBLE_DEVICES"}}
    return env | {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "NO_PROXY": "*", "no_proxy": "*",
        "QEV_DEBIAS": str(profile["engine"]["debias"]), "LD_LIBRARY_PATH": str(library),
    }


def verify_onejev_input(frame, plan, artifacts, profile, env) -> dict:
    """Check the pinned qev input gate with the local tokenizer, without fetching scores."""
    child = """
import json
import sys
from qev.llamacpp import LlamaCppEngine
from qev.prompt import DEFAULT_STYLE, render_question
from qev.schema import SystemOneRequest
from transformers import AutoTokenizer

engine = object.__new__(LlamaCppEngine)
engine.tokenizer = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)
engine.template_kwargs = {"enable_thinking": False}
engine.style = DEFAULT_STYLE
engine._media = []
longest = total = count = 0
for line in sys.stdin:
    request = SystemOneRequest.model_validate_json(line)
    branches = [render_question(key, question, style=engine.style) for key, question in request.questions.items()]
    prefix, suffixes = engine._prefix_and_suffix_ids(request.state, branches)
    longest = max(longest, len(prefix) + max(map(len, suffixes)))
    total = max(total, len(prefix) + sum(map(len, suffixes)))
    count += 1
print(json.dumps({"longest_branch": longest, "longest_request": total, "requests": count}))
"""
    if profile["engine"]["debias"] != 1 or profile["engine"]["enable_thinking"] is not False:
        raise ValueError("несовместимые настройки токенизации OneJev")
    requests = [
        json.dumps(system_one_request(text, *variant.split("/")), ensure_ascii=False)
        for text in dict.fromkeys(frame.text) for variant in plan["onejev_definitions"]
    ]
    completed = subprocess.run(
        [str(artifacts.qev_python), "-c", child, str(artifacts.tokenizer)], env=env,
        input="\n".join(requests) + "\n", text=True, capture_output=True, check=True,
    )
    counts = json.loads(completed.stdout)
    limits = profile["input"]
    if (counts["requests"] != len(requests)
            or counts["longest_branch"] > limits["max_branch_tokens"]
            or counts["longest_request"] > limits["max_request_tokens"]):
        raise ValueError("OneJev: вложенный dev превышает предел токенов")
    return counts


def prepare(args, root: Path, settings, run_dir: Path, *, probe_embedder: bool = False):
    evidence_path = private_path(root, args.evidence)
    evidence = read_mapping(evidence_path)
    if evidence.get("issue") != 104 or evidence.get("execution_admitted") is not False:
        raise ValueError("требуется закрытая запись предварительной проверки")
    sealed_evidence = {key: value for key, value in evidence.items() if key != "readiness_sha256"}
    if evidence.get("readiness_sha256") != evidence_digest(sealed_evidence):
        raise ValueError("изменилась запись предварительной проверки")
    previous = {}
    for key in ("offline_dev_plan", "api_synthetic_probe", "onejev_synthetic_gpu_probe"):
        item = evidence["evidence"][key]
        path = private_path(root, root / item["path"])
        content = path.read_bytes()
        if sha256(content).hexdigest() != item["sha256"]:
            raise ValueError("изменилась предварительная проверка")
        previous[key] = json.loads(content)
    if (previous["api_synthetic_probe"]["status"] != "synthetic_coverage"
            or previous["onejev_synthetic_gpu_probe"]["status"] != "passed"
            or previous["onejev_synthetic_gpu_probe"]["synthetic_only"] is not True):
        raise ValueError("нет результатов предварительных проб")

    data = _data_config(read_mapping(private_path(root, args.dev_config)), False)
    base = root / data["dir"]
    rule = private_path(root, base / data["rule"])
    for filename in data["labeled"]:
        private_path(root, base / filename)
    raw, profile = load_profile(REPO_ROOT, REPO_ROOT / "experiments/configs/nested_v1.yaml")
    frame = _load_labeled_data(data, base)
    plan = build_plan(REPO_ROOT, raw, profile, frame, rule)
    schedule, _ = schedule_bytes(plan, frame)
    prior = previous["offline_dev_plan"]
    probe = previous["api_synthetic_probe"]
    if (probe["identity"] != prior["identity"] or probe["plan_sha256"] != prior["plan_sha256"]
            or any(min(probe["checked_shapes"].get(shape) or [0]) < envelope["total"]
                   for shape, envelope in schedule["shape_envelopes"].items())):
        raise ValueError("синтетические пробы не покрывают формы расписания")
    backend = digest([settings.llm_base_url, settings.llm_model, settings.llm_deployment_version,
                      settings.llm_api_key])
    if (prior["identity"]["data_mode"] != "dev" or prior["identity"]["backend"] != backend
            or prior["identity"]["schedule_sha256"] != digest(schedule)
            or any(prior["identity"]["fingerprints"][key] != digest(plan[key])
                   for key in ("instructions", "llm_candidates", "onejev_definitions"))
            or any(prior["identity"]["fingerprints"][key] != plan[key]
                   for key in ("data_hash", "rule_hash", "split_hash", "config_hash"))):
        raise ValueError("план отличается от защищённой предварительной проверки")

    device = gpu_identity()
    embedder_path = Path(settings.embedder_path).resolve(strict=True)
    encoder = embedder_fingerprint(embedder_path)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if probe_embedder:
        with TemporaryDirectory(dir=root) as cache:
            vectors = Embedder(str(embedder_path), Path(cache), device=device["device"]).encode(
                ["Прошу разъяснить правила перевода.", "Прошу проверить ответ на жалобу."],
            )
            if vectors.ndim != 2 or vectors.shape[0] != 2 or not np.isfinite(vectors).all():
                raise ValueError("проверка эмбеддера не пройдена")

    onejev = read_mapping(onejev_service.PROFILE_PATH)
    if onejev != previous["onejev_synthetic_gpu_probe"]["profile"]:
        raise ValueError("профиль OneJev отличается от проверенного")
    local = args.onejev_root.resolve(strict=True)
    artifacts = SimpleNamespace(
        weights=local / onejev["weights"]["file"], tokenizer=local / "tokenizer",
        qev_python=local / "venv/bin/python", llama_server=local / f'llama-{onejev["engine"]["llama_cpp"]}' / "llama-server",
    )
    library = args.cuda_library.resolve(strict=True)
    env = service_environment(onejev, library)
    subprocess.run(
        [sys.executable, "-c",
         "import os, sys; from pathlib import Path; from types import SimpleNamespace; "
         "from prepare_onejev_dev import check_artifacts, PROFILE_PATH; import yaml; "
         "check_artifacts(SimpleNamespace(**{k: Path(v) for k, v in zip("
         "('weights', 'tokenizer', 'qev_python', 'llama_server'), sys.argv[1:], strict=True)}), "
         "yaml.safe_load(PROFILE_PATH.read_text()), os.environ)",
         *map(str, (artifacts.weights, artifacts.tokenizer, artifacts.qev_python, artifacts.llama_server))],
        cwd=REPO_ROOT, env=env | {"PYTHONPATH": os.pathsep.join(map(str, (REPO_ROOT / "src", Path(__file__).parent)))},
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    qev_packages = subprocess.check_output(
        [str(artifacts.qev_python), "-c",
         "import json; from importlib.metadata import distributions; "
         "print(json.dumps({d.name: d.version for d in distributions()}))"],
        env=env, stderr=subprocess.DEVNULL, text=True,
    )
    onejev_input = verify_onejev_input(frame, plan, artifacts, onejev, env)
    onejev_installation = {
        "configured_profile": digest(onejev),
        "paths_sha256": digest([str(local), str(library)]),
        "cuda_libraries": artifact_identity(library)["fingerprint"],
        "llama_distribution": artifact_identity(artifacts.llama_server.parent)["fingerprint"],
        "qev_python": artifact_identity(artifacts.qev_python.resolve(strict=True))["fingerprint"],
        "qev_packages": digest(json.loads(qev_packages)),
    }

    plan["kind"] = "protected_plan"
    plan["dependencies"] = {name: version(name) for name in plan["dependencies"]}
    plan["statistics"]["bootstrap"]["draws"] = 10_000
    for spec in plan["baseline_candidates"]["encoder_lr"]:
        spec.update(embedder_artifact=encoder, device=device["device"])
    for spec in plan["llm_candidates"]["llm_few"].values():
        if spec.get("example_selection") == "nearest":
            spec["embedder_artifact"] = encoder
    plan["artifacts"] = {"encoder": encoder, "llm_settings_sha256": backend, "onejev": digest(onejev_installation)}
    max_input_bytes = max(value["total"] for value in schedule["shape_envelopes"].values())
    manifest = {
        "kind": "protected_nested_profile", "issue": 104, "evidence_sha256": evidence["readiness_sha256"],
        "plan_sha256": digest(plan), "schedule_sha256": digest(schedule), "data_sha256": plan["data_hash"],
        "device": device, "max_input_bytes": max_input_bytes, "artifacts": plan["artifacts"],
        "onejev_runtime": onejev_installation, "onejev_input": onejev_input,
        "scenarios": plan["scenarios"], "empty_branch": profile["empty_branch"],
        "statistics": plan["statistics"],
        "entry_points": {path.name: sha256(path.read_bytes()).hexdigest()
                         for path in (Path(__file__), Path(onejev_service.__file__))},
        "run_directory_sha256": digest(str(run_dir)),
    }
    return manifest, plan, frame, onejev, artifacts, env


def run_comparison(run_dir, settings, prepared):
    manifest, plan, frame, profile, artifacts, env = prepared
    settings = replace(settings, data_dir=run_dir, cache_dir=run_dir / "cache", protected_nested=True,
                       embedder_path=str(Path(settings.embedder_path).resolve(strict=True)))
    if not (run_dir / "onejev").exists():
        with TemporaryDirectory(dir=run_dir) as service:
            service_dir = Path(service)

            def score(model, _data, _profile):
                run_onejev(plan, frame, service_dir, local=model, cache_directory=run_dir)
                return {"complete": True}

            service_result = onejev_service.run(artifacts, service_dir, None, profile, env, score=score)
            atomic_json(service_dir / "onejev" / "runtime.json", service_result)
            (service_dir / "onejev").rename(run_dir / "onejev")
    if not (run_dir / "baselines").exists():
        with TemporaryDirectory(dir=run_dir) as staging:
            pending = Path(staging) / "baselines"
            run_baselines(plan, frame, pending, settings=settings)
            pending.rename(run_dir / "baselines")
    with nested_byte_envelope(manifest["max_input_bytes"]):
        if not (run_dir / "llm").exists():
            run_llm(plan, frame, run_dir / "llm", settings=settings)
        if not (run_dir / "routing").exists():
            run_routing(plan, frame, run_dir / "routing", settings=settings)
    report = collect(plan, frame, run_dir)
    report["kind"] = "protected_nested_comparison"
    atomic_json(run_dir / "binary-comparison.json", report)
    if not (run_dir / "tables").exists():
        with TemporaryDirectory(dir=run_dir) as staging:
            pending = Path(staging) / "tables"
            render(report, pending, protected=True)
            pending.rename(run_dir / "tables")
    return report["status"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "verify", "run"))
    for name in ("dev-config", "evidence", "run-dir", "manifest", "onejev-root", "cuda-library"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--approval", type=Path)
    args = parser.parse_args()
    level = logging.root.manager.disable
    logging.disable(max(level, logging.CRITICAL))
    step = "параметры"
    try:
        settings = load_settings(REPO_ROOT / ".env")
        settings.require_llm()
        if settings.fake_backends:
            raise ValueError("исполнение с заглушками запрещено в защищённом режиме")
        root = settings.data_dir.resolve(strict=True)
        if (root.is_relative_to(REPO_ROOT) or root.stat().st_mode & 0o022
                or any((p / ".git").exists() for p in (root, *root.parents))):
            raise ValueError("требуется защищённый каталог вне Git")
        run_dir = private_path(root, args.run_dir)
        manifest_path = private_path(root, args.manifest)
        if manifest_path.is_relative_to(run_dir):
            raise ValueError("манифест хранится отдельно от каталога результатов")
        if args.stage == "prepare":
            if args.approval is not None or run_dir.exists() or manifest_path.exists():
                raise ValueError("подготовка требует новые выходные пути")
            step = "офлайн-проверка"
            observed, *_ = prepare(args, root, settings, run_dir, probe_embedder=True)
            new_record(manifest_path, observed)
            print("Закрытый манифест записан, вычисление оценок не начато.")
            return 0
        step = "авторский допуск"
        approved = read_mapping(manifest_path)
        approval = read_mapping(private_path(root, args.approval)) if args.approval else {}
        if not approval_matches(approval, approved):
            raise ValueError("требуется авторский допуск к манифесту")
        step = "сверка манифеста"
        prepared = prepare(args, root, settings, run_dir)
        if prepared[0] != approved:
            raise ValueError("изменился профиль запуска")
        if args.stage == "verify":
            print("Манифест и допуск сверены. Вычисление оценок не начато.")
            return 0
        step = "защищённое сравнение"
        with execution_lock(root, approved["data_sha256"]) as reservation:
            record = {"manifest_sha256": digest(approved), "approval_sha256": digest(approval)}
            if reservation.exists():
                if read_mapping(reservation) != record:
                    raise ValueError("набор уже зарезервирован для другого запуска")
            else:
                if run_dir.exists():
                    raise ValueError("требуется новый каталог результатов")
                new_record(reservation, record)
            run_dir.mkdir(mode=0o700, exist_ok=True)
            if run_dir.stat().st_mode & 0o077 or any(path.is_symlink() for path in run_dir.rglob("*")):
                raise ValueError("недопустимое состояние защищённого каталога результатов")
            status_path = run_dir / "status.json"
            if status_path.exists():
                status_record = read_mapping(status_path)
                if any(status_record.get(key) != value for key, value in record.items()):
                    raise ValueError("журнал результата относится к другому запуску")
            else:
                status_record = {}
            if status_record.get("status") in {"complete", "incomplete"}:
                print("Защищённое сравнение уже завершило вычисление.")
                return 0 if status_record["status"] == "complete" else 2
            atomic_json(run_dir / "status.json", {"status": "started", "time": now(), **record})
            status = run_comparison(run_dir, settings, prepared)
            atomic_json(run_dir / "status.json", {"status": status, "time": now(), **record})
        print("Защищённое сравнение завершило вычисление.")
        return 0 if status == "complete" else 2
    except Exception as error:
        # Remote exceptions can contain private text and gateway details.
        failure = extract_tb(error.__traceback__)[-1]
        print(f"Защищённая команда остановлена ({step}, {type(error).__name__}, "
              f"{Path(failure.filename).name}:{failure.lineno}).", file=sys.stderr)
        return 2
    finally:
        logging.disable(level)


if __name__ == "__main__":
    sys.exit(main())
