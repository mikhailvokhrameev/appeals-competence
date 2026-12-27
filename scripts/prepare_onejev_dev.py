"""Подготовить защищённый профиль OneJev на полном сохранённом dev эксперимента 1."""

from __future__ import annotations

import argparse
import csv
import ctypes
from hashlib import file_digest
import http.client
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from traceback import extract_tb

import numpy as np
import yaml

from appeals.cli import REPO_ROOT
from appeals.config import load_settings
from appeals.data.split import Split
from appeals.eval.metrics import best_threshold
from appeals.experiments.protocol import atomic_json, digest
from appeals.models.onejev import OneJev, system_one_request
from run_exp1_llm_exploratory import prepare_dev

PROFILE_PATH = REPO_ROOT / "experiments/configs/exp1_onejev.yaml"
WARMUP = "Банк не ответил на моё обращение о платеже. Прошу проверить соблюдение правил."


def check_artifacts(args, profile, env):
    weights, tokenizer, engine = (profile[key] for key in ("weights", "tokenizer", "engine"))
    expected = {args.weights: weights["sha256"], args.llama_server: engine["llama_server_sha256"]}
    expected.update({args.tokenizer / name: sha for name, sha in tokenizer["files"].items()})
    for path, sha in expected.items():
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError("артефакт отличается от профиля")
    if {path.name for path in args.tokenizer.iterdir()} - (set(tokenizer["files"]) | {"revision"}):
        raise ValueError("каталог токенизатора содержит файлы вне профиля")
    qev_version, transformers_version, source_dir = json.loads(subprocess.check_output([
        str(args.qev_python), "-c",
        "import json; from importlib.metadata import distribution, version; "
        "print(json.dumps([version('qev'), version('transformers'), "
        "str(distribution('qev').locate_file('qev'))]))",
    ], text=True, env=env))
    qev_dir = Path(source_dir)
    qev_sources = {}
    for path in qev_dir.rglob("*.py"):
        with path.open("rb") as stream:
            qev_sources[path.relative_to(qev_dir).as_posix()] = file_digest(stream, "sha256").hexdigest()
    llama = subprocess.check_output([str(args.llama_server), "--version"],
                                    stderr=subprocess.STDOUT, text=True, env=env)
    cuda_version = ctypes.c_int()
    cuda = ctypes.CDLL("libcudart.so.12")
    major, minor = map(int, engine["cuda"].split("."))
    if (qev_version != engine["qev"] or transformers_version != engine["transformers"]
            or digest(qev_sources) != engine["qev_python_sources_sha256"]
            or f'build {engine["llama_cpp"][1:]}, commit {engine["llama_cpp_commit"]})' not in llama
            or cuda.cudaRuntimeGetVersion(ctypes.byref(cuda_version)) != 0
            or cuda_version.value != major * 1000 + minor * 10):
        raise ValueError("версии движков отличаются от профиля")


def request(port, route, payload=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request(
            "GET" if payload is None else "POST", route,
            body=None if payload is None else json.dumps(payload),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        return response.status, json.loads(response.read(1048576))
    finally:
        connection.close()


def wait_ready(process, port):
    deadline = time.monotonic() + 120
    while process.poll() is None and time.monotonic() < deadline:
        try:
            status, health = request(port, "/health")
            if status == 200:
                return health
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(0.5)
    raise RuntimeError("локальный сервер не готов")


def score_dev(model, dev, profile):
    budget = profile["budget"]
    text = dev["text"].tolist()
    labels = dev["label"].to_numpy()
    if set(labels) != {0, 1} or any(not isinstance(item, str) or len(item) > model.max_chars for item in text):
        raise ValueError("dev не соответствует правилу метки или входному пределу")
    timings, scores = [], []
    orders = (slice(None), slice(None, None, -1))
    if budget["dev_passes"] != len(orders):
        raise ValueError("число проходов dev отличается от профиля")
    for order in orders:
        model.predict_proba([WARMUP] * budget["warmup_per_dev_pass"], None)
        start = time.monotonic()
        scores.append(model.predict_proba(text[order], None)[order])
        timings.append(time.monotonic() - start)
    expected_calls = len(orders) * (len(dev) + budget["warmup_per_dev_pass"])
    expected_transport = expected_calls * (1 + profile["engine"]["reset_slot_per_text"])
    if (model.cost.llm_calls != expected_calls or model.cost.network_attempts != expected_transport or model.cost.failures
            or any(len(array) != len(dev) for array in scores)):
        raise RuntimeError("покрытие dev или число запросов не соответствует профилю")
    if not np.array_equal(scores[0], scores[1]):
        raise RuntimeError("скоры повторного прохода dev отличаются")
    beta = profile["threshold"]["beta"]
    threshold = best_threshold(labels, scores[0], beta)
    return {
        "threshold": threshold, "score_sha256": digest(scores[0].tolist()),
        "dev_records": len(dev), "dev_pass_seconds": timings, "dev_requests": expected_calls,
    }


def gpu_budget(samples, budget):
    gpu_ids = {row[0].strip() for row in samples}
    peak = max(int(row[3]) for row in samples)
    if len(gpu_ids) != budget["gpu_count"] or peak > budget["max_gpu_used_mib"]:
        raise RuntimeError("число GPU или наблюдаемый пик памяти вне бюджета")
    return peak


def run(args, out, dev, profile, env, *, score=score_dev):
    engine, limits, transport = (profile[key] for key in ("engine", "input", "transport"))
    port, llama_port = transport["port"], transport["llama_port"]
    for local_port in (port, llama_port):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", local_port))
    gpu_query = ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.used,memory.total",
                 "--format=csv,noheader,nounits"]
    gpu_budget(list(csv.reader(subprocess.check_output(gpu_query, text=True, env=env).splitlines())),
               profile["budget"])
    slot_dir = out / "slots"
    slot_dir.mkdir(mode=0o700)
    commands = {
        "gpu": [*gpu_query, "-l", "1"],
        "llama": [str(args.llama_server), "--offline", "--no-webui", "--host", "127.0.0.1", "--port", str(llama_port),
                  "-m", str(args.weights), "-c", str(limits["context_tokens"]), "-np",
                  str(transport["parallel"]), "-ngl", engine["gpu_layers"], "--no-context-shift",
                  "--seed", str(engine["seed"]),
                "--cache-type-k", engine["kv_cache"], "--cache-type-v", engine["kv_cache"],
                  "--cache-ram", str(engine["prompt_cache_ram_mib"]), "--slot-save-path", str(slot_dir)],
        "qev": [str(args.qev_python), "-m", "qev.cli", "serve", "--host", "127.0.0.1", "--port", str(port),
                "--llama-url", f"http://127.0.0.1:{llama_port}", "--name", "OneJev-9B",
                "--tokenizer", str(args.tokenizer), "--max-branch-tokens", str(limits["max_branch_tokens"]),
                "--max-request-tokens", str(limits["max_request_tokens"]), "--parallel", str(transport["parallel"])],
    }
    children = {}
    try:
        for name, command in commands.items():
            with (out / f"{name}.log").open("xb") as log:
                children[name] = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
            if name == "llama":
                wait_ready(children[name], llama_port)
                gpu_processes = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                    text=True, env=env,
                )
                gpu_mib = sum(int(memory) for pid, memory in csv.reader(gpu_processes.splitlines())
                              if pid.strip() == str(children[name].pid))
                if gpu_mib <= 0:
                    raise RuntimeError("память процесса llama.cpp на GPU не обнаружена")
            if name == "qev":
                health = wait_ready(children[name], port)
                if health.get("prompt_version") != engine["prompt_version"] or health.get("fork_mode") != "llama.cpp":
                    raise ValueError("шаблон запроса или бэкенд отличается от профиля")
        model = OneJev(port=port, timeout=transport["timeout_seconds"], max_chars=limits["max_chars"],
                       llama_port=llama_port if engine["reset_slot_per_text"] else None)
        if score is not score_dev:
            result = score(model, dev, profile)
        else:
            result = validate_and_score_dev(port, limits, out, model, dev, profile)
        if any(process.poll() is not None for process in children.values()):
            raise RuntimeError("сбор ресурсов или локальный сервер остановился")
    finally:
        for process in reversed(children.values()):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    with (out / "gpu.log").open(newline="", encoding="utf-8") as log:
        samples = list(csv.reader(log))
    peak = gpu_budget(samples, profile["budget"])
    result["gpu"] = {"name": samples[0][1].strip(), "driver": samples[0][2].strip(),
                     "samples": len(samples), "peak_device_mib": peak, "llama_mib_after_load": gpu_mib}
    result["request_contract"] = model.frozen_state()
    return result


def validate_and_score_dev(port, limits, out, model, dev, profile):
    # A synthetic overflow probe tests qev's token gate independently of the client character gate.
    status, response = request(port, "/v1/systemone", system_one_request("Банк. " * 4600))
    atomic_json(out / "synthetic-overflow.json", {"status": status, "response": response})
    overflow = re.search(r"state plus longest question is (\d+) tokens, limit is (\d+)",
                         json.dumps(response.get("detail")))
    if (status != 422 or overflow is None or int(overflow[2]) != limits["max_branch_tokens"]
            or int(overflow[1]) <= int(overflow[2])):
        raise RuntimeError("нет подтверждения отказа при переполнении контекста")
    signal.alarm(profile["budget"]["dev_time_seconds"])
    try:
        result = score_dev(model, dev, profile)
    finally:
        signal.alarm(0)
    result["server_rejected_overflow"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "out", "weights", "tokenizer", "qev-python", "llama-server"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--admitted-dev", action="store_true", help="авторский допуск OneJev на dev зафиксирован")
    args = parser.parse_args()
    if not args.admitted_dev:
        parser.error("требуется подтверждённый авторский допуск OneJev на dev")
    args.synthetic = False
    try:
        settings = load_settings(REPO_ROOT / ".env")
        root, out = settings.data_dir.resolve(), args.out.resolve()
        if (root.is_relative_to(REPO_ROOT.resolve()) or out.is_relative_to(REPO_ROOT.resolve())
                or not out.is_relative_to(root) or out == root or args.out.is_symlink()):
            raise ValueError("результат должен находиться в новом каталоге внутри защищённого APPEALS_DATA_DIR")
        base = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if base.get("execution_admitted") is False:
            raise ValueError("реальное выполнение явно запрещено базовым конфигом")
        out.mkdir(mode=0o700)
        profile = yaml.safe_load(PROFILE_PATH.read_text(encoding="utf-8"))
        env = {key: value for key, value in os.environ.items()
               if key in {"PATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL", "CUDA_VISIBLE_DEVICES"}}
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   QEV_DEBIAS=str(profile["engine"]["debias"]), NO_PROXY="*", no_proxy="*")
        dev, split_hash, _ = prepare_dev(args, out)
        check_artifacts(args, profile, env)
        result = run(args, out, dev, profile, env)
        split = Split.load(root / "splits/exp1.json")
        if split.fingerprint() != split_hash:
            raise ValueError("разбиение изменилось при выполнении dev")
        payload = {
            "profile": profile, "split_hash": split_hash, "result": result,
            "holdout_max_requests": len(split.holdout_ids),
        }
        with (REPO_ROOT / "src/appeals/models/onejev.py").open("rb") as stream:
            payload["client_source_sha256"] = file_digest(stream, "sha256").hexdigest()
        atomic_json(out / "profile.json", {**payload, "profile_hash": digest(payload)})
    except Exception as error:
        # Backend and data-loader exceptions can contain protected values.
        detail = extract_tb(error.__traceback__)[-1]
        print(f"Профиль OneJev не зафиксирован ({type(error).__name__}, "
              f"{detail.name}, строка {detail.lineno}).", file=sys.stderr)
        return 2
    print("Dev OneJev завершён, профиль записан в защищённый каталог.")
    return 0


def time_limit(_number, _frame):
    raise TimeoutError("истёк бюджет времени dev")


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, time_limit)
    sys.exit(main())
