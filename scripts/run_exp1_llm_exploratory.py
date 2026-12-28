"""Разведочная dev-оценка llm_zero на сохранённом разбиении exp1."""

import argparse
from collections import Counter
import json
import logging
import math
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import yaml
from openai import APIStatusError, DefaultHttpxClient, OpenAI

from appeals.cli import REPO_ROOT, _load_data, _split
from appeals.config import load_settings
from appeals.data.load import data_hash
from appeals.data.split import Split
from appeals.eval.metrics import average_precision, binary_metrics
from appeals.models.llm.benchmark import USAGE_FIELDS
from appeals.models.llm.client import LLMReply
from appeals.models.llm.prompting import LLMPrompt

from appeals.experiments.grouped import VOTES, MAX_OUTPUT_TOKENS
from appeals.models.llm.client import VOTE_TEMPERATURE as TEMPERATURE
TIMEOUT_SECONDS = 30
BETA = 0.5
THRESHOLD = 0.5


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("ожидается положительное целое число")
    return number


class ExploratoryClient:
    """Без повторов. Журнал резервирует попытку до отправки и пишет usage после ответа."""

    def __init__(self, completions, model, journal, max_attempts, max_input_bytes):
        self.completions = completions
        self.model = model
        self.journal = journal
        self.max_attempts = max_attempts
        self.max_input_bytes = max_input_bytes
        self.attempts = 0
        self.responses = 0
        self.oversized_votes = 0
        self.context_rejected_votes = 0
        self.usage = dict.fromkeys(USAGE_FIELDS, 0)
        self.usage_responses = dict.fromkeys(USAGE_FIELDS, 0)

    def record(self, **event):
        self.journal.write(json.dumps(event, allow_nan=False) + "\n")
        self.journal.flush()
        os.fsync(self.journal.fileno())

    def record_usage(self, usage):
        reported = {}
        for field in USAGE_FIELDS:
            value = usage.get(field) if isinstance(usage, dict) else getattr(usage, field, None)
            reported[field] = value if type(value) is int and value >= 0 else None
            if reported[field] is not None:
                self.usage[field] += reported[field]
                self.usage_responses[field] += 1
        self.responses += 1
        return reported

    def complete(self, messages, *, temperature, run, logprobs, max_tokens):
        if sum(len(message["content"].encode("utf-8")) for message in messages) > self.max_input_bytes:
            self.oversized_votes += 1
            return LLMReply(None, None, 0, 0, failed=True)
        if self.attempts >= self.max_attempts:
            raise RuntimeError("исчерпан лимит попыток")

        self.attempts += 1
        attempt = self.attempts
        self.record(attempt=attempt, status="started")
        start = monotonic()
        try:
            response = self.completions.create(
                model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens,
            )
        except APIStatusError as error:
            elapsed = monotonic() - start
            # SDK error bodies can contain the submitted text. Keep only the status and numeric usage.
            body = error.body
            usage = self.record_usage(body.get("usage") if isinstance(body, dict) else None)
            context_rejected = error.status_code == 413 or (
                error.status_code == 400 and error.code == "context_length_exceeded"
            )
            self.record(attempt=attempt, status="context_rejected" if context_rejected else "http_error",
                        http_status=error.status_code, seconds=elapsed, usage=usage)
            if not context_rejected:
                raise
            self.context_rejected_votes += 1
            return LLMReply(None, None, usage["prompt_tokens"] or 0, usage["completion_tokens"] or 0,
                            failed=True, seconds=elapsed, rejected=True, network_attempts=1,
                            rejected_status=error.status_code)
        except (Exception, KeyboardInterrupt) as error:
            self.record(attempt=attempt, status="no_response", seconds=monotonic() - start,
                        error_type=type(error).__name__,
                        cause_type=type(error.__cause__).__name__ if error.__cause__ else None)
            raise
        elapsed = monotonic() - start
        usage = self.record_usage(getattr(response, "usage", None))
        choice = next(iter(getattr(response, "choices", None) or ()), None)
        reason = getattr(choice, "finish_reason", None)
        content = getattr(getattr(choice, "message", None), "content", None)
        complete = reason == "stop" and isinstance(content, str)
        self.record(attempt=attempt, status="response", complete=complete, usage=usage, seconds=elapsed)
        return LLMReply(content if complete else None, None, usage["prompt_tokens"] or 0,
                        usage["completion_tokens"] or 0, failed=not complete, finish_reason=reason, seconds=elapsed,
                        network_attempts=1)


class SyntheticCompletions:
    def create(self, *, model, messages, temperature, max_tokens):
        text = messages[-1]["content"]
        prompt_tokens = sum(len(message["content"].split()) for message in messages)
        choice = SimpleNamespace(
            finish_reason="stop",
            message=SimpleNamespace(content="нет" if "ЖКХ" in text else "да"),
        )
        return SimpleNamespace(
            choices=[choice],
            usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=1,
                                  total_tokens=prompt_tokens + 1),
        )


def prepare_dev(args, output):
    synthetic = args.synthetic
    if not synthetic and not args.config:
        raise ValueError("укажите приватный базовый конфиг через --config")
    cfg_path = args.config or REPO_ROOT / "experiments/configs/exp1_base.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    settings = load_settings(REPO_ROOT / ".env", state_dir=output / "_state" if synthetic else None)
    if settings.fake_backends and not synthetic:
        raise ValueError("отключите APPEALS_FAKE_BACKENDS для реального dev")

    frame = _load_data(cfg, settings, synthetic)
    fingerprint = data_hash(frame)
    if synthetic:
        # Изолированное разбиение создаётся только для дымовой проверки.
        split = _split(cfg, frame, settings.data_dir / "splits" / "exp1.json", fingerprint)
    else:
        split = Split.load(settings.data_dir / "splits" / "exp1.json")
        if (split.params.get("data_hash") != fingerprint
                or split.params.get("label_rule_version") != frame.attrs.get("label_rule_version")):
            raise ValueError("выгрузка или правило метки не совпадают с разбиением exp1")

    dev_ids, holdout_ids = set(split.dev_ids), set(split.holdout_ids)
    ids = frame["id"].astype(str)
    if (not dev_ids or len(dev_ids) != len(split.dev_ids) or dev_ids & holdout_ids
            or (dev_ids | holdout_ids) != set(ids)):
        raise ValueError("состав разбиения exp1 не совпадает с выгрузкой")
    return frame.set_index(ids).loc[split.dev_ids], split.fingerprint(), settings


def summarize(labels, scores, *, compute_ap=True):
    valid = np.isfinite(scores)
    y, p = labels[valid], scores[valid]
    metrics = binary_metrics(y, p >= THRESHOLD, beta=BETA) if valid.all() and len(y) else None
    if metrics:
        for section in (metrics, metrics["class_0"], metrics["class_1"]):
            for key, value in section.items():
                if isinstance(value, float) and not math.isfinite(value):
                    section[key] = None
    return {
        "scored": int(valid.sum()),
        "rejected": int((~valid).sum()),
        "coverage": float(valid.mean()),
        "metrics_on_scored": metrics,
        "average_precision_on_scored": average_precision(y, p) if compute_ap and valid.all() and len(np.unique(y)) == 2 else None,
    }


def resume_state(args, frame, fingerprint):
    if args.resume_from is None:
        return None
    prior = json.loads(args.resume_from.read_text(encoding="utf-8"))
    expected = {
        "status": "incomplete", "scope": "exploratory_dev_only", "data": "real",
        "method": "llm_zero", "split_fingerprint": fingerprint, "planned_records": len(frame),
        "max_input_bytes": args.max_input_bytes, "verified_token_context": False,
        "temperature": TEMPERATURE, "threshold": THRESHOLD, "beta": BETA,
    }
    if any(prior.get(key) != value for key, value in expected.items()):
        raise ValueError("частичный отчёт не соответствует параметрам прогона")
    # Use the same public prompt contract as the execution, without opening a transport.
    prompt = build_prompt(SyntheticCompletions()).frozen_state()
    if prior.get("prompt") != prompt:
        raise ValueError("промпт частичного отчёта изменился")
    finished, rejected = prior["evaluated_records"], prior["rejected"]
    if type(finished) is not int or type(rejected) is not int or not 0 <= rejected <= finished < len(frame):
        raise ValueError("некорректное число обработанных записей в частичном отчёте")
    evaluated = prior["metrics_on_scored"]
    counts = evaluated["confusion_counts"] if evaluated is not None else dict.fromkeys(("tp", "fp", "fn", "tn"), 0)
    if (set(counts) != {"tp", "fp", "fn", "tn"}
            or any(type(value) is not int or value < 0 for value in counts.values())
            or sum(counts.values()) != (0 if rejected else finished)
            or prior.get("scored") != finished - rejected):
        raise ValueError("матрица ошибок частичного отчёта не согласована со счётчиками")
    return prior


def build_prompt(client):
    return LLMPrompt(client, REPO_ROOT / "experiments/prompts/classify_v1.md",
                     scoring_mode="votes", n_runs=VOTES, temperature=TEMPERATURE,
                     max_tokens=MAX_OUTPUT_TOKENS)


def combine_results(prior, scores, labels):
    # Prior scores are unavailable, but the four confusion cells are sufficient for F-beta.
    if prior["rejected"]:
        scored = prior["scored"] + int(np.isfinite(scores).sum())
        total = prior["evaluated_records"] + len(scores)
        return {"scored": scored, "rejected": total - scored, "coverage": scored / total,
                "metrics_on_scored": None, "average_precision_on_scored": None}
    metrics = prior["metrics_on_scored"]
    counts = metrics["confusion_counts"] if metrics else dict.fromkeys(("tp", "fp", "fn", "tn"), 0)
    historic_labels = np.repeat([1, 0, 1, 0], [counts[k] for k in ("tp", "fp", "fn", "tn")])
    historic_scores = np.repeat([1., 1., 0., 0.], [counts[k] for k in ("tp", "fp", "fn", "tn")])
    historic_scores = np.append(historic_scores, np.full(prior["rejected"], np.nan))
    historic_labels = np.append(historic_labels, np.zeros(prior["rejected"], dtype=int))
    combined = summarize(np.concatenate((historic_labels, labels)), np.concatenate((historic_scores, scores)),
                         compute_ap=False)
    return combined


def run(args, output, frame, split_fingerprint, settings, prior=None):
    offset = prior["evaluated_records"] if prior else 0
    remaining = frame.iloc[offset:]
    if args.synthetic:
        connection = nullcontext(None)
        model_id = None
    else:
        url, key, model_id = settings.require_llm()
        connection = OpenAI(base_url=url, api_key=key, timeout=args.timeout_seconds, max_retries=0,
                            http_client=DefaultHttpxClient(follow_redirects=False))

    report = {
        "status": "incomplete",
        "scope": "exploratory_dev_only",
        "data": "synthetic" if args.synthetic else "real",
        "method": "llm_zero",
        "split_fingerprint": split_fingerprint,
        "planned_records": len(frame),
        "max_attempts": args.max_attempts,
        "timeout_seconds": args.timeout_seconds,
        "max_input_bytes": args.max_input_bytes,
        "verified_token_context": False,
        "temperature": TEMPERATURE,
        "threshold": THRESHOLD,
        "beta": BETA,
    }
    if prior:
        report["resumed_from_records"] = offset
        report["prior_attempts"] = prior["attempts"] + prior.get("prior_attempts", 0)
    scores = []
    previous_log_level = logging.root.manager.disable
    logging.disable(max(previous_log_level, logging.CRITICAL))
    try:
        with connection as sdk, (output / "requests.jsonl").open("x", encoding="utf-8") as journal:
            completions = sdk.chat.completions if sdk is not None else SyntheticCompletions()
            client = ExploratoryClient(completions, model_id, journal, args.max_attempts, args.max_input_bytes)
            method = build_prompt(client)
            report["prompt"] = method.frozen_state()
            try:
                for text in remaining["text"]:
                    scores.append(method.score(text))
                report["status"] = "ok" if np.isfinite(scores).all() and not (prior and prior["rejected"]) else "incomplete"
            finally:
                report.update(
                    vote_failures=dict(Counter((prior or {}).get("vote_failures", {})) + Counter(method.vote_failures)),
                    attempts=client.attempts,
                    responses=client.responses,
                    oversized_votes=client.oversized_votes,
                    context_rejected_votes=client.context_rejected_votes,
                    usage_reported_totals={
                        field: total if client.usage_responses[field] else None
                        for field, total in client.usage.items()
                    },
                    usage_reporting_responses=client.usage_responses,
                )
    finally:
        logging.disable(previous_log_level)
        report["evaluated_records"] = offset + len(scores)
        labels = remaining["label"].to_numpy()[:len(scores)]
        if prior:
            report.update(combine_results(prior, np.asarray(scores), labels))
        elif scores:
            report.update(summarize(labels, np.asarray(scores)))
        (output / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
    return report["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="синтетика с заглушкой, без сети")
    mode.add_argument("--plan", action="store_true", help="проверить реальный split и рассчитать запросы без сети")
    mode.add_argument("--admit-real", action="store_true", help="подтвердить отдельный допуск разведочного dev")
    parser.add_argument("--config", type=Path, help="приватный exp1_base.yaml с использованной выгрузкой")
    parser.add_argument("--out", type=Path, help="новый защищённый каталог вне репозитория")
    parser.add_argument("--resume-from", type=Path, help="summary.json неполного реального прогона")
    parser.add_argument("--timeout-seconds", type=positive_int, default=TIMEOUT_SECONDS)
    parser.add_argument("--max-attempts", type=positive_int)
    parser.add_argument("--max-input-bytes", type=positive_int, help="предел UTF-8 содержимого сообщений")
    args = parser.parse_args()
    if args.resume_from is not None and not args.admit_real:
        parser.error("--resume-from допустим только с --admit-real")
    output = args.out.resolve() if args.out else None
    if not args.plan:
        if output is None or args.max_attempts is None or args.max_input_bytes is None:
            parser.error("для прогона нужны --out, --max-attempts и --max-input-bytes")
        if output.is_relative_to(REPO_ROOT) or output.exists():
            parser.error("укажите новый каталог вне репозитория")
    try:
        if args.synthetic:
            output.mkdir(mode=0o700)
        frame, fingerprint, settings = prepare_dev(args, output)
        prior = resume_state(args, frame, fingerprint)
        remaining = len(frame) - (prior["evaluated_records"] if prior else 0)
        planned = remaining * VOTES
        print(f"dev: {remaining} записей к обработке; максимум {planned} сетевых попыток (без повторов)")
        if args.plan:
            return 0
        if planned > args.max_attempts:
            parser.error("лимит попыток ниже верхней границы полного dev; запросы не отправлены")
        if args.admit_real:
            settings.require_llm()
            output.mkdir(mode=0o700)
        status = run(args, output, frame, fingerprint, settings, prior)
    except KeyboardInterrupt:
        print("Прогон прерван. Сохраните имеющийся журнал и не запускайте повтор автоматически.")
        return 2
    except Exception as error:
        print(f"Прогон остановлен: {type(error).__name__}.", file=sys.stderr)
        if error.__cause__ is not None:
            print(f"Класс причины: {type(error.__cause__).__name__}.", file=sys.stderr)
        if isinstance(error, APIStatusError):
            print(f"HTTP-статус: {error.status_code}.", file=sys.stderr)
        return 2
    print(f"Разведочный dev: {status}. Отчёт в summary.json.")
    return 0 if status == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
