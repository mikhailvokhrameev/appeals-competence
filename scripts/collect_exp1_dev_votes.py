"""Собрать голоса трёх LLM-компонентов на одном групповом OOF-проходе dev."""

from __future__ import annotations

import argparse
from contextlib import closing, nullcontext
from dataclasses import dataclass
import fcntl
import json
import logging
from pathlib import Path
import sqlite3
import sys
from time import monotonic

from openai import APIStatusError, DefaultHttpxClient, OpenAI

from appeals.cli import REPO_ROOT
from appeals.data.split import Split
from appeals.experiments.protocol import atomic_json, digest
from appeals.models.llm.benchmark import USAGE_FIELDS
from appeals.models.llm.client import parse_yes_no
from appeals.models.llm.prompting import LLMPrompt
from run_exp1_llm_exploratory import (
    MAX_OUTPUT_TOKENS, TEMPERATURE, VOTES, SyntheticCompletions, positive_int, prepare_dev,
)

from appeals.experiments.grouped import COMPONENTS


@dataclass(frozen=True)
class Job:
    component: str
    position: int
    messages: list[dict]

    @property
    def size(self) -> int:
        return sum(len(message["content"].encode("utf-8")) for message in self.messages)


def schedule(frame, split):
    """Build rendered prompts in memory. Each held-out group occurs in one dev validation fold."""
    ids = set(split.dev_ids)
    if not ids or len(split.folds) != 1 or len(split.folds[0]) != 5 or not ids <= set(split.groups):
        raise ValueError("ожидается сохранённый dev из одного прохода пяти групповых фолдов")
    positions = {record: position for position, record in enumerate(split.dev_ids)}
    validation = set()
    jobs = []
    contracts = []
    for train, val in split.folds[0]:
        train_ids, val_ids = set(train), set(val)
        if (not train_ids or not val_ids or len(train_ids) != len(train) or len(val_ids) != len(val)
                or train_ids | val_ids != ids or train_ids & val_ids or val_ids & validation
                or {split.groups[i] for i in train} & {split.groups[i] for i in val}):
            raise ValueError("train и validation должны разделять записи и группы dev")
        validation.update(val_ids)
        fit = frame.loc[train]
        for name, template, shots in COMPONENTS:
            prompt = LLMPrompt(
                None, REPO_ROOT / "experiments/prompts" / f"{template}.md",
                k_shot=shots, n_runs=VOTES, scoring_mode="votes",
                temperature=TEMPERATURE, max_tokens=MAX_OUTPUT_TOKENS, seed=split.seed,
            )
            prompt.fit(fit["text"].tolist(), fit["label"].to_numpy(), fit)
            contracts.append({"component": name, "prompt": prompt.frozen_state()})
            jobs.extend(Job(name, positions[record], prompt._messages(frame.at[record, "text"]))
                        for record in val)
    if validation != ids:
        raise ValueError("validation-фолды должны покрывать весь dev")
    return jobs, contracts


def vote_contract(fingerprint, backend, contracts, max_input_bytes):
    inputs = [fingerprint, backend, contracts, max_input_bytes]
    current = digest([2, *inputs, {"temperature": TEMPERATURE}])
    # Version 1 was collected at 0.7 and did not store temperature.
    compatible = (current, digest([1, *inputs])) if TEMPERATURE == 0.7 else (current,)
    return compatible


def setup_database(db, identities):
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS contract (identity TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS attempts (
            component TEXT NOT NULL, position INTEGER NOT NULL, vote INTEGER NOT NULL,
            status TEXT NOT NULL, label INTEGER, seconds REAL, http_status INTEGER,
            prompt_tokens INTEGER, completion_tokens INTEGER, total_tokens INTEGER
        )""")
        db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS vote_result
            ON attempts (component, position, vote) WHERE status IN ('valid', 'invalid')""")
        rows = db.execute("SELECT identity FROM contract").fetchall()
        if not rows:
            db.execute("INSERT INTO contract VALUES (?)", (identities[0],))
        elif len(rows) != 1 or rows[0][0] not in identities:
            raise ValueError("параметры, разбиение, промпты или бэкенд отличаются от контрольной точки")


def request_vote(db, transport, model, job, vote, *, record_context_rejection=False):
    # Reserve durably before sending. A crash or uncertain transport failure
    # consumes a network attempt but cannot be used as a known vote.
    with db:
        attempt = db.execute(
            "INSERT INTO attempts (component, position, vote, status) VALUES (?, ?, ?, 'reserved')",
            (job.component, job.position, vote),
        ).lastrowid
    start = monotonic()
    label, http_status = None, None
    status, usage = "invalid", None
    try:
        response = transport.create(model=model, messages=job.messages,
                                    temperature=TEMPERATURE, max_tokens=MAX_OUTPUT_TOKENS)
        usage = getattr(response, "usage", None)
        choice = next(iter(response.choices or ()), None)
        if getattr(choice, "finish_reason", None) == "stop":
            label = parse_yes_no(getattr(getattr(choice, "message", None), "content", None))
        status = "valid" if label is not None else "invalid"
    except APIStatusError as error:
        http_status = error.status_code
        usage = error.body.get("usage") if isinstance(error.body, dict) else None
        context_rejected = http_status == 413 or (http_status == 400 and error.code == "context_length_exceeded")
        if not context_rejected:
            status = "http_error"
            raise
        if record_context_rejection:
            status = "context_rejected"
    except (Exception, KeyboardInterrupt):
        status = "no_response"
        raise
    finally:
        counts = []
        for field in USAGE_FIELDS:
            count = usage.get(field) if isinstance(usage, dict) else getattr(usage, field, None)
            counts.append(count if type(count) is int and count >= 0 else None)
        with db:
            db.execute("""UPDATE attempts SET status=?, label=?, seconds=?, http_status=?,
                prompt_tokens=?, completion_tokens=?, total_tokens=? WHERE rowid=?""",
                (status, label, monotonic() - start, http_status, *counts, attempt))


def collect(db, transport, model, jobs, args, *, record_context_rejection=False, single_attempt=False, selected_components=None):
    done = set(db.execute("""SELECT component, position, vote FROM attempts
        WHERE status IN ('valid', 'invalid', 'context_rejected')"""))
    expected = {(job.component, job.position, vote) for job in jobs for vote in range(VOTES)}
    attempted = set(db.execute("SELECT component, position, vote FROM attempts"))
    if not attempted <= expected or len(expected) != VOTES * len(jobs):
        raise ValueError("контрольная точка содержит чужие или повторяющиеся задания")
    used = db.execute("SELECT count(*) FROM attempts").fetchone()[0]
    if single_attempt:
        # The admitted API profile allows one network attempt per vote, including uncertain responses.
        done = attempted
    selected = [job for job in jobs if selected_components is None or job.component in selected_components]
    if any(job.size > args.max_input_bytes for job in selected):
        raise ValueError("часть промптов превышает лимит входа; запросы не отправлены")
    pending = [(job, vote) for job in selected
               for vote in range(VOTES) if (job.component, job.position, vote) not in done]
    if used + len(pending) > args.max_attempts:
        raise ValueError("общего лимита не хватит на оставшиеся голоса")
    for job, vote in pending:
        request_vote(db, transport, model, job, vote, record_context_rejection=record_context_rejection)


def summary(db, jobs, args):
    result = {}
    for component, _, _ in COMPONENTS:
        planned = sum(job.component == component for job in jobs)
        scored = db.execute("""SELECT count(*) FROM (
            SELECT position FROM attempts WHERE component=? AND status='valid'
            GROUP BY position HAVING count(*)=?
        )""", (component, VOTES)).fetchone()[0]
        result[component] = {"planned_records": planned, "scored": scored,
                             "coverage": scored / planned if planned else None}
        attempts, timed, seconds, incomplete = db.execute("""SELECT count(*), count(seconds),
            sum(seconds), count(CASE WHEN status != 'valid' THEN 1 END)
            FROM attempts WHERE component=?""", (component,)).fetchone()
        result[component].update(attempts=attempts, seconds=seconds if timed == attempts else None,
                                 incomplete_attempts=incomplete)
        result[component]["usage"] = {}
        for field in USAGE_FIELDS:
            total, count = db.execute(f"SELECT sum({field}), count({field}) FROM attempts WHERE component=?",
                                      (component,)).fetchone()
            result[component]["usage"][field] = {"reported_total": total, "reporting_attempts": count}
    attempts, seconds, timed = db.execute("SELECT count(*), sum(seconds), count(seconds) FROM attempts").fetchone()
    logical = db.execute("SELECT count(*) FROM (SELECT DISTINCT component, position, vote FROM attempts)").fetchone()[0]
    incomplete = db.execute("SELECT count(*) FROM attempts WHERE status != 'valid'").fetchone()[0]
    usage = {}
    for field in USAGE_FIELDS:
        total, count = db.execute(f"SELECT sum({field}), count({field}) FROM attempts").fetchone()
        usage[field] = {"reported_total": total, "reporting_attempts": count}
    return {"status": "ok" if all(item["coverage"] == 1 for item in result.values()) else "incomplete",
            "attempts": attempts, "logical_llm_calls": logical, "max_attempts": args.max_attempts,
            "seconds": seconds if timed == attempts else None, "reported_seconds": seconds,
            "timed_attempts": timed, "incomplete_attempts": incomplete,
            "incomplete_attempt_share": incomplete / attempts if attempts else None,
            "components": result, "usage": usage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--admit-real", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-attempts", type=positive_int)
    parser.add_argument("--max-input-bytes", type=positive_int, required=True)
    parser.add_argument("--timeout-seconds", type=positive_int, default=60)
    parser.add_argument("--methods", nargs="+", choices=[name for name, _, _ in COMPONENTS])
    args = parser.parse_args()
    output = args.out.resolve() if args.out else None
    if not args.plan and (output is None or output.is_relative_to(REPO_ROOT) or args.max_attempts is None):
        parser.error("для прогона укажите --out вне Git и общий --max-attempts")

    try:
        if args.synthetic:
            output.mkdir(mode=0o700, exist_ok=True)
        frame, fingerprint, settings = prepare_dev(args, output)
        split = Split.load(settings.data_dir / "splits" / "exp1.json")
        jobs, contracts = schedule(frame, split)
        oversized = sum(job.size > args.max_input_bytes for job in jobs)
        plan = {"dev_records": len(frame), "votes": len(jobs) * VOTES,
                "oversized_prompts": oversized, "largest_prompt_bytes": max(job.size for job in jobs)}
        print(json.dumps(plan))
        if args.plan:
            return 0
        selected = set(args.methods or [name for name, _, _ in COMPONENTS])
        if any(job.size > args.max_input_bytes for job in jobs if job.component in selected):
            raise ValueError("план выходит за пределы лимита входа")
        if args.synthetic:
            connection, model, backend = nullcontext(None), None, "synthetic"
        else:
            url, key, model = settings.require_llm()
            backend = digest([url, model, settings.llm_deployment_version])
            connection = nullcontext(None)
        identities = vote_contract(fingerprint, backend, contracts, args.max_input_bytes)
        output.mkdir(mode=0o700, exist_ok=True)
        if output.stat().st_mode & 0o077:
            raise ValueError("каталог контрольной точки должен быть доступен только владельцу")

        if any((output / name).is_symlink() for name in ("run.lock", "votes.sqlite", "summary.json")):
            raise ValueError("файлы контрольной точки не могут быть символическими ссылками")

        logging.disable(logging.CRITICAL)
        with (output / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with closing(sqlite3.connect(output / "votes.sqlite")) as db:
                setup_database(db, identities)
                try:
                    if args.admit_real:
                        connection = OpenAI(base_url=url, api_key=key, timeout=args.timeout_seconds,
                                            max_retries=0, http_client=DefaultHttpxClient(follow_redirects=False))
                    with connection as sdk:
                        transport = sdk.chat.completions if sdk is not None else SyntheticCompletions()
                        collect(db, transport, model, jobs, args,
                                record_context_rejection=args.admit_real, single_attempt=args.admit_real,
                                selected_components=selected)
                finally:
                    report = summary(db, jobs, args)
                    report.update(split_fingerprint=fingerprint, data="synthetic" if args.synthetic else "real")
                    atomic_json(output / "summary.json", report)
        print(f"Сбор dev-голосов: {report['status']}")
        return 0 if all(report["components"][name]["coverage"] == 1 for name in selected) else 2
    except ValueError as error:
        print(f"Сбор остановлен: {type(error).__name__}. Проверьте конфиг, разбиение и лимиты.", file=sys.stderr)
    except (Exception, KeyboardInterrupt) as error:
        print(f"Сбор остановлен: {type(error).__name__}.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
