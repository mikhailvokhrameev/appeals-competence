"""One-shot synthetic probes for an explicitly authorized offline plan."""
import asyncio
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from openai import APIConnectionError, APIResponseValidationError, APIStatusError, AsyncOpenAI, DefaultAsyncHttpxClient

from appeals.config import Settings
from appeals.experiments.nested_api_plan import MessageEnvelope, input_bytes
from appeals.experiments.nested_cache import digest
from appeals.experiments.protocol import atomic_json
from appeals.models.llm.client import parse_vote
from appeals.models.llm.prompting import LLMPrompt

SAMPLES = (
    "Синтетическое обращение: прошу уточнить условия договора № А-127/42 от 01.02.2026.\n",
    "Тестовая строка: ООО «Пример», 12 345,67 ₽; info@example.invalid / Case_ID-42 🙂\n",
)
USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


@dataclass(frozen=True)
class ProbeLimits:
    max_probes: int
    max_attempts: int
    max_retries: int
    max_seconds: int
    timeout_seconds: int
    max_cost_minor: int | None
    cost_per_attempt_minor: int | None
    max_input_bytes: int
    rpm: int
    tpm: int
    reserved_tokens_per_attempt: int

    @classmethod
    def load(cls, values: object) -> "ProbeLimits":
        if not isinstance(values, dict) or set(values) != set(cls.__annotations__):
            raise ValueError("требуются все отдельные лимиты проб")
        cost_fields = {"max_cost_minor", "cost_per_attempt_minor"}
        if (values["max_cost_minor"] is None) != (values["cost_per_attempt_minor"] is None):
            raise ValueError("несогласованные денежные лимиты проб")
        for key, value in values.items():
            if key in cost_fields and value is None:
                continue
            minimum = 0 if key == "max_retries" else 1
            if type(value) is not int or value < minimum:
                raise ValueError("некорректный лимит проб")
        limits = cls(**values)
        if (limits.max_retries > 1 or limits.reserved_tokens_per_attempt > limits.tpm
                or limits.timeout_seconds > limits.max_seconds):
            raise ValueError("несогласованные лимиты проб")
        return limits

    @property
    def attempt_budget(self) -> int:
        if self.max_cost_minor is None or self.cost_per_attempt_minor is None:
            return self.max_attempts
        return min(self.max_attempts, self.max_cost_minor // self.cost_per_attempt_minor)


def _padding(sample: str, extra: int) -> str:
    repeats, padding = divmod(max(0, extra), len(sample.encode("utf-8")))
    return sample * repeats + "x" * padding


def synthetic_messages(model: LLMPrompt, system_bytes: int, user_bytes: int, sample: str) -> list[dict]:
    examples = [(sample, label) for label in (1, 0, 1, 0)] if model.k_shot else []
    system, user = model.render_messages(sample, examples)
    if examples:
        extra = system_bytes - len(system["content"].encode("utf-8"))
        per_example = (extra + len(examples) - 1) // len(examples)
        examples = [(text + _padding(sample, per_example), label) for text, label in examples]
    text = sample + _padding(sample, user_bytes - len(user["content"].encode("utf-8")))
    return model.render_messages(text, examples)


def _usage(value) -> dict:
    counts = {}
    for field in USAGE_FIELDS:
        count = value.get(field) if isinstance(value, dict) else getattr(value, field, None)
        counts[field] = count if type(count) is int and count >= 0 else None
    return counts


def _response(response, model: str, version: str | None) -> dict:
    choices = getattr(response, "choices", None) or []
    choice = choices[0] if len(choices) == 1 else None
    finish = getattr(choice, "finish_reason", None)
    text = getattr(getattr(choice, "message", None), "content", None)
    label, reason = parse_vote(text, finish)
    if label is not None and (not isinstance(text, str) or text.strip().casefold() not in ("да", "нет")):
        reason = "invalid_format"
    observed_model = getattr(response, "model", None)
    observed_version = getattr(response, "deployment_version", None)
    fingerprint = getattr(response, "system_fingerprint", None)
    if ((observed_model is not None and observed_model != model)
            or (version is not None and observed_version is not None and observed_version != version)):
        reason = "deployment_changed"
    return dict(status=reason or "accepted", finish_reason=finish if finish in ("stop", "length") else None,
                usage=_usage(getattr(response, "usage", None)),
                observed_identity=digest([observed_model, observed_version, fingerprint]),
                version_observed=bool(observed_version), fingerprint_observed=bool(fingerprint))


async def _attempt(transport, kwargs: dict, timeout: float, version: str | None) -> dict:
    try:
        response = await asyncio.wait_for(transport.create(**kwargs), timeout)
        return _response(response, kwargs["model"], version)
    except APIStatusError as error:
        code = error.status_code
        if code == 429:
            status = "quota_rejected"
        elif error.code == "context_length_exceeded":
            status = "context_rejected"
        elif code == 413:
            status = "payload_rejected"
        elif code == 408 or code >= 500:
            status = "transport_error"
        else:
            status = "http_error"
        usage = error.body.get("usage") if isinstance(error.body, dict) else None
        return dict(status=status, http_status=code, usage=_usage(usage))
    except (APIConnectionError, TimeoutError, OSError):
        return dict(status="transport_error", usage=_usage(None))
    except APIResponseValidationError:
        return dict(status="invalid_response", usage=_usage(None))
    except Exception:
        # The request may have been sent. Record the attempt and stop without retrying.
        return dict(status="unexpected_response_error", usage=_usage(None))


async def probe(settings: Settings, approval: object, shapes: dict[str, tuple[LLMPrompt, MessageEnvelope]],
                report: dict, target: Path) -> None:
    if (not isinstance(approval, dict) or approval.get("probes_authorized") is not True
            or not isinstance(approval.get("reference"), str) or not approval["reference"].strip()
            or approval.get("plan_sha256") != report["plan_sha256"]):
        report.update(status="probe_blocked", stop_reason="approval_mismatch")
        atomic_json(target, report)
        return
    try:
        limits = ProbeLimits.load(approval.get("limits"))
    except ValueError:
        report.update(status="probe_blocked", stop_reason="invalid_probe_limits")
        atomic_json(target, report)
        return
    if settings.fake_backends:
        raise ValueError("профиль проб требует указанного API")
    url, key, model_name = settings.require_llm()
    report.update(probe_limits=approval["limits"], approval_sha256=digest(approval),
                  probe_started=datetime.now(timezone.utc).isoformat(), attempts=[], checked_shapes={},
                  status="probe_blocked")
    jobs = [
        (shape, sample_id, model, synthetic_messages(model, envelope.system, envelope.user, sample))
        for shape, (model, envelope) in sorted(shapes.items())
        for sample_id, sample in enumerate(SAMPLES)
    ]
    if any(input_bytes(messages) > limits.max_input_bytes or model.max_tokens >= limits.reserved_tokens_per_attempt
           for _, _, model, messages in jobs):
        report["stop_reason"] = "request_limit"
        atomic_json(target, report)
        return
    if len(jobs) > min(limits.max_probes, limits.attempt_budget):
        report["stop_reason"] = "insufficient_probe_budget"
        atomic_json(target, report)
        return

    # An authorization reference is single-use, even with a different output path.
    ledger = settings.data_dir.resolve() / ".nested-api-probes"
    if ledger.is_symlink():
        raise ValueError("недопустимый путь журнала проб")
    ledger.mkdir(mode=0o700, exist_ok=True)
    receipt = ledger / digest(approval["reference"])
    try:
        fd = os.open(receipt, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        report["stop_reason"] = "authorization_already_used"
        atomic_json(target, report)
        return
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(report["approval_sha256"] + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    dir_fd = os.open(ledger, os.O_DIRECTORY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)

    started = monotonic()
    deadline = started + limits.max_seconds
    spacing = 60 / min(limits.rpm, limits.tpm // limits.reserved_tokens_per_attempt)
    next_send = started
    observed_identity = None
    stop = None
    async with AsyncOpenAI(base_url=url, api_key=key, max_retries=0,
                           http_client=DefaultAsyncHttpxClient(follow_redirects=False)) as sdk:
        for shape, sample, model, messages in jobs:
            for retry in range(limits.max_retries + 1):
                attempts = report["attempts"]
                delay = max(0., next_send - monotonic())
                if (len(attempts) >= limits.attempt_budget
                        or monotonic() + delay >= deadline):
                    stop = "probe_budget_exhausted"
                    break
                await asyncio.sleep(delay)
                row: dict = dict(shape=shape, sample=sample, retry=retry, status="reserved",
                           input_bytes=input_bytes(messages), max_tokens=model.max_tokens,
                           usage=_usage(None), messages_sha256=digest(messages))
                attempts.append(row)
                atomic_json(target, report)
                sent = monotonic()
                if sent >= deadline:
                    stop = "probe_budget_exhausted"
                    break
                next_send = sent + spacing
                result = await _attempt(sdk.chat.completions, dict(
                    model=model_name, messages=messages, temperature=model.temperature,
                    max_tokens=model.max_tokens,
                ), min(limits.timeout_seconds, deadline - sent), settings.llm_deployment_version)
                row.update(result)
                row["seconds"] = monotonic() - sent
                atomic_json(target, report)
                usage = result["usage"]
                known_subtotal = (usage["prompt_tokens"] or 0) + (usage["completion_tokens"] or 0)
                if max(usage["total_tokens"] or 0, known_subtotal) > limits.reserved_tokens_per_attempt:
                    stop = "token_reservation_exceeded"
                    break
                if row["status"] == "accepted":
                    identity = row["observed_identity"]
                    if observed_identity is not None and identity != observed_identity:
                        stop = "deployment_changed"
                        break
                    observed_identity = identity
                    if usage["completion_tokens"] is not None and usage["completion_tokens"] > model.max_tokens:
                        stop = "output_reserve_exceeded"
                        break
                    report["checked_shapes"].setdefault(shape, []).append(row["input_bytes"])
                    break
                if row["status"] != "transport_error" or retry == limits.max_retries:
                    stop = row["status"]
                    break
            if stop:
                break

    covered = all(len(report["checked_shapes"].get(shape, [])) == len(SAMPLES)
                  and min(report["checked_shapes"][shape]) >= envelope.total
                  for shape, (_, envelope) in shapes.items())
    report.update(status="synthetic_coverage" if covered and stop is None else "probe_blocked",
                  stop_reason=stop, elapsed_seconds=monotonic() - started,
                  reserved_cost_minor=(None if limits.cost_per_attempt_minor is None
                                       else len(report["attempts"]) * limits.cost_per_attempt_minor),
                  usage_complete=all(row["usage"]["total_tokens"] is not None
                                     or (row["usage"]["prompt_tokens"] is not None
                                         and row["usage"]["completion_tokens"] is not None)
                                     for row in report["attempts"]),
                  usage_summary={
                      field: dict(observed=sum(values) if values else None,
                                  missing=len(report["attempts"]) - len(values))
                      for field in USAGE_FIELDS
                      for values in [[row["usage"][field] for row in report["attempts"]
                                      if row["usage"][field] is not None]]
                  })
    atomic_json(target, report)
