"""Contract and transport for the grouped experiment's API-only profile."""

from __future__ import annotations

from dataclasses import dataclass

from openai import DefaultHttpxClient, OpenAI

from appeals.experiments.protocol import digest
from collect_exp1_dev_votes import COMPONENTS, Job, VOTES, collect, summary
from run_exp1_llm_exploratory import MAX_OUTPUT_TOKENS


class APIProfileError(ValueError):
    """The API-only profile or its admitted limits cannot support this batch."""


@dataclass(frozen=True)
class APIProfile:
    max_input_bytes: int
    execution_admitted: bool
    limits: dict

    @classmethod
    def from_registry(cls, profile, frozen_limit):
        expected_input = {"max_input_bytes": frozen_limit, "over_limit": "abort_before_requests",
                          "tokenizer_context": "unavailable", "server_context_rejection": "record_missing_vote"}
        expected_output = {"max_tokens_requested": MAX_OUTPUT_TOKENS, "usage": "reported_fields_only",
                           "incomplete_votes": "block_complete_comparison"}
        transport = profile["transport"]
        if (profile["profile_version"] != "exp1-grouped-api-1" or type(frozen_limit) is not int
                or frozen_limit < 1 or profile["input"] != expected_input or profile["output"] != expected_output
                or type(transport["max_attempts_per_vote"]) is not int
                or transport["max_attempts_per_vote"] != 1
                or type(profile["execution_admitted"]) is not bool
                or not isinstance(transport["stage_limits"], dict)):
            raise APIProfileError("профиль API не соответствует зафиксированному контракту")
        return cls(frozen_limit, profile["execution_admitted"], transport["stage_limits"])

    def validate_limits(self, estimate):
        for metric in ("logical_llm_calls", "network_attempts"):
            limit = self.limits.get(f"max_{metric}")
            if type(limit) is not int or limit < estimate[metric]:
                raise APIProfileError("план превышает лимит либо лимит API не задан")

    @property
    def max_attempts(self):
        return self.limits["max_network_attempts"]


def score_jobs(models, texts):
    """Render the complete batch with the frozen prompts before touching the API."""
    if set(models) != {name for name, _, _ in COMPONENTS}:
        raise APIProfileError("для общего сравнения нужны три зафиксированных LLM-компонента")
    return [
        Job(name, position, model._messages(text))
        for name, model in models.items()
        for position, text in enumerate(texts)
    ]


def collect_api_votes(db, settings, profile, jobs, *, expected_backend, timeout_seconds=60):
    """Execute an admitted batch against an already bound private vote checkpoint.

    The calling holdout executor owns reservation, split binding and the run lock.
    This function owns the network limits and does not retry transport requests.
    """
    if not profile.execution_admitted or settings.fake_backends:
        raise APIProfileError("исполнитель требует явного допуска реального этапа")
    if any(job.size > profile.max_input_bytes for job in jobs):
        raise APIProfileError("часть промптов превышает байтовый лимит; запросы не отправлены")
    votes = len(jobs) * VOTES
    profile.validate_limits({"logical_llm_calls": votes, "network_attempts": votes})
    url, key, model = settings.require_llm()
    if digest([url, model, settings.llm_deployment_version]) != expected_backend:
        raise APIProfileError("текущий LLM-бэкенд отличается от зафиксированного")
    with OpenAI(base_url=url, api_key=key, timeout=timeout_seconds, max_retries=0,
                http_client=DefaultHttpxClient(follow_redirects=False)) as sdk:
        collect(db, sdk.chat.completions, model, jobs, profile, record_context_rejection=True)
    report = summary(db, jobs, profile)
    report["context_rejections"] = dict(db.execute("""SELECT component, count(*) FROM attempts
        WHERE status = 'context_rejected' GROUP BY component"""))
    return report
