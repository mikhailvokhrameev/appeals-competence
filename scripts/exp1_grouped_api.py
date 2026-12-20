"""Contract and transport for the grouped experiment's API-only profile."""

from __future__ import annotations

from openai import DefaultHttpxClient, OpenAI

from appeals.experiments.protocol import digest
from collect_exp1_dev_votes import COMPONENTS, Job, VOTES, collect, summary
from appeals.experiments.grouped_execution import APIProfile, APIProfileError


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
        collect(db, sdk.chat.completions, model, jobs, profile, record_context_rejection=True, single_attempt=True)
    report = summary(db, jobs, profile)
    report["context_rejections"] = dict(db.execute("""SELECT component, count(*) FROM attempts
        WHERE status = 'context_rejected' GROUP BY component"""))
    return report
