"""Technical diagnostics for synthetic votes and the local embedding artifact."""

from pathlib import Path

from appeals.config import ConfigError
from appeals.experiments.budget import run_technical_probes
from appeals.experiments.protocol import ProtocolError, atomic_json
from appeals.models.embeddings import Embedder

SYNTHETIC_TEXTS = (
    "Синтетическое обращение: банк списал комиссию.",
    "Синтетическое обращение: во дворе не убирают мусор.",
)
PROMPTS = ("classify_v1", "verify_v1")
LABELS = {"да", "нет"}
VOTES = 3
TEMPERATURE = 0.7
MAX_TOKENS = 64


def _probe_groups(client, prompt_dir, protocol, settings):
    from appeals.models.llm.prompting import LLMPrompt

    prompts = {
        name: LLMPrompt(client, prompt_dir / f"{name}.md", scoring_mode="votes")
        for name in PROMPTS
    }
    groups = [(name, text) for name in prompts for text in SYNTHETIC_TEXTS]

    def request(spec):
        name, text = groups[spec["group"]]
        reply = client.complete(
            prompts[name]._messages(text), temperature=TEMPERATURE,
            logprobs=False, max_tokens=MAX_TOKENS, probe=True,
        )
        valid = not reply.failed and reply.text.strip().casefold() in LABELS
        return {
            "valid_label": valid,
            "finish_reason": reply.finish_reason,
            "completion_tokens": reply.completion_tokens,
            "response_chars": reply.response_chars,
            "server_version": reply.server_version,
            "server_fingerprint": reply.server_fingerprint,
            "rejected_status": reply.rejected_status,
        }

    schedule = [{"group": i, "requests": VOTES} for i in range(len(groups))]
    if protocol is None:
        # Each call still enforces probe admission at the transport boundary.
        responses = [[request(spec) for _ in range(VOTES)] for spec in schedule]
    else:
        if settings is None:
            raise ConfigError("probe protocol requires settings")
        responses = run_technical_probes(protocol, settings=settings, probes=schedule, request=request)
    return [
        {"prompt": name, "valid_votes": sum(item["valid_label"] for item in items), "responses": items}
        for (name, _), items in zip(groups, responses, strict=True)
    ]


def check_label_scoring(client, label_spec: dict, *, prompt_dir: Path | None = None,
                        settings=None, protocol: dict | None = None) -> dict:
    """Describe the scoring contract and optionally diagnose fixed synthetic requests."""
    groups = []
    if client is not None and prompt_dir is not None:
        groups = _probe_groups(client, prompt_dir, protocol, settings)
    embedder = {"fingerprint": None, "status": "not_checked"}
    if settings is not None:
        try:
            fingerprint = Embedder(settings.embedder_path, settings.cache_dir).artifact_fingerprint()
        except (OSError, ProtocolError):
            embedder["status"] = "local_artifact_unavailable"
        else:
            embedder = {"fingerprint": fingerprint, "status": "identified"}

    return {
        "eligible_logprobs": False,
        "scoring_method": None,
        "reason": "Adapter has no guaranteed full-label likelihood contract; explicitly choose votes.",
        "synthetic_only": True,
        "diagnostics": {
            "execution_admitted": False,
            "scoring": "votes",
            "n_runs": VOTES,
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
            "probe_status": "checked" if groups else "not_run",
            "complete": all(group["valid_votes"] == VOTES for group in groups) if groups else None,
            "groups": groups,
            "immutable_server_version": None,
            "reproducibility_limitations": [
                "Generic chat transport does not attest an immutable deployment version.",
                "Votes at nonzero temperature may vary between requests.",
            ],
            "embedder": embedder,
        },
    }


def save_private_manifest(settings, result: dict) -> None:
    directory = settings.data_dir.resolve()
    if any((parent / ".git").exists() for parent in (directory, *directory.parents)):
        raise ConfigError("private model manifest requires APPEALS_DATA_DIR outside Git")
    atomic_json(directory / "model-preflight.json", result)
