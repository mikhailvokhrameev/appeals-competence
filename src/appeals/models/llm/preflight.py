"""Technical diagnostics for synthetic votes and the local embedding artifact."""

import fcntl
import json
import os
from pathlib import Path

import yaml

from appeals.config import ConfigError
from appeals.experiments.budget import VerifiedProbeContext, run_technical_probes
from appeals.experiments.protocol import ProtocolError, artifact_identity, atomic_json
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


def _probe_groups(client, prompt_dir, protocol, settings, probe_context):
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
        responses = run_technical_probes(protocol, settings=settings, probes=schedule, request=request,
                                        probe_context=probe_context)
    return [
        {"prompt": name, "valid_votes": sum(item["valid_label"] for item in items), "responses": items}
        for (name, _), items in zip(groups, responses, strict=True)
    ]


def check_label_scoring(client, label_spec: dict, *, prompt_dir: Path | None = None,
                        settings=None, protocol: dict | None = None,
                        probe_context: VerifiedProbeContext | None = None) -> dict:
    """Describe the scoring contract and optionally diagnose fixed synthetic requests."""
    groups = []
    if client is not None and prompt_dir is not None:
        groups = _probe_groups(client, prompt_dir, protocol, settings, probe_context)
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
            "verified_context": {
                "context_window": probe_context.context_window,
                "tokenizer_fingerprint": probe_context.tokenizer_fingerprint,
            } if groups and probe_context is not None else None,
        },
    }


def load_verified_probe_context(path: Path) -> VerifiedProbeContext:
    """Load an author-verified tokenizer and deployment window from a private file."""
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        tokenizer_path = (path.parent / config["tokenizer_path"]).resolve()
        expected = config["tokenizer_fingerprint"]
        window = config["context_window"]
        actual = artifact_identity(tokenizer_path)["fingerprint"]
    except (KeyError, TypeError, OSError, ValueError, yaml.YAMLError, ProtocolError):
        raise ConfigError("invalid private probe context or inaccessible tokenizer artifact") from None
    if actual != expected:
        raise ConfigError("probe tokenizer fingerprint mismatch")
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path, local_files_only=True, trust_remote_code=False,
        )
        if artifact_identity(tokenizer_path)["fingerprint"] != actual:
            raise ConfigError("probe tokenizer artifact changed while loading")
    except (ImportError, OSError, ValueError, ProtocolError):
        raise ConfigError("cannot load the local probe tokenizer") from None

    def count_tokens(messages):
        try:
            token_ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=False,
            )
        except (TypeError, ValueError, RuntimeError):
            raise ConfigError("cannot count tokens using the verified chat template") from None
        if not isinstance(token_ids, list) or not all(type(token_id) is int for token_id in token_ids):
            raise ConfigError("verified chat template must return a flat list of token IDs")
        return len(token_ids)

    return VerifiedProbeContext(window, count_tokens, actual)


def private_manifest_path(settings) -> Path:
    directory = settings.data_dir.resolve()
    if any((parent / ".git").exists() for parent in (directory, *directory.parents)):
        raise ConfigError("private model manifest requires APPEALS_DATA_DIR outside Git")
    if directory.exists() and directory.stat().st_mode & 0o022:
        raise ConfigError("private model manifest requires APPEALS_DATA_DIR with owner-only write access")
    path = directory / "model-preflight.json"
    if path.is_symlink():
        raise ConfigError("private model manifest cannot be a symlink")
    return path


def load_research_context(path: Path, settings) -> VerifiedProbeContext:
    """Require completed technical probes for the same verified context."""
    context = load_verified_probe_context(path)
    try:
        diagnostic = json.loads(private_manifest_path(settings).read_text(encoding="utf-8"))["diagnostics"]
        verified = diagnostic["verified_context"]
        complete = diagnostic["complete"] is True and diagnostic["probe_status"] == "checked"
    except (OSError, ValueError, TypeError, KeyError):
        raise ConfigError("real LLM research requires a completed private probe manifest") from None
    if not complete or verified != {
        "context_window": context.context_window,
        "tokenizer_fingerprint": context.tokenizer_fingerprint,
    }:
        raise ConfigError("real LLM research requires completed probes matching the verified context")
    return context


def save_private_manifest(settings, result: dict) -> None:
    path = private_manifest_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = os.open(path.with_suffix(".lock"), os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(lock, "wb") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if result["diagnostics"]["probe_status"] == "not_run" and path.exists():
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
                previous["diagnostics"]["embedder"] = result["diagnostics"]["embedder"]
                result = previous
            except (ValueError, TypeError, KeyError):
                raise ConfigError("invalid existing private model manifest") from None
        result["diagnostics"]["execution_admitted"] = False
        atomic_json(path, result)
