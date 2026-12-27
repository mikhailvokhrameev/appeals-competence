"""CLI orchestration of the protected grouped experiment using its existing checkpoints."""

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys

import yaml

from appeals.config import ConfigError
from appeals.data.split import Split
from appeals.experiments.grouped import BASE_METHODS, COMPONENTS, MAX_OUTPUT_TOKENS, ROUTES, components_for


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


METHODS = (*BASE_METHODS, *(name for name, _, _ in COMPONENTS), *ROUTES)


def validate(args, cfg, settings, root):
    if args.data or args.fake or args.force or args.new_dev or args.dev_sources or args.probe_context:
        raise ConfigError("защищённый профиль требует реального режима и текущих контрольных точек")
    if args.stage not in {"dev", "policies", "holdout"}:
        raise ConfigError("защищённый профиль требует явной стадии dev, policies или holdout")
    if args.stage == "holdout" and (args.votes_dir or args.policies_dir):
        raise ConfigError("holdout использует замороженный комплект; --votes-dir и --policies-dir относятся к dev и policies")
    if args.stage != "dev" and args.results_dir:
        raise ConfigError("--out в защищённом профиле относится к базовому dev; замороженный комплект и holdout хранятся в APPEALS_DATA_DIR")
    if args.methods and (args.stage != "dev" or set(args.methods) - set(METHODS)):
        raise ConfigError("выбор отдельных методов защищённого профиля допустим только на dev")
    if cfg.get("name") != "exp1_base" or cfg.get("split_name") != "exp1":
        raise ConfigError("нужен допущенный базовый конфиг общего разбиения exp1")
    if args.stage == "dev":
        protocol = yaml.safe_load(Path(cfg["protocol"]).read_text())
        if cfg.get("execution_admitted") is not True or protocol.get("execution_admitted") is not True:
            raise ConfigError("для dev нужен допущенный базовый протокол")
    if settings.data_dir.resolve().is_relative_to(root):
        raise ConfigError("защищённое состояние должно быть вне репозитория")
    if args.api_profile.resolve().is_relative_to(root):
        raise ConfigError("нужен приватный профиль допуска")
    profile = yaml.safe_load(args.api_profile.read_text())
    api = APIProfile.from_registry(profile, profile["input"]["max_input_bytes"])
    if not api.execution_admitted:
        raise ConfigError("профиль API не допущен")
    api.validate_limits({"logical_llm_calls": 1, "network_attempts": 1})
    if args.stage == "holdout" and not (args.base_python and args.base_source):
        raise ConfigError("для holdout нужны --base-python и --base-source")
    return api


def execute(args, cfg, settings, root, run_base, prepare_split):
    cfg = {**cfg, "protocol": str((root / cfg["protocol"]).resolve())}
    try:
        profile = validate(args, cfg, settings, root)
    except APIProfileError as error:
        raise ConfigError(f"{args.stage}: {error}") from None
    config = Path(args.config).resolve()
    directory = settings.data_dir.resolve() / "grouped-dev"
    votes = (args.votes_dir or directory / "votes").resolve()
    policies = (args.policies_dir or directory / "policies").resolve() / "dev-policies.json"
    if policies.is_symlink() or any(path.is_relative_to(root) for path in (votes, policies.resolve())):
        raise ConfigError("голоса и политики должны храниться вне репозитория")

    def step(script, *arguments):
        result = subprocess.run([sys.executable, str(root / "scripts" / (script + ".py")),
                                 "--config", str(config), *map(str, arguments)], cwd=root)
        if result.returncode:
            raise ConfigError(f"{args.stage}: {script} не завершён")

    if args.stage == "holdout":
        step("run_exp1_grouped_holdout", "--api-profile", args.api_profile.resolve(),
             "--protocol", Path(cfg["protocol"]).resolve(),
             "--base-python", args.base_python.resolve(), "--base-source", args.base_source.resolve(),
             "--execute")
        return

    limit = profile.max_input_bytes
    if args.stage == "dev":
        names = set(components_for(args.methods or METHODS))
        base = names & set(BASE_METHODS)
        if base:
            run_base([name for name in BASE_METHODS if name in base])
        if names - set(BASE_METHODS):
            if not base:
                prepare_split()
            limits = profile.limits
            attempts = min(limits["max_logical_llm_calls"], limits["max_network_attempts"])
            step("collect_exp1_dev_votes", "--admit-real", "--out", votes,
                 "--max-input-bytes", limit, "--max-attempts", attempts,
                 "--methods", *sorted(names - set(BASE_METHODS)))
            if args.methods:
                for method in dict.fromkeys(args.methods):
                    if method not in BASE_METHODS:
                        step("fit_exp1_dev_policies", "--votes", votes, "--out",
                             policies.parent.with_name(policies.parent.name + "-individual") / method, "--methods", method)
        return

    split = Split.load(settings.data_dir / "splits" / "exp1.json")
    bundle = settings.data_dir / "frozen" / f"exp1-grouped-{split.fingerprint()}"
    if not policies.is_file():
        step("fit_exp1_dev_policies", "--votes", votes, "--out", policies.parent)
    step("freeze_exp1_grouped_dev", "--votes", votes, "--policies", policies,
         "--max-input-bytes", limit)
    if not (bundle / "three-outcomes.protocol.json").is_file():
        step("freeze_exp1_grouped_three_outcomes", "--votes", votes)
    else:
        import json
        from appeals.experiments.protocol import digest

        for filename in ("protocol.json", "three-outcomes.protocol.json"):
            seal = json.loads((bundle / filename).read_text())
            claimed = seal.pop("protocol_hash")
            if digest(seal) != claimed:
                raise ConfigError("печать сохранённых политик изменилась")
            if filename == "protocol.json":
                if seal["config"]["max_input_bytes"] != limit:
                    raise ConfigError("профиль API отличается от замороженного")
                parent_hash = claimed
            elif seal["config"]["parent_protocol_hash"] != parent_hash:
                raise ConfigError("политики относятся к другому комплекту")
