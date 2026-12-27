"""Подготовить конфиг для расчёта dev с одной few-shot конфигурацией."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from appeals.config import load_experiment_config, load_settings
from appeals.data.split import Split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="конфиг полного плана exp1")
    parser.add_argument("output", type=Path, help="новый каталог вне репозитория")
    parser.add_argument("--fixed-hybrid-encoder", action="store_true",
                        help="использовать C и веса классов победителя базового dev в гибриде")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if output.is_relative_to(root) or output.exists():
        parser.error("укажите новый каталог вне репозитория")

    config = load_experiment_config(args.config)
    protocol = yaml.safe_load(Path(config["protocol"]).read_text(encoding="utf-8"))
    if config["name"] != "exp1" or config["protocol_version"] != protocol["protocol_version"]:
        parser.error("ожидается полный конфиг exp1 с той же версией протокола")
    if len(config["methods"]) != len({item["method"] for item in config["methods"]}):
        parser.error("методы должны быть уникальны")
    methods = protocol["methods"]
    few = methods["llm_few"]["candidates"]
    selected = [index for index, candidate in enumerate(few) if candidate == {"k_shot": 4}]
    if len(selected) != 1:
        parser.error("в исходном протоколе ожидается один кандидат few-shot с четырьмя примерами")
    index = selected[0]
    hybrid = [candidate for candidate in methods["hybrid"]["candidates"] if candidate["few_candidate"] == index]
    if args.fixed_hybrid_encoder:
        if config.get("split_name", config["name"]) != "exp1":
            parser.error("для выбора эмбеддера требуется сохранённое разбиение exp1")
        settings = load_settings(root / ".env")
        split = Split.load(settings.data_dir / "splits" / "exp1.json")
        state = json.loads((settings.data_dir / "runs/exp1_base/encoder_lr/dev.json").read_text(encoding="utf-8"))
        if (state["split_fingerprint"] != split.fingerprint()
                or state["data_hash"] != split.params["data_hash"]
                or state["beta"] != config["beta"]
                or state["selected_spec"]["method"] != "encoder_lr"):
            parser.error("базовый dev не соответствует данным, разбиению или метрике плана")
        selected_encoder = state["selected_spec"]
        encoder_grid = methods["encoder_lr"]["candidates"]
        hybrid = [
            candidate for candidate in hybrid
            if all(selected_encoder[key] == value for key, value in
                   encoder_grid[candidate["encoder_candidate"]].items())
        ]
        if len(hybrid) != 1:
            parser.error("победителю базового dev должен соответствовать один кандидат гибрида")
        methods["hybrid"]["range_rationale"] = (
            "Fixed configuration: encoder hyperparameters from baseline dev and four few-shot examples."
        )
    if not hybrid:
        parser.error("в исходном протоколе нет варианта гибрида с четырьмя примерами")
    methods["llm_few"]["candidates"] = [few[index]]
    methods["llm_few"]["range_rationale"] = "One fixed proposal: two examples per class from train."
    methods["hybrid"]["candidates"] = [{**candidate, "few_candidate": 0} for candidate in hybrid]
    suffix = ".fixed-hybrid-plan" if args.fixed_hybrid_encoder else ".fixed-few-plan"
    version = protocol["protocol_version"] + suffix
    protocol.update(protocol_version=version, execution_admitted=False, stage_limits={})
    config.update(protocol_version=version, execution_admitted=False, protocol="protocol.yaml",
                  protocol_path_base="config")

    output.mkdir(mode=0o700)
    for name, value in (("protocol.yaml", protocol), ("exp1.yaml", config)):
        with (output / name).open("x", encoding="utf-8") as file:
            yaml.safe_dump(value, file, allow_unicode=True, sort_keys=False)


if __name__ == "__main__":
    main()
