"""Подготовить приватные конфигурации dev для базовых методов."""
from pathlib import Path
import argparse

import yaml

from appeals.config import load_settings
from appeals.models.embeddings import Embedder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="новый каталог вне репозитория")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if output.is_relative_to(root):
        parser.error("каталог конфигурации должен находиться вне репозитория")

    settings = load_settings(root / ".env")
    fingerprint = Embedder(settings.embedder_path, settings.cache_dir).artifact_fingerprint()
    protocol = yaml.safe_load((root / "experiments/configs/protocol.yaml").read_text())
    config = yaml.safe_load((root / "experiments/configs/exp1_base.yaml").read_text())

    protocol["execution_admitted"] = True
    protocol["stage_limits"] = {"dev": {
        "max_lr_fits": 1632,
        "max_policy_optimizations": 0,
        "max_logical_llm_calls": 0,
        "max_tokens": 0,
        "max_network_attempts": 0,
    }}
    encoder = protocol["methods"]["encoder_lr"]["fixed_proposal"]
    encoder["embedder_artifact"] = fingerprint
    encoder["device"] = "cuda"
    config["split_name"] = "exp1"
    config["execution_admitted"] = True
    config["protocol"] = "protocol.yaml"
    config["protocol_path_base"] = "config"

    output.mkdir(mode=0o700)
    for name, value in (("protocol.yaml", protocol), ("exp1_base.yaml", config)):
        with (output / name).open("x", encoding="utf-8") as file:
            yaml.safe_dump(value, file, allow_unicode=True, sort_keys=False)
    print("Конфигурации dev подготовлены")


if __name__ == "__main__":
    main()
