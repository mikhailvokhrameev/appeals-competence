import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from appeals import cli
from appeals.models import registry
from appeals.models.llm import LLMConfigError, LLMUnavailableError
from appeals.models.trivial import AllCB

SMOKE = Path(__file__).resolve().parents[1] / "experiments" / "configs" / "smoke.yaml"


@pytest.fixture
def env(tmp_path, monkeypatch):
    """APPEALS_DATA_DIR и результаты — во временном каталоге; .env разработчика не читается."""
    data = tmp_path / "data"
    monkeypatch.setenv("APPEALS_DATA_DIR", str(data))
    monkeypatch.delenv("APPEALS_CACHE_DIR", raising=False)
    monkeypatch.delenv("APPEALS_FAKE_BACKENDS", raising=False)
    monkeypatch.chdir(tmp_path)
    return data, tmp_path / "results"


def _run(stage, results, *extra, config=SMOKE):
    return cli.main(["run", str(config), "--stage", stage, "--results-dir", str(results), *extra])


def _config(tmp_path, **changes):
    """Копия smoke.yaml с изменёнными ключами верхнего уровня (`split` — дополняется)."""
    cfg = yaml.safe_load(SMOKE.read_text(encoding="utf-8"))
    split = changes.pop("split", None)
    if split is not None:
        cfg["split"] = {**cfg["split"], **split}
    cfg.update(changes)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def _refused(capsys, *args, **kwargs):
    """Прогон завершается кодом 2 с одной строкой «ошибка: …» в stderr; возвращает её."""
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        _run(*args, **kwargs)
    assert exc.value.code == 2
    err = capsys.readouterr().err.strip()
    assert err.startswith("ошибка: ") and len(err.splitlines()) == 1 and "Traceback" not in err
    return err


def test_cli_smoke_dev_then_holdout(env, capsys):
    data, results = env
    assert _run("dev", results) == 0
    assert _run("holdout", results) == 0
    for stage in ("dev", "holdout"):
        out = results / "smoke" / "all_cb" / stage
        assert (out / "metrics.json").exists() and (out / "manifest.json").exists()
    assert (data / "splits" / "smoke.json").exists()
    assert (data / "runs" / "smoke" / "all_cb" / "holdout_scores.csv").exists()
    metrics = json.loads((results / "smoke" / "all_cb" / "holdout" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["metrics"]["recall"][0] == 1.0
    assert metrics["hypotheses"]


def test_cli_holdout_needs_dev(env):
    _, results = env
    with pytest.raises(SystemExit):
        _run("holdout", results)


def test_cli_holdout_twice_needs_force(env, capsys):
    data, results = env
    _run("dev", results)
    _run("holdout", results)
    with pytest.raises(SystemExit):
        _run("holdout", results)
    assert _run("holdout", results, "--force") == 0
    assert "docs/journal" in capsys.readouterr().out
    assert (data / "locks" / "overrides.log").exists()


def test_cli_second_holdout_refused_cleanly(env, capsys, sample_df):
    data, results = env
    _run("dev", results)
    _run("holdout", results)
    err = _refused(capsys, "holdout", results)
    assert "results_written" in err and "--force" in err
    assert not any(i in err for i in sample_df.id)


def test_cli_force_writes_next_holdout_dir(env):
    data, results = env
    base = results / "smoke" / "all_cb"
    _run("dev", results)
    _run("holdout", results)
    first = (base / "holdout" / "metrics.json").read_bytes()
    assert _run("holdout", results, "--force") == 0
    assert _run("holdout", results, "--force") == 0
    assert (base / "holdout" / "metrics.json").read_bytes() == first
    for n in (2, 3):
        manifest = json.loads((base / f"holdout-{n}" / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["holdout_evaluations"] == n
    access = (data / "locks" / "holdout_access.log").read_text(encoding="utf-8").strip().splitlines()
    assert len(access) == 3


def test_cli_manifests_record_frozen_state_and_git(env):
    data, results = env
    _run("dev", results)
    _run("holdout", results)
    base = results / "smoke" / "all_cb"
    dev = json.loads((base / "dev" / "manifest.json").read_text(encoding="utf-8"))
    hold = json.loads((base / "holdout" / "manifest.json").read_text(encoding="utf-8"))
    assert dev["frozen"] == {} and hold["frozen"] == {} and hold["holdout_frozen"] == {}
    assert hold["holdout_evaluations"] == 1
    assert isinstance(dev["git_dirty"], bool) and isinstance(hold["git_dirty"], bool)
    state = json.loads((data / "runs" / "smoke" / "all_cb" / "dev.json").read_text(encoding="utf-8"))
    assert hold["dev_git_commit"] == state["git_commit"] == dev["git_commit"]
    metrics = json.loads((base / "holdout" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["metrics"]["n_boot_valid"]["precision"] == 500
    locks = list((data / "locks").glob("*.lock"))
    assert [json.loads(p.read_text(encoding="utf-8"))["status"] for p in locks] == ["results_written"]


def test_cli_leak_leaves_started_lock_and_clean_error(env, capsys, sample_df, tmp_path):
    data, results = env
    _run("dev", results)
    leaky = _config(tmp_path, hypotheses=[f"обращение {sample_df.id.iloc[0]}"])
    err = _refused(capsys, "holdout", results, config=leaky)
    assert "сырые данные" in err and sample_df.id.iloc[0] not in err
    assert not (results / "smoke" / "all_cb" / "holdout").exists()
    err = _refused(capsys, "holdout", results)
    assert "started" in err


def test_cli_unknown_method_clean_error(env, capsys, tmp_path):
    _, results = env
    err = _dev_failed(capsys, results, _config(tmp_path, methods=[{"method": "nope"}]))
    assert "nope" in err[0] and err[-1] == "ошибка: dev не завершён для 1 из 1 методов: nope"


def _dev_failed(capsys, results, cfg):
    """dev завершается кодом 2; stderr — строка на каждый упавший метод и итоговая «ошибка: …»."""
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        _run("dev", results, config=cfg)
    assert exc.value.code == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert err[-1].startswith("ошибка: ") and "Traceback" not in "\n".join(err)
    return err


class Refuser(AllCB):
    """Отказ (NaN) на каждом обращении — харнесс останавливает dev этого метода."""

    def predict_proba(self, texts, meta):
        return np.full(len(texts), np.nan)


def test_dev_continues_after_failed_method(env, capsys, tmp_path):
    _, results = env
    cfg = _config(tmp_path, methods=[{"method": "refuser"}, {"method": "all_cb"}])
    with registry.override("refuser", Refuser):
        err = _dev_failed(capsys, results, cfg)
    assert (results / "smoke" / "all_cb" / "dev" / "metrics.json").exists()
    assert not (results / "smoke" / "refuser").exists()
    assert err[0].startswith("dev refuser: не завершён — ") and "не конечных оценок" in err[0]
    assert err[-1] == "ошибка: dev не завершён для 1 из 2 методов: refuser"


@pytest.mark.parametrize("error", [LLMConfigError("LLM вернул 401: проверьте LLM_* в .env"),
                                   LLMUnavailableError("LLM не ответил на пробу logprobs")])
def test_llm_errors_are_clean(env, capsys, tmp_path, error):
    class Broken(AllCB):
        def predict_proba(self, texts, meta):
            raise error

    _, results = env
    with registry.override("broken", Broken):
        err = _dev_failed(capsys, results, _config(tmp_path, methods=[{"method": "broken"}]))
    assert str(error) in err[0]


def test_llm_identity(settings):
    llm = dataclasses.replace(settings, llm_base_url="https://host-a:8000/v1", llm_model="m1")
    assert cli._llm_identity({"method": "all_cb"}, llm) is None
    assert cli._llm_identity({"method": "llm_zero"}, llm) == {"model": "m1", "host": "host-a:8000"}
    hybrid = {"method": "hybrid", "cheap": {"method": "tfidf_lr"}, "llm": {"method": "llm_few", "k_shot": 2}}
    assert cli._llm_identity(hybrid, llm) == {"model": "m1", "host": "host-a:8000"}
    assert cli._llm_identity({"method": "cascade"}, dataclasses.replace(llm, fake_backends=True)) == {"fake": True}


def test_holdout_refuses_changed_llm_without_naming_it(env, tmp_path, capsys):
    out = tmp_path / "out"
    cfg = _config(tmp_path, methods=[{"method": "llm_zero"}])
    args = ["run", str(cfg), "--data", "synthetic", "--fake", "--out", str(out)]
    assert cli.main([*args, "--stage", "dev"]) == 0
    path = out / "_state" / "runs" / "smoke" / "llm_zero" / "dev.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    assert state["llm"] == {"fake": True}
    state["llm"] = {"model": "secret-model", "host": "secret-host"}
    path.write_text(json.dumps(state), encoding="utf-8")
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        cli.main([*args, "--stage", "holdout"])
    err = capsys.readouterr().err
    assert exc.value.code == 2 and "LLM" in err and "secret" not in err
    assert not (out / "_state" / "locks").exists()


@pytest.mark.parametrize("split", [{"n_folds": 1}, {"n_repeats": 0}, {"holdout_frac": 0}, {"folds": 3}])
def test_cli_bad_split_params_clean_error(env, capsys, tmp_path, split):
    _, results = env
    err = _refused(capsys, "dev", results, config=_config(tmp_path, split=split))
    assert next(iter(split)) in err


def test_cli_split_tied_to_data_version(env, capsys):
    data, results = env
    _run("dev", results)
    path = data / "splits" / "smoke.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert len(saved["params"]["data_hash"]) == 64
    saved["params"]["data_hash"] = "0" * 64
    path.write_text(json.dumps(saved), encoding="utf-8")
    err = _refused(capsys, "dev", results)
    assert "данные изменились" in err and "smoke.json" in err


def test_cli_reuses_split(env):
    data, results = env
    _run("dev", results)
    path = data / "splits" / "smoke.json"
    before = path.read_text(encoding="utf-8")
    _run("dev", results)
    assert path.read_text(encoding="utf-8") == before


def test_out_is_alias_of_results_dir(env, tmp_path):
    data, _ = env
    out = tmp_path / "via_out"
    assert cli.main(["run", str(SMOKE), "--stage", "dev", "--out", str(out)]) == 0
    assert (out / "smoke" / "all_cb" / "dev" / "metrics.json").exists()


def test_data_synthetic_keeps_real_data_dir_untouched(env, tmp_path, monkeypatch):
    data, _ = env
    data.mkdir()
    out = tmp_path / "out"
    # конфиг указывает на другие данные — в режиме synthetic блок data игнорируется
    cfg = _config(tmp_path, data={"labeled": ["nope.xlsx"], "rule": "nope.yaml"})
    rc = cli.main(["run", str(cfg), "--stage", "dev", "--data", "synthetic", "--out", str(out)])
    assert rc == 0
    assert list(data.iterdir()) == []
    assert (out / "_state" / "splits" / "smoke.json").exists()
    assert (out / "_state" / "runs" / "smoke" / "all_cb" / "dev.json").exists()
    assert (out / "smoke" / "all_cb" / "dev" / "metrics.json").exists()


def test_data_synthetic_works_without_data_dir_env(env, tmp_path, monkeypatch):
    monkeypatch.delenv("APPEALS_DATA_DIR")
    assert cli.main(["run", str(SMOKE), "--stage", "dev", "--data", "synthetic", "--out", str(tmp_path / "o")]) == 0
    # без synthetic переменная по-прежнему обязательна
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", str(SMOKE), "--stage", "dev", "--out", str(tmp_path / "o2")])
    assert exc.value.code == 2


def test_data_synthetic_holdout_uses_same_state(env, tmp_path):
    out = tmp_path / "out"
    base = ["run", str(SMOKE), "--data", "synthetic", "--out", str(out)]
    assert cli.main([*base, "--stage", "dev"]) == 0
    assert cli.main([*base, "--stage", "holdout"]) == 0
    assert (out / "_state" / "locks").exists()
    assert (out / "smoke" / "all_cb" / "holdout" / "metrics.json").exists()


def test_fake_flag_selects_fake_embedder(env, tmp_path):
    out = tmp_path / "out"
    cfg = _config(tmp_path, methods=[{"method": "encoder_lr"}])
    assert cli.main(["run", str(cfg), "--stage", "dev", "--data", "synthetic", "--fake", "--out", str(out)]) == 0
    assert (out / "smoke" / "encoder_lr" / "dev" / "metrics.json").exists()
    manifest = json.loads((out / "smoke" / "encoder_lr" / "dev" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["frozen"]["embedder"] == "fake"


def test_fake_refused_on_real_data_flag(env, tmp_path, capsys):
    data, results = env
    err = _refused(capsys, "holdout", results, "--fake")
    assert "--data synthetic" in err
    assert not data.exists() and not results.exists()


def test_fake_refused_on_real_data_env(env, tmp_path, monkeypatch, capsys):
    data, results = env
    monkeypatch.setenv("APPEALS_FAKE_BACKENDS", "1")
    err = _refused(capsys, "dev", results)
    assert "APPEALS_FAKE_BACKENDS" in err
    assert not data.exists() and not results.exists()


def test_fake_env_allowed_with_synthetic(env, tmp_path, monkeypatch):
    monkeypatch.setenv("APPEALS_FAKE_BACKENDS", "1")
    assert cli.main(["run", str(SMOKE), "--stage", "dev", "--data", "synthetic", "--out", str(tmp_path / "o")]) == 0


def test_synthetic_default_out_is_smoke_dir(env, tmp_path, monkeypatch):
    smoke = tmp_path / "default_smoke"
    monkeypatch.setattr(cli, "SMOKE_RESULTS_DIR", smoke)
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path / "must_stay_empty")
    assert cli.main(["run", str(SMOKE), "--stage", "dev", "--data", "synthetic"]) == 0
    assert (smoke / "smoke" / "all_cb" / "dev" / "metrics.json").exists()
    assert (smoke / "_state" / "splits" / "smoke.json").exists()
    assert not (tmp_path / "must_stay_empty").exists()
    # явный --out главнее
    other = tmp_path / "explicit"
    assert cli.main(["run", str(SMOKE), "--stage", "dev", "--data", "synthetic", "--out", str(other)]) == 0
    assert (other / "smoke" / "all_cb" / "dev" / "metrics.json").exists()


def test_manifest_data_source(env, tmp_path):
    data, results = env
    out = tmp_path / "syn"
    assert cli.main(["run", str(SMOKE), "--stage", "dev", "--data", "synthetic", "--out", str(out)]) == 0
    manifest = json.loads((out / "smoke" / "all_cb" / "dev" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["data_source"] == "synthetic"
    assert _run("dev", results) == 0
    manifest = json.loads((results / "smoke" / "all_cb" / "dev" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["data_source"] == "real"


class Flaky(AllCB):
    fail = False

    def predict_proba(self, texts, meta):
        if Flaky.fail:
            raise RuntimeError("boom")
        return super().predict_proba(texts, meta)


def test_cli_failed_method_leaves_no_locks(env, tmp_path):
    data, results = env
    cfg = _config(tmp_path, methods=[{"method": "all_cb"}, {"method": "flaky"}])
    with registry.override("flaky", Flaky):
        Flaky.fail = False
        assert _run("dev", results, config=cfg) == 0
        Flaky.fail = True
        try:
            with pytest.raises(RuntimeError):
                _run("holdout", results, config=cfg)
            assert not (data / "locks").exists()
        finally:
            Flaky.fail = False
        assert _run("holdout", results, config=cfg) == 0
    assert len(list((data / "locks").glob("*.lock"))) == 2


def test_cli_all_locked_methods_named(env, capsys, tmp_path):
    data, results = env
    cfg = _config(tmp_path, methods=[{"method": "all_cb"}, {"method": "keywords"}])
    _run("dev", results, config=cfg)
    _run("holdout", results, config=cfg)
    err = _refused(capsys, "holdout", results, config=cfg)
    assert "all_cb" in err and "keywords" in err


def test_cli_partially_locked_names_only_locked(env, capsys, tmp_path):
    data, results = env
    _run("dev", results)
    _run("holdout", results)
    cfg = _config(tmp_path, methods=[{"method": "all_cb"}, {"method": "keywords"}])
    _run("dev", results, config=cfg)
    err = _refused(capsys, "holdout", results, config=cfg)
    assert "all_cb" in err and "keywords" not in err
    assert len(list((data / "locks").glob("*.lock"))) == 1


def test_cli_force_two_methods(env, tmp_path):
    data, results = env
    cfg = _config(tmp_path, methods=[{"method": "all_cb"}, {"method": "keywords"}])
    _run("dev", results, config=cfg)
    _run("holdout", results, config=cfg)
    assert _run("holdout", results, "--force", config=cfg) == 0
    log = (data / "locks" / "overrides.log").read_text(encoding="utf-8").strip().splitlines()
    assert len(log) == 2
    for m in ("all_cb", "keywords"):
        assert (results / "smoke" / m / "holdout-2" / "metrics.json").exists()


def _check(capsys, *args):
    capsys.readouterr()
    code = cli.main(["check-data", *map(str, args)])
    return code, capsys.readouterr().out


def test_check_data_synthetic_prints_aggregates(env, tmp_path, capsys, monkeypatch, sample_df):
    monkeypatch.setattr(cli, "SMOKE_RESULTS_DIR", tmp_path / "smoke")
    code, out = _check(capsys, SMOKE, "--data", "synthetic")
    assert code == 0
    for part in ("labeled.jsonl: строк ", "«не ЦБ»", "разбиение"):
        assert part in out
    assert not any(str(i) in out for i in sample_df["id"])
    assert not (tmp_path / "smoke").exists()


def test_check_data_reports_split_mismatch(env, capsys):
    data, results = env
    _run("dev", results)
    path = data / "splits" / "smoke.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["params"]["data_hash"] = "0" * 64
    path.write_text(json.dumps(saved), encoding="utf-8")
    code, out = _check(capsys, SMOKE)
    assert code == 0 and "data_hash не совпадает" in out


def _data_cfg(tmp_path, rule_text, labeled=("banks.xlsx",)):
    d = tmp_path / "d"
    d.mkdir(exist_ok=True)
    (d / "label_rule.yaml").write_text(rule_text, encoding="utf-8")
    return _config(tmp_path, data={"dir": str(d), "labeled": list(labeled), "rule": "label_rule.yaml"})


def _clean_exit(capsys, call):
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        call()
    assert exc.value.code == 2
    err = capsys.readouterr().err.strip()
    assert err.startswith("ошибка: ") and len(err.splitlines()) == 1 and "Traceback" not in err
    return err


def test_missing_labeled_file_clean_error(env, tmp_path, capsys):
    cfg = _data_cfg(tmp_path, "other_body_codes: [SYN-X]\nknown_codes: [SYN-X, SYN-CB]\n")
    err = _clean_exit(capsys, lambda: cli.main(["check-data", str(cfg)]))
    assert "banks.xlsx" in err
    err = _clean_exit(capsys, lambda: _run("dev", env[1], config=cfg))
    assert "banks.xlsx" in err


def test_bad_label_rule_clean_error(env, tmp_path, capsys):
    cfg = _data_cfg(tmp_path, "other_body_codes: [SYN-X]\nknown_codes: [SYN-CB]\n", labeled=("banks.jsonl",))
    (tmp_path / "d" / "banks.jsonl").write_text("", encoding="utf-8")
    err = _clean_exit(capsys, lambda: cli.main(["check-data", str(cfg)]))
    assert "label_rule.yaml" in err
    err = _clean_exit(capsys, lambda: _run("dev", env[1], config=cfg))
    assert "label_rule.yaml" in err


def test_xlsx_example_rule_is_valid():
    from appeals.data.labels import LabelRule
    from appeals.data.schema import REQUIRED_FIELDS

    rule = LabelRule.from_yaml(cli.REPO_ROOT / "data" / "synthetic-sample" / "label_rule.xlsx-example.yaml")
    assert set(rule.columns.values()) == set(REQUIRED_FIELDS)
    assert all(c.startswith("SYN-") for c in rule.known_codes | rule.other_body_codes)


@pytest.mark.parametrize("rule_text", [
    "",
    "known_codes: [SYN-CB\nother_body_codes: [SYN-X]\n",
    "other_body_codes: 5\nknown_codes: [SYN-CB]\n",
    "- SYN-CB\n",
])
def test_broken_label_rule_file_clean_error(env, tmp_path, capsys, rule_text):
    cfg = _data_cfg(tmp_path, rule_text, labeled=("banks.jsonl",))
    (tmp_path / "d" / "banks.jsonl").write_text("", encoding="utf-8")
    err = _clean_exit(capsys, lambda: cli.main(["check-data", str(cfg)]))
    assert "label_rule.yaml" in err and "SYN-" not in err


def test_duplicate_method_in_config_clean_error(env, tmp_path, capsys):
    data, results = env
    cfg = _config(tmp_path, methods=[{"method": "all_cb"}, {"method": "all_cb"}])
    for stage in ("dev", "holdout"):
        err = _clean_exit(capsys, lambda: _run(stage, results, config=cfg))
        assert "all_cb" in err
    assert not (data / "locks").exists()


def test_fake_cascade_writes_stage_shares(env, tmp_path, capsys):
    out = tmp_path / "out"
    cfg = _config(tmp_path, methods=[{"method": "cascade", "n_runs": 3}])
    for stage in ("dev", "holdout"):
        assert cli.main(["run", str(cfg), "--stage", stage, "--data", "synthetic", "--fake", "--out", str(out)]) == 0
        metrics = json.loads((out / "smoke" / "cascade" / stage / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["metrics"]["stages"]["unanimous_share"] == 1.0
    assert "unanimous_share=1.000" in capsys.readouterr().out


def test_fake_hybrid_bands_dev_then_holdout(env, tmp_path, capsys):
    out = tmp_path / "out"
    spec = {"method": "hybrid", "cheap": {"method": "tfidf_lr"}, "llm": {"method": "llm_few", "k_shot": 2},
            "bands": [[0.3, 0.7], [0.4, 0.6]]}
    cfg = _config(tmp_path, methods=[spec])
    for stage in ("dev", "holdout"):
        assert cli.main(["run", str(cfg), "--stage", stage, "--data", "synthetic", "--fake", "--out", str(out)]) == 0
    base = out / "smoke" / "hybrid"
    read = lambda stage, name: json.loads((base / stage / name).read_text(encoding="utf-8"))  # noqa: E731
    band = read("dev", "manifest.json")["frozen"]["band"]
    assert band in spec["bands"] and len(read("dev", "metrics.json")["metrics"]["band_candidates"]) == 2
    assert read("holdout", "manifest.json")["holdout_frozen"]["band"] == band
    assert "llm_share" in read("holdout", "metrics.json")["metrics"]["stages"]
    assert "llm_share=" in capsys.readouterr().out


def test_holdout_methods_filter_resumes_unlocked_methods(env, tmp_path):
    data, results = env
    cfg = _config(tmp_path, methods=[{'method': 'all_cb'}, {'method': 'keywords'}])
    _run('dev', results, config=cfg)
    assert _run('holdout', results, '--methods', 'all_cb', config=cfg) == 0
    before = (results / 'smoke/all_cb/holdout/metrics.json').read_bytes()
    assert _run('holdout', results, '--methods', 'keywords', config=cfg) == 0
    assert (results / 'smoke/all_cb/holdout/metrics.json').read_bytes() == before
    assert len((data / 'locks/holdout_access.log').read_text().splitlines()) == 2
    assert not (data / 'locks/overrides.log').exists()


def test_state_is_gitignored_in_arbitrary_output(tmp_path):
    import subprocess

    probe = cli.REPO_ROOT / 'experiments/results/task17-check/_state/dev.json'
    result = subprocess.run(['git', 'check-ignore', str(probe)], cwd=cli.REPO_ROOT, capture_output=True)
    assert result.returncode == 0


def test_compare_and_figures_cli(env, tmp_path):
    cfg = _config(tmp_path, name='exp1', methods=[{'method': 'all_cb'}, {'method': 'keywords'}])
    _, results = env
    for stage in ['dev', 'holdout']:
        _run(stage, results, '--data', 'synthetic', '--fake', config=cfg)
    assert cli.main(['compare', str(cfg), '--data', 'synthetic', '--out', str(results)]) == 0
    assert (results / 'exp1/comparison.json').exists()
    assert cli.main(['figures', 'exp1', '--results-dir', str(results),
                     '--out', str(tmp_path / 'figures'), '--tables-out', str(tmp_path / 'tables')]) == 0
    assert len(list((tmp_path / 'figures').glob('*.png'))) == 2


def test_holdout_can_reuse_separate_dev_runs(env, tmp_path):
    _, results = env
    base = _config(tmp_path, name='base', methods=[{'method': 'all_cb'}])
    _run('dev', results, config=base)
    llm = _config(tmp_path, name='llm', methods=[{'method': 'keywords'}])
    _run('dev', results, config=llm)
    complete = _config(tmp_path, name='exp1', methods=[{'method': 'all_cb'}, {'method': 'keywords'}])
    assert _run('holdout', results, '--dev-sources', 'base', 'llm', config=complete) == 0
    assert (results / 'exp1/all_cb/holdout/metrics.json').is_file()
    assert (results / 'exp1/keywords/holdout/metrics.json').is_file()


def test_compare_separate_runs_checks_shared_split(env, tmp_path):
    _, results = env
    for name, method in [('base', 'all_cb'), ('llm', 'keywords')]:
        cfg = _config(tmp_path, name=name, methods=[{'method': method}])
        for stage in ['dev', 'holdout']:
            _run(stage, results, '--data', 'synthetic', '--fake', config=cfg)
    complete = _config(tmp_path, name='exp1', methods=[{'method': 'all_cb'}, {'method': 'keywords'}])
    assert cli.main(['compare', str(complete), '--data', 'synthetic', '--out', str(results),
                     '--sources', 'base', 'llm']) == 0


def test_late_write_failure_does_not_lock_remaining_methods(env, tmp_path, monkeypatch):
    data, results = env
    cfg = _config(tmp_path, methods=[{'method': 'all_cb'}, {'method': 'keywords'}, {'method': 'tfidf_lr'}])
    _run('dev', results, config=cfg)
    original = cli._write_holdout

    def broken(cfg, spec, *args):
        if spec['method'] == 'keywords':
            raise cli.HarnessError('проверка отказа записи')
        return original(cfg, spec, *args)

    with monkeypatch.context() as patch:
        patch.setattr(cli, '_write_holdout', broken)
        with pytest.raises(SystemExit):
            _run('holdout', results, config=cfg)
    assert len(list((data / 'locks').glob('*.lock'))) == 2
    assert _run('holdout', results, '--methods', 'tfidf_lr', config=cfg) == 0
    assert not (data / 'locks/overrides.log').exists()
    assert _run('holdout', results, '--methods', 'keywords', '--force', config=cfg) == 0
    assert len((data / 'locks/overrides.log').read_text().splitlines()) == 1


def test_standard_configs_use_one_labeled_file():
    for name in ("smoke", "exp1", "exp1_base", "exp1_llm"):
        path = SMOKE.parent / f"{name}.yaml"
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        expected = "labeled.jsonl" if path == SMOKE else "labeled.xlsx"
        assert cfg["data"]["labeled"] == [expected], path.name
        assert cfg["data"]["rule"] == "label_rule.yaml"


def test_synthetic_data_loads_single_fixed_file():
    from appeals.data.labels import LabelRule
    from appeals.data.load import load_labeled

    assert cli.SYNTHETIC_DATA["labeled"] == ["labeled.jsonl"]
    root = SMOKE.parents[2] / cli.SYNTHETIC_DATA["dir"]
    df = load_labeled([root / name for name in cli.SYNTHETIC_DATA["labeled"]],
                      LabelRule.from_yaml(root / cli.SYNTHETIC_DATA["rule"]))
    assert len(df) == 120
    assert set(zip(df.label, df.banks)) == {(0, False), (0, True), (1, False), (1, True)}
