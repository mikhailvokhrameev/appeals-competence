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


def test_research_plan_reports_capacity_without_creating_state(env, capsys):
    data, results = env
    cfg = yaml.safe_load(SMOKE.with_name("exp1.yaml").read_text())
    cfg["protocol"] = str(SMOKE.with_name("protocol.yaml"))
    config = data.parent / "plan.yaml"
    config.write_text(yaml.safe_dump(cfg))
    assert _run("plan", results, "--data", "synthetic", "--fake", config=config) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dev_records"] == 60
    assert plan["logical_llm_calls"] > 0
    assert plan["network_attempts"] == 5 * plan["logical_llm_calls"]
    assert "tokens" not in plan
    assert not data.exists() and not results.exists()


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


def test_synthetic_cycle_adds_method_without_repeating_completed_stages(env, tmp_path):
    _, out = env
    config = _config(tmp_path, methods=[{"method": "all_cb"}, {"method": "tfidf_lr"}])
    args = ("--data", "synthetic", "--methods")
    assert _run("cycle", out, *args, "all_cb", config=config) == 0
    log = out / "_state/locks/holdout_access.log"
    first_access = log.read_bytes()
    assert _run("cycle", out, *args, "all_cb", "tfidf_lr", config=config) == 0
    assert (out / "smoke/tfidf_lr/holdout/metrics.json").is_file()
    second_access = log.read_bytes()
    assert second_access.startswith(first_access)
    assert len(second_access.splitlines()) == len(first_access.splitlines()) + 1
    assert _run("cycle", out, *args, "all_cb", "tfidf_lr", config=config) == 0
    assert log.read_bytes() == second_access


def test_grouped_smoke_reuses_component_results_when_adding_methods(env):
    _, out = env
    config = SMOKE.with_name('exp1_grouped_smoke.yaml')
    root = out / 'exp1_grouped_smoke'
    assert _run('cycle', out, '--data', 'synthetic', '--methods', 'hybrid', config=config) == 0
    assert {path.name for path in root.iterdir()} == {'hybrid', 'encoder_lr', 'llm_few'}
    before = {path: path.read_bytes() for path in root.rglob('*.json')}
    log = out / '_state/locks/holdout_access.log'
    assert len(log.read_text().splitlines()) == 2
    assert _run('cycle', out, '--data', 'synthetic', config=config) == 0
    assert len(list(root.glob('*/holdout/metrics.json'))) == 8
    comparison = json.loads((root / 'comparison.json').read_text())
    assert len(comparison['methods']) == 8
    assert len(comparison['confirmatory_pairs']) == 8
    assert len(comparison['three_outcomes']) == 6
    assert all(len(entries) == 3 for entries in comparison['three_outcomes'].values())
    assert comparison['manifest']['complete'] is True
    assert all(pair['status'] == 'evaluated' for pair in comparison['confirmatory_pairs'].values())
    assert comparison['manifest']['data_source'] == 'synthetic'
    assert len(list((root / 'figures').glob('*.png'))) == 2
    assert list((root / 'tables').glob('*.md'))
    assert len(log.read_text().splitlines()) == 6
    assert all(path.read_bytes() == value for path, value in before.items())
    access = log.read_bytes()
    assert _run('cycle', out, '--data', 'synthetic', config=config) == 0
    assert log.read_bytes() == access
    dev = out / '_state/runs/exp1_grouped_smoke/hybrid/dev.json'
    saved = json.loads(dev.read_text())
    saved['policy']['second_threshold'] = .123
    dev.write_text(json.dumps(saved))
    with pytest.raises(SystemExit) as failure:
        _run('holdout', out, '--data', 'synthetic', '--methods', 'hybrid', config=config)
    assert failure.value.code == 2
    assert len(log.read_text().splitlines()) == 6



def test_grouped_cycle_preserves_progress_on_export_failure(env, monkeypatch, capsys):
    _, out = env
    config = SMOKE.with_name('exp1_grouped_smoke.yaml')
    root = out / 'exp1_grouped_smoke'
    write = cli.write_results

    def fail_second_holdout(directory, payload, data):
        if payload['stage'] == 'holdout' and payload['method'] == 'tfidf_lr':
            raise OSError('synthetic export failure')
        return write(directory, payload, data)

    with monkeypatch.context() as patch:
        patch.setattr(cli, 'write_results', fail_second_holdout)
        with pytest.raises(SystemExit) as failure:
            _run('cycle', out, '--data', 'synthetic', config=config)
    assert failure.value.code == 2
    assert 'holdout tfidf_lr' in capsys.readouterr().err
    assert not (root / 'comparison.json').exists()
    first = root / 'all_cb/holdout/metrics.json'
    before = first.read_bytes()
    assert _run('cycle', out, '--data', 'synthetic', config=config) == 0
    assert first.read_bytes() == before
    assert json.loads((root / 'comparison.json').read_text())['manifest']['complete']
    log = (out / '_state/locks/holdout_access.log').read_text()
    assert sum('all_cb' in line for line in log.splitlines()) == 1

def test_cli_holdout_twice_needs_force(env, capsys):
    data, results = env
    _run("dev", results)
    _run("holdout", results)
    with pytest.raises(SystemExit):
        _run("holdout", results)
    assert _run("holdout", results, "--force") == 0
    assert "журнале экспериментов" in capsys.readouterr().out
    assert (data / "locks" / "overrides.log").exists()


def test_cli_keeps_reservation_from_prediction_through_export(env, monkeypatch):
    import fcntl

    data, results = env
    _run('dev', results)
    predict = AllCB.predict_proba
    write = cli.write_results
    observed = []

    def assert_reserved(stage):
        leases = list((data / 'locks' / 'reservations').rglob('lease'))
        assert len(leases) == 1
        assert len((data / 'locks' / 'holdout_access.log').read_text().splitlines()) == 1
        with leases[0].open('rb') as stream:
            with pytest.raises(BlockingIOError):
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        observed.append(stage)

    def checked_predict(self, texts, meta):
        assert_reserved('predict')
        return predict(self, texts, meta)

    def checked_write(*args, **kwargs):
        assert_reserved('export')
        return write(*args, **kwargs)

    monkeypatch.setattr(AllCB, 'predict_proba', checked_predict)
    monkeypatch.setattr(cli, 'write_results', checked_write)
    assert _run('holdout', results) == 0
    assert observed[-1] == 'export'
    assert observed[:-1] and set(observed[:-1]) == {'predict'}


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
    assert dev["frozen"]["score_kind"] == "decision"
    assert hold["frozen"]["score_kind"] == "decision"
    assert hold["holdout_frozen"] == {"score_kind": "decision"}
    assert hold["holdout_evaluations"] == 1
    assert isinstance(dev["git_dirty"], bool) and isinstance(hold["git_dirty"], bool)
    state = json.loads((data / "runs" / "smoke" / "all_cb" / "dev.json").read_text(encoding="utf-8"))
    assert hold["dev_git_commit"] == state["git_commit"] == dev["git_commit"]
    metrics = json.loads((base / "holdout" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["metrics"]["n_boot_valid"]["precision"] == 500
    locks = list((data / "locks").glob("*.lock"))
    assert [json.loads(p.read_text(encoding="utf-8"))["status"] for p in locks] == ["results_written"]


def test_cli_changed_hypotheses_rejected_before_holdout(env, capsys, sample_df, tmp_path):
    data, results = env
    _run("dev", results)
    leaky = _config(tmp_path, hypotheses=[f"обращение {sample_df.id.iloc[0]}"])
    err = _refused(capsys, "holdout", results, config=leaky)
    assert "protocol changed" in err and sample_df.id.iloc[0] not in err
    assert not (results / "smoke" / "all_cb" / "holdout").exists()
    assert not (data / "locks").exists()
    assert _run("holdout", results) == 0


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
    identity = cli._llm_identity({"method": "llm_zero"}, llm)
    assert identity['model'] == 'm1' and identity['endpoint'] == 'https://host-a:8000/v1'
    assert identity['deployment_version'] is None and identity['reproducibility_limitation']
    hybrid = {"method": "hybrid", "cheap": {"method": "tfidf_lr"}, "llm": {"method": "llm_few", "k_shot": 2}}
    assert cli._llm_identity(hybrid, llm) == identity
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
    assert len(manifest["frozen"]["embedder_fingerprint"]) == 64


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


def test_cli_failed_method_retains_audit_and_resumes(env, tmp_path):
    data, results = env
    cfg = _config(tmp_path, methods=[{"method": "all_cb"}, {"method": "flaky"}])
    with registry.override("flaky", Flaky):
        Flaky.fail = False
        assert _run("dev", results, config=cfg) == 0
        Flaky.fail = True
        try:
            with pytest.raises(RuntimeError):
                _run("holdout", results, config=cfg)
            assert (data / "locks" / "holdout_access.log").is_file()
            assert list((data / "locks").rglob("reservation.json"))
        finally:
            Flaky.fail = False
        assert _run("holdout", results, config=cfg) == 0
    assert len(list((data / "locks").glob("*.lock"))) == 2


def test_cli_all_locked_methods_named(env, capsys, tmp_path):
    data, results = env
    cfg = _config(tmp_path, methods=[{"method": "all_cb"}, {"method": "tfidf_lr"}])
    _run("dev", results, config=cfg)
    _run("holdout", results, config=cfg)
    err = _refused(capsys, "holdout", results, config=cfg)
    assert "all_cb" in err and "tfidf_lr" in err


def test_cli_partially_locked_names_only_locked(env, capsys, tmp_path):
    data, results = env
    _run("dev", results)
    _run("holdout", results)
    cfg = _config(tmp_path, methods=[{"method": "all_cb"}, {"method": "tfidf_lr"}])
    _run("dev", results, config=cfg)
    err = _refused(capsys, "holdout", results, config=cfg)
    assert "all_cb" in err and "tfidf_lr" not in err
    assert len(list((data / "locks").glob("*.lock"))) == 1


def test_cli_force_two_methods(env, tmp_path):
    data, results = env
    cfg = _config(tmp_path, methods=[{"method": "all_cb"}, {"method": "tfidf_lr"}])
    _run("dev", results, config=cfg)
    _run("holdout", results, config=cfg)
    assert _run("holdout", results, "--force", config=cfg) == 0
    log = (data / "locks" / "overrides.log").read_text(encoding="utf-8").strip().splitlines()
    assert len(log) == 2
    for m in ("all_cb", "tfidf_lr"):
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


@pytest.mark.parametrize("explicit", [True, False])
def test_check_data_multiple_files(env, tmp_path, capsys, explicit):
    source = cli.REPO_ROOT / "data" / "synthetic-sample"
    directory = tmp_path / "explicit" if explicit else env[0]
    directory.mkdir()
    data = {"rule": "label_rule.yaml", "labeled": ["first.jsonl", "second.jsonl"]}
    if explicit:
        data["dir"] = str(directory)
    (directory / data["rule"]).write_bytes((source / data["rule"]).read_bytes())
    rows = (source / "labeled.jsonl").read_bytes().splitlines(keepends=True)
    for name, part in zip(data["labeled"], (rows[:1], rows[1:]), strict=True):
        (directory / name).write_bytes(b"".join(part))
    code, out = _check(capsys, _config(tmp_path, data=data))
    assert code == 0
    assert "first.jsonl: строк 1" in out
    assert f"second.jsonl: строк {len(rows) - 1}" in out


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


@pytest.mark.parametrize("field, value", [("dir", ["d"]), ("rule", ["rule.yaml"]), ("labeled", "a.jsonl"),
                                         ("labeled", ["a.jsonl", 1])])
def test_invalid_data_paths(env, tmp_path, capsys, field, value):
    data = {"dir": str(tmp_path), "rule": "rule.yaml", "labeled": ["a.jsonl"], field: value}
    cfg = _config(tmp_path, data=data)
    for command in (lambda: cli.main(["check-data", str(cfg)]), lambda: _run("dev", env[1], config=cfg)):
        assert f"data.{field}" in _clean_exit(capsys, command)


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
        assert "llm_share" in metrics["metrics"]["stages"]
    assert "llm_share=" in capsys.readouterr().out


def test_fake_hybrid_learned_policy_dev_then_holdout(env, tmp_path, capsys):
    out = tmp_path / "out"
    spec = {"method": "hybrid", "cheap": {"method": "encoder_lr"}, "llm": {"method": "llm_few", "k_shot": 2}}
    cfg = _config(tmp_path, methods=[spec])
    for stage in ("dev", "holdout"):
        assert cli.main(["run", str(cfg), "--stage", stage, "--data", "synthetic", "--fake", "--out", str(out)]) == 0
    base = out / "smoke" / "hybrid"
    read = lambda stage, name: json.loads((base / stage / name).read_text(encoding="utf-8"))  # noqa: E731
    assert read("dev", "manifest.json")["frozen"]["score_kind"] == "decision"
    assert read("holdout", "manifest.json")["holdout_frozen"]["routing_optimizer"] == "exact_group_oof"
    assert "llm_share" in read("holdout", "metrics.json")["metrics"]["stages"]
    assert "llm_share=" in capsys.readouterr().out


def test_holdout_methods_filter_resumes_unlocked_methods(env, tmp_path):
    data, results = env
    cfg = _config(tmp_path, methods=[{'method': 'all_cb'}, {'method': 'tfidf_lr'}])
    _run('dev', results, config=cfg)
    assert _run('holdout', results, '--methods', 'all_cb', config=cfg) == 0
    before = (results / 'smoke/all_cb/holdout/metrics.json').read_bytes()
    assert _run('holdout', results, '--methods', 'tfidf_lr', config=cfg) == 0
    assert (results / 'smoke/all_cb/holdout/metrics.json').read_bytes() == before
    assert len((data / 'locks/holdout_access.log').read_text().splitlines()) == 2
    assert not (data / 'locks/overrides.log').exists()


def test_state_is_gitignored_in_arbitrary_output(tmp_path):
    import subprocess

    probe = cli.REPO_ROOT / 'experiments/results/task17-check/_state/dev.json'
    result = subprocess.run(['git', 'check-ignore', str(probe)], cwd=cli.REPO_ROOT, capture_output=True)
    assert result.returncode == 0


def test_compare_and_figures_cli(env, tmp_path):
    cfg = _config(tmp_path, name='exp1', methods=[{'method': 'all_cb'}, {'method': 'tfidf_lr'}])
    _, results = env
    for stage in ['dev', 'holdout']:
        _run(stage, results, '--data', 'synthetic', '--fake', config=cfg)
    assert cli.main(['compare', str(cfg), '--data', 'synthetic', '--out', str(results)]) == 0
    assert (results / 'exp1/comparison.json').exists()
    assert cli.main(['figures', 'exp1', '--results-dir', str(results),
                     '--out', str(tmp_path / 'figures'), '--tables-out', str(tmp_path / 'tables')]) == 0
    assert len(list((tmp_path / 'figures').glob('*.png'))) == 2


@pytest.mark.parametrize("shared", [False, True])
def test_holdout_can_reuse_separate_dev_runs(env, tmp_path, shared):
    _, results = env
    base = _config(tmp_path, name='base', methods=[{'method': 'all_cb'}])
    base = base.rename(tmp_path / 'base.yaml')
    lexical = _config(tmp_path, name='lexical', methods=[{'method': 'tfidf_lr'}])
    for config in (base, lexical):
        if shared:
            config.write_text(yaml.safe_dump({**yaml.safe_load(config.read_text()), 'split_name': 'exp1'}))
        _run('dev', results, config=config)
    if shared:
        assert {path.name for path in (env[0] / 'splits').glob('*.json')} == {'exp1.json'}
    complete = _config(tmp_path, name='exp1', methods=[{'method': 'all_cb'}, {'method': 'tfidf_lr'}])
    assert _run('holdout', results, '--dev-sources', 'base', 'lexical', config=complete) == 0
    assert (results / 'exp1/all_cb/holdout/metrics.json').is_file()
    assert (results / 'exp1/tfidf_lr/holdout/metrics.json').is_file()


def test_compare_separate_runs_checks_shared_split(env, tmp_path):
    _, results = env
    for name, method in [('base', 'all_cb'), ('lexical', 'tfidf_lr')]:
        cfg = _config(tmp_path, name=name, methods=[{'method': method}])
        for stage in ['dev', 'holdout']:
            _run(stage, results, '--data', 'synthetic', '--fake', config=cfg)
    complete = _config(tmp_path, name='exp1', methods=[{'method': 'all_cb'}, {'method': 'tfidf_lr'}])
    assert cli.main(['compare', str(complete), '--data', 'synthetic', '--out', str(results),
                     '--sources', 'base', 'lexical']) == 0


def test_late_write_failure_keeps_all_reservations_resumable(env, tmp_path, monkeypatch):
    _, results = env
    data = results / "_state"
    cfg = _config(tmp_path, methods=[{'method': 'all_cb'}, {'method': 'encoder_lr'}, {'method': 'tfidf_lr'}])
    _run('dev', results, "--data", "synthetic", config=cfg)
    original = cli._write_holdout

    def broken(cfg, spec, *args):
        if spec['method'] == 'encoder_lr':
            raise cli.HarnessError('проверка отказа записи')
        return original(cfg, spec, *args)

    with monkeypatch.context() as patch:
        patch.setattr(cli, '_write_holdout', broken)
        with pytest.raises(SystemExit):
            _run('holdout', results, "--data", "synthetic", config=cfg)
    assert len(list((data / 'locks').glob('*.lock'))) == 3
    assert _run('holdout', results, '--data', 'synthetic', '--methods', 'tfidf_lr', config=cfg) == 0
    assert not (data / 'locks/overrides.log').exists()
    assert _run('holdout', results, '--data', 'synthetic', '--methods', 'encoder_lr', '--force', config=cfg) == 0
    assert not (data / 'locks/overrides.log').exists()  # identical interrupted protocol resumed


def test_standard_configs_use_one_labeled_file():
    for name in ("smoke", "exp1", "exp1_base", "exp1_llm"):
        path = SMOKE.parent / f"{name}.yaml"
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        expected = "labeled.jsonl" if path == SMOKE else "labeled-appeals.xlsx"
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


def test_split_rejects_changed_rule_version(sample_df, tmp_path):
    path = tmp_path / 'split.json'
    cfg = {'split': {'n_folds': 3, 'n_repeats': 1, 'holdout_n_splits': 2}}
    cli._split(cfg, sample_df, path, 'synthetic-hash')
    changed = sample_df.copy()
    changed.attrs['label_rule_version'] = 'new-rule'
    with pytest.raises(cli.SplitError, match='dev'):
        cli._split(cfg, changed, path, 'synthetic-hash')


def test_split_rejects_inexact_fraction_before_save(sample_df, tmp_path):
    path = tmp_path / 'split.json'
    with pytest.raises(cli.SplitError, match='1/k'):
        cli._split({'split': {'holdout_frac': .4}}, sample_df, path, 'synthetic-hash')
    assert not path.exists()


def test_selection_candidates_written_in_dev(env, tmp_path):
    data, results = env
    cfg = tmp_path / 'selection.yaml'
    cfg.write_text('name: selection\nmethods:\n  - method: tfidf_lr\n    candidates:\n      - C: 0.1\n      - C: 1.0\n', encoding='utf-8')
    assert cli.main(['run', str(cfg), '--stage', 'dev', '--data', 'synthetic', '--fake',
                     '--out', str(results)]) == 0
    state = json.loads((results / '_state/runs/selection/tfidf_lr/dev.json').read_text())
    assert state['selected_spec']['C'] in [.1, 1.]
    assert len(state['selection_candidates']) == 2


def test_unadmitted_protocol_refused_before_data(env, tmp_path, capsys):
    _, results = env
    cfg = tmp_path / 'unadmitted.yaml'
    cfg.write_text('name: blocked\nexecution_admitted: false\nmethods: []\n')
    with pytest.raises(SystemExit):
        cli.main(['run', str(cfg), '--stage', 'dev', '--out', str(results)])
    assert 'author' in capsys.readouterr().err


def test_synthetic_artifact_remap_is_recursive_and_does_not_mutate_protocol():
    from appeals.cli import _synthetic_artifacts
    original = [{'method': 'hybrid', 'cheap': {'embedder_artifact': 'protected-artifact'},
                 'llm': {'prompt': 'unchanged'}}]
    result = _synthetic_artifacts(original)
    assert result[0]['cheap']['embedder_artifact'] == 'fake'
    assert original[0]['cheap']['embedder_artifact'] == 'protected-artifact'
    assert result[0]['llm'] == original[0]['llm']


def test_declared_protocol_admission_blocks_real_execution(env, tmp_path, capsys):
    from appeals.cli import main
    import yaml
    protocol = tmp_path / 'protocol.yaml'
    protocol.write_text('execution_admitted: false\n')
    config = tmp_path / 'blocked.yaml'
    config.write_text(yaml.safe_dump({'name': 'blocked', 'protocol': str(protocol),
                                     'execution_admitted': True, 'methods': []}))
    with pytest.raises(SystemExit):
        main(['run', str(config), '--stage', 'dev'])
    assert 'author confirmation' in capsys.readouterr().err


def test_declared_resampling_budget_is_used_and_conflicts_are_rejected(tmp_path):
    from appeals.cli import _apply_declared_statistics
    from appeals.config import ConfigError
    import yaml
    protocol = tmp_path / 'protocol.yaml'
    protocol.write_text(yaml.safe_dump({'statistics': {'bootstrap': {'n_resamples': 17},
                                                     'test': {'n_resamples': 31}}}))
    cfg = {'protocol': str(protocol)}
    _apply_declared_statistics(cfg)
    assert cfg['bootstrap'] == {'n_boot': 17, 'n_permutations': 31}
    cfg['bootstrap']['n_boot'] = 18
    with pytest.raises(ConfigError, match='conflicts'):
        _apply_declared_statistics(cfg)


@pytest.mark.parametrize('change', ['bootstrap', 'permutation', 'family', 'delete_controls', 'change_controls'])
def test_compare_refuses_protocol_edits_after_frozen_holdout(env, tmp_path, monkeypatch, capsys, change):
    protocol = tmp_path / 'comparison-protocol.yaml'
    declared = {'execution_admitted': False, 'statistics': {
        'bootstrap': {'n_resamples': 5}, 'test': {'n_resamples': 7},
        'confirmatory_pairs': [['all_cb', 'tfidf_lr']], 'alpha': .05, 'correction': 'holm'},
        'comparison_controls': {'stage': {'source': 'all_cb', 'component': 'first_stage_spec'}}}
    protocol.write_text(yaml.safe_dump(declared))
    config = _config(tmp_path, name='sealed', protocol=str(protocol), bootstrap={},
                     methods=[{'method': 'all_cb'}, {'method': 'tfidf_lr'}])
    out = tmp_path / 'synthetic-only'
    for stage in ['dev', 'holdout']:
        assert _run(stage, out, '--data', 'synthetic', '--fake', config=config) == 0
    args = ['compare', str(config), '--data', 'synthetic', '--out', str(out)]
    assert cli.main(args) == 0
    immutable = {p: p.read_bytes() for p in out.rglob('*') if p.is_file()}
    def forbidden(*args, **kwargs):
        pytest.fail('compare must not invoke model inference')
    monkeypatch.setattr(AllCB, 'predict_proba', forbidden)
    if change == 'bootstrap': declared['statistics']['bootstrap']['n_resamples'] = 6
    elif change == 'permutation': declared['statistics']['test']['n_resamples'] = 8
    elif change == 'family': declared['statistics']['confirmatory_pairs'] = [['tfidf_lr', 'all_cb']]
    elif change == 'delete_controls': del declared['comparison_controls']
    else: declared['comparison_controls']['stage']['source'] = 'tfidf_lr'
    protocol.write_text(yaml.safe_dump(declared))
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2
    assert 'comparison protocol' in capsys.readouterr().err
    assert all(p.read_bytes() == before for p, before in immutable.items())


def _research_config(tmp_path, methods):
    protocol = SMOKE.parent / "protocol.yaml"
    version = yaml.safe_load(protocol.read_text())["protocol_version"]
    return _config(tmp_path, methods=[{"method": name} for name in methods],
                   protocol=str(protocol), protocol_version=version,
                   selection_space="protocol.methods", bootstrap={})


def test_research_dev_freezes_with_unreadable_holdout_values(env, tmp_path, monkeypatch):
    from appeals.data.load import data_hash

    class HoldoutValue:
        def forbidden(self, *args):
            pytest.fail("access to held-out text or label after split acquisition")
        __int__ = __str__ = __repr__ = __eq__ = forbidden

    original = cli._split
    identities = {}
    def guarded_split(cfg, df, path, df_hash):
        split = original(cfg, df, path, df_hash)
        identities.update(data=data_hash(df), split=split.fingerprint())
        mask = df.id.isin(split.holdout_ids)
        assert mask.any()
        for field in ("text", "label"):
            df[field] = df[field].astype(object)
            df.loc[mask, field] = [HoldoutValue() for _ in range(mask.sum())]
        return split
    monkeypatch.setattr(cli, "_split", guarded_split)
    out = env[1]
    config = _research_config(tmp_path, ["all_cb"])
    assert _run("dev", out, "--data", "synthetic", "--fake", config=config) == 0
    run = out / "_state/runs/smoke/all_cb"
    state = json.loads((run / "dev.json").read_text())
    seal = json.loads((out / "_state" / state["final_state"]["directory"] / "protocol.json").read_text())
    assert {k: seal["config"][k] for k in identities} == identities
    assert len(json.loads((run / "nested_cv.json").read_text())) == 15


@pytest.mark.parametrize("failure", ["last_nested", "final"])
def test_entire_cli_preflights_late_hybrid_few_shot_before_first_fit(
    env, tmp_path, monkeypatch, capsys, failure,
):
    import pandas as pd
    from appeals.data.split import Split
    from appeals.eval import selection
    from appeals.experiments import nested_cv
    from appeals.models.llm.client import FakeLLM

    idx = np.arange(120)
    df = pd.DataFrame(dict(id=idx.astype(str), label=idx % 2, banks=idx % 4 // 2,
                           text="synthetic", category="test", group=idx // 4))
    monkeypatch.setattr(cli, "_load_data", lambda *args: df)
    original = nested_cv.build_nested_folds
    def uneven(part):
        # Five complete validation partitions; the last train has four whole groups.
        groups = part.group.unique()
        vals = [[g] for g in groups[:4]] + [groups[4:]]
        return [(np.flatnonzero(~part.group.isin(gs)), np.flatnonzero(part.group.isin(gs))) for gs in vals]
    def build(part, *, seed):
        graph = original(part, seed=seed)
        if failure == "last_nested":
            last = graph[-1]
            last["inner_folds"] = uneven(part.iloc[last["train_idx"]])
        return graph
    monkeypatch.setattr(nested_cv, "build_nested_folds", build)
    def get_split(*args):
        final = uneven(df) if failure == "final" else [
            (f["train_idx"], f["val_idx"]) for f in original(df, seed=42)[:5]]
        folds = [(df.iloc[tr].id.tolist(), df.iloc[va].id.tolist()) for tr, va in final]
        return Split([], df.id.tolist(), [folds], 42, groups=dict(zip(df.id, df.group)))
    monkeypatch.setattr(cli, "_split", get_split)
    hybrid = {"method": "hybrid", "cheap": {"method": "encoder_lr"},
              "llm": {"method": "llm_few", "k_shot": 12}}
    monkeypatch.setattr(selection, "declared_candidates", lambda name, _: [
        hybrid if name == "hybrid" else {"method": "all_cb"}])
    monkeypatch.setattr(registry, "build", lambda *args: pytest.fail("premature build or fit"))
    monkeypatch.setattr(FakeLLM, "complete", lambda *args: pytest.fail("premature LLM call"))
    config = _research_config(tmp_path, ["all_cb", "hybrid"])
    with pytest.raises(SystemExit) as stop:
        _run("dev", env[1], "--data", "synthetic", "--fake", config=config)
    assert stop.value.code == 2
    assert "research dev preflight: train: k_shot=12 requires" in capsys.readouterr().err


@pytest.mark.parametrize("leak", ["id", "text"])
def test_dev_results_reject_raw_holdout_hypothesis(
    env, tmp_path, monkeypatch, capsys, sample_df, sample_split, leak,
):
    from appeals.eval.results import WINDOW

    monkeypatch.setattr(cli, "_split", lambda *args: sample_split)
    holdout = sample_df.loc[sample_df.id.isin(sample_split.holdout_ids)]
    if leak == "id":
        raw = holdout.id.iloc[0]
    else:
        dev_texts = sample_df.loc[sample_df.id.isin(sample_split.dev_ids), "text"]
        fragments = (text[start:start + WINDOW] for text in holdout.text
                     for start in range(1, len(text) - WINDOW))
        raw = next(fragment for fragment in fragments if all(fragment not in dev for dev in dev_texts))
    cfg = _config(tmp_path, hypotheses=[f"Проверка гипотезы: {raw}"])
    results = env[1]
    errors = "\n".join(_dev_failed(capsys, results, cfg))
    assert "в результатах сырые данные" in errors
    assert raw not in errors
    dev_results = results / "smoke" / "all_cb" / "dev"
    assert not (dev_results / "metrics.json").exists()
    assert not (dev_results / "manifest.json").exists()


@pytest.mark.parametrize('damage', [False, True])
def test_actual_research_dev_and_freeze_consume_graph(env, tmp_path, monkeypatch, damage):
    from collections import Counter
    from appeals.experiments import budget
    built = Counter()
    expected = Counter()
    original = budget.build_execution_graph
    def graph(*args, **kwargs):
        nodes = original(*args, **kwargs)
        expected['build'] = sum(n['operation'] == 'build' for n in nodes)
        expected['fit'] = sum(n['operation'] == 'fit' for n in nodes)
        expected['predict'] = sum(n['operation'] == 'predict' for n in nodes)
        if damage:
            # Detached final refit: dependencies remain a valid DAG, so only
            # actual graph dispatch can prohibit training this missing operation.
            missing = 'dev/all_cb/freeze/winner-0/refit'
            nodes = [n for n in nodes if n['key'] != missing]
            for n in nodes:
                n['dependencies'] = [d for d in n['dependencies'] if d != missing]
        return nodes
    monkeypatch.setattr(budget, 'build_execution_graph', graph)
    for obj, name, key in [(registry,'build','build'), (AllCB,'fit','fit'), (AllCB,'predict_proba','predict')]:
        fn = getattr(obj, name)
        def counted(*args, _fn=fn, _key=key, **kwargs):
            built[_key] += 1
            return _fn(*args, **kwargs)
        monkeypatch.setattr(obj, name, counted)
    config = _research_config(tmp_path, ['all_cb'])
    if damage:
        with pytest.raises(SystemExit):
            _run('dev', env[1], '--data', 'synthetic', '--fake', config=config)
        assert built['fit'] == expected['fit'] - 1
        assert not list(env[1].rglob('model.pkl'))
    else:
        assert _run('dev', env[1], '--data', 'synthetic', '--fake', config=config) == 0
        assert built == expected
        assert list(env[1].rglob('model.pkl'))


def test_partial_research_dev_admits_full_lr_roster(env, tmp_path, monkeypatch, capsys):
    from appeals.eval import selection

    methods = ["tfidf_lr", "encoder_lr"]
    config = _research_config(tmp_path, methods)
    cfg = yaml.safe_load(config.read_text())
    protocol = yaml.safe_load(Path(cfg["protocol"]).read_text())
    cfg["split"].update(n_folds=5, n_repeats=1)
    protocol["synthetic_budget"]["dev"]["max_lr_fits"] = 96
    path = tmp_path / "protocol.yaml"
    path.write_text(yaml.safe_dump(protocol))
    cfg["protocol"] = str(path)
    config.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(selection, "declared_candidates", lambda name, _: [{"method": name}])
    monkeypatch.setattr(registry, "build", lambda *args: pytest.fail("model built before admission"))
    for name in methods:
        err = _refused(capsys, "dev", env[1], "--data", "synthetic", "--fake", "--methods", name, config=config)
        assert "lr_fits 192 (limit 96)" in err


def test_partial_research_holdout_admits_all_frozen_methods(env, tmp_path, monkeypatch, capsys, sample_split):
    from types import SimpleNamespace

    methods = ["llm_zero", "llm_verify"]
    config = _research_config(tmp_path, methods)
    cfg = yaml.safe_load(config.read_text())
    protocol = yaml.safe_load(Path(cfg["protocol"]).read_text())
    cfg["protocol"] = str(tmp_path / "protocol.yaml")
    config.write_text(yaml.safe_dump(cfg))
    (tmp_path / "protocol.json").write_text('{"selection": {}}')
    def frozen(source, spec, split, *args):
        return SimpleNamespace(selected_spec={**spec, "scoring": "votes", "n_runs": 1},
                               final_state={"directory": str(tmp_path), "context": {}}), {}
    monkeypatch.setattr(cli, "_load_dev", frozen)
    monkeypatch.setattr(cli, "_protocol_context", lambda cfg: {})
    monkeypatch.setattr(cli, "prepare_holdout", lambda *args, **kwargs: pytest.fail("premature holdout"))
    protocol["synthetic_budget"]["holdout"]["max_logical_llm_calls"] = len(sample_split.holdout_ids)
    Path(cfg["protocol"]).write_text(yaml.safe_dump(protocol))
    monkeypatch.setattr(cli, "_split", lambda *args: sample_split)
    for name in methods:
        err = _refused(capsys, "holdout", env[1], "--data", "synthetic", "--fake", "--methods", name, config=config)
        assert "budget exceeded: logical_llm_calls" in err


@pytest.fixture(scope="module")
def shipped_research_dev(tmp_path_factory):
    root = tmp_path_factory.mktemp("shipped-research")
    protocol = yaml.safe_load((SMOKE.parent / "protocol.yaml").read_text())
    for method in protocol["methods"].values():
        method["candidates"] = method["candidates"][:1]
    for kind in ("bootstrap", "test"):
        protocol["statistics"][kind]["n_resamples"] = 5
    registry_path = root / "protocol.yaml"
    registry_path.write_text(yaml.safe_dump(protocol))
    configs = {}
    for name in ("exp1", "exp1_base", "exp1_llm"):
        cfg = yaml.safe_load((SMOKE.parent / f"{name}.yaml").read_text())
        cfg["protocol"] = str(registry_path)
        configs[name] = root / f"{name}.yaml"
        configs[name].write_text(yaml.safe_dump(cfg))
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        patch.delenv("APPEALS_CACHE_DIR", raising=False)
        for name in ("exp1_base", "exp1_llm"):
            assert _run("dev", root / "results", "--data", "synthetic", "--fake", config=configs[name]) == 0
    return configs, root / "results/_state"


@pytest.fixture
def separate_research_runs(shipped_research_dev, env):
    from shutil import copytree

    configs, source_state = shipped_research_dev
    _, results = env
    state = results / "_state"
    copytree(source_state, state)
    return configs["exp1"], results, state


def test_shipped_research_configs_reuse_separate_dev_and_compare(separate_research_runs, monkeypatch, capsys):
    import hashlib
    from appeals.eval.harness import ACCESS_LOG

    config, results, state = separate_research_runs
    originals = {}
    for path in (state / "runs").rglob("dev.json"):
        seal = state / json.loads(path.read_text())["final_state"]["directory"] / "protocol.json"
        for source in (path, seal):
            originals[source] = hashlib.sha256(source.read_bytes()).hexdigest()
    assert len(originals) == 16
    monkeypatch.setattr(registry, "build", lambda *a, **kw: pytest.fail("model built after dev"))
    assert _run("holdout", results, "--data", "synthetic", "--fake", "--dev-sources", "exp1_base", "exp1_llm",
                config=config) == 0
    compare = ["compare", str(config), "--data", "synthetic", "--out", str(results)]
    assert cli.main(compare) == 0
    methods = yaml.safe_load(config.read_text())["methods"]
    assert len(methods) == 8
    for spec in methods:
        assert (results / "exp1" / spec["method"] / "holdout/manifest.json").is_file()
    assert len((state / "locks" / ACCESS_LOG).read_text().splitlines()) == len(methods)
    assert (results / "exp1/comparison.json").is_file()
    assert not list((state / "runs/exp1").rglob("dev.json"))
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in originals.items())
    changed_config = results / "changed-comparison.yaml"
    changed = yaml.safe_load(config.read_text())
    changed["beta_robustness"] = [0.2, 1.0]
    changed_config.write_text(yaml.safe_dump(changed))
    with pytest.raises(SystemExit) as error:
        cli.main([compare[0], str(changed_config), *compare[2:]])
    assert error.value.code == 2
    assert "comparison protocol" in capsys.readouterr().err

    seal = state / "runs/exp1/hybrid/holdout_protocol.json"
    seal.write_bytes((state / "runs/exp1/all_cb/holdout_protocol.json").read_bytes())
    with pytest.raises(SystemExit) as error:
        cli.main(compare)
    assert error.value.code == 2
    assert "frozen comparison protocol integrity failure" in capsys.readouterr().err


@pytest.mark.parametrize("damage, message", [
    ("missing", "ровно один источник"),
    ("duplicate", "ровно один источник"),
    ("split_fingerprint", "устарело"),
    ("method_spec", "устарело"),
    ("protocol_version", "protocol changed after dev"),
    ("declared_protocol", "protocol changed after dev"),
    ("bootstrap", "protocol changed after dev"),
    ("beta_robustness", "protocol changed after dev"),
    ("hypotheses", "frozen experiment context no longer matches dev"),
    ("comparison", "protocol changed after dev"),
    ("evaluation", "evaluation protocol changed after dev"),
    ("superseded", "snapshot superseded"),
])
def test_research_dev_sources_reject_incompatible_input_before_reservation(
    separate_research_runs, monkeypatch, capsys, damage, message,
):
    from shutil import copytree
    from appeals.eval.harness import ACCESS_LOG

    config, results, state = separate_research_runs
    late = state / "runs/exp1_llm/hybrid/dev.json"
    raw = json.loads(late.read_text())
    if damage == "missing":
        late.unlink()
    elif damage == "duplicate":
        copytree(late.parent, state / "runs/exp1_base/hybrid")
    elif damage == "split_fingerprint":
        raw[damage] = "another synthetic split"
    elif damage == "method_spec":
        raw[damage] = {"method": "cascade"}
    elif damage in {"evaluation", "superseded"}:
        from appeals.experiments.protocol import atomic_json, digest, freeze_protocol

        final = raw["final_state"]
        old_dir = state / final["directory"]
        old = json.loads((old_dir / "protocol.json").read_text())
        new_config = old["config"]
        root = state / "frozen"
        if damage == "evaluation":
            new_config["evaluation"]["n_boot"] += 1
        else:
            new_config["scenarios"] = [{"basis": "synthetic successor"}]
        new = freeze_protocol(new_config, old["selection"], old["artifacts"])
        new_hash = new["protocol_hash"]
        if damage == "evaluation":
            destination = root / new_hash
            atomic_json(destination / "protocol.json", new)
            (destination / "model.pkl").write_bytes((old_dir / "model.pkl").read_bytes())
            final.update(protocol_hash=new_hash, directory=str(destination))
        else:
            source = old["protocol_hash"]
            key = {"hybrid": [source, new_config["scenarios"]]}
            batch = root / ("policies-" + digest(key))
            atomic_json(batch / "manifest.json", {"hybrid": new_hash})
            atomic_json(batch / "sources.json", {source: new_hash})
            atomic_json(batch / new_hash / "protocol.json", new)
    else:
        raw["final_state"]["context"][damage] = {
            "protocol_version": "synthetic.invalid",
            "declared_protocol": {"synthetic": True},
            "bootstrap": {"n_boot": 17},
            "beta_robustness": [0.2, 1.0],
            "hypotheses": ["Changed after the seal was written"],
            "comparison": {"unexpected": True},
        }[damage]
    if damage != "missing":
        late.write_text(json.dumps(raw))
    monkeypatch.setattr(cli, "prepare_holdout", lambda *a, **kw: pytest.fail("premature reservation"))
    err = _refused(capsys, "holdout", results, "--data", "synthetic", "--fake", "--methods", "all_cb",
                   "--dev-sources", "exp1_base", "exp1_llm", config=config)
    assert message in err
    assert not list(state.rglob(ACCESS_LOG))


@pytest.mark.parametrize('legacy', ['new', 'absolute', 'relative'])
def test_cli_restores_moved_synthetic_state_and_preserves_holdout_lock(tmp_path, monkeypatch, capsys, legacy):
    monkeypatch.chdir(tmp_path)
    original = tmp_path / 'original'
    moved = tmp_path / 'moved'
    args = ['run', str(SMOKE), '--data', 'synthetic', '--fake']
    assert cli.main(args + ['--out', str(original), '--stage', 'dev']) == 0
    state_path = original / '_state/runs/smoke/all_cb/dev.json'
    state = json.loads(state_path.read_text())
    if legacy != 'new':
        old_path = original / '_state' / state['final_state']['directory']
        state['final_state']['directory'] = str(old_path.resolve() if legacy == 'absolute' else old_path.relative_to(tmp_path))
        state_path.write_text(json.dumps(state))
    original.rename(moved)
    assert cli.main(args + ['--out', str(moved), '--stage', 'holdout']) == 0
    access = moved / '_state/locks/holdout_access.log'
    before = access.read_bytes()
    with pytest.raises(SystemExit):
        cli.main(args + ['--out', str(moved), '--stage', 'holdout'])
    assert access.read_bytes() == before


def test_cli_moved_state_preserves_prior_holdout_access(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    original, moved = tmp_path / 'original', tmp_path / 'moved'
    args = ['run', str(SMOKE), '--data', 'synthetic', '--fake']
    assert cli.main(args + ['--out', str(original), '--stage', 'dev']) == 0
    assert cli.main(args + ['--out', str(original), '--stage', 'holdout']) == 0
    original.rename(moved)
    access = moved / '_state/locks/holdout_access.log'
    before = access.read_bytes()
    with pytest.raises(SystemExit):
        cli.main(args + ['--out', str(moved), '--stage', 'holdout'])
    assert access.read_bytes() == before


def test_cli_moves_config_protocol_and_frozen_state_together(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    original, moved = tmp_path / 'original', tmp_path / 'moved'
    original.mkdir()
    cfg = yaml.safe_load(SMOKE.read_text())
    cfg.update(protocol='protocol.yaml', protocol_path_base='config', bootstrap={'n_boot': 20})
    (original / 'config.yaml').write_text(yaml.safe_dump(cfg))
    (original / 'protocol.yaml').write_text(yaml.safe_dump({
        'statistics': {'bootstrap': {'n_resamples': 20}, 'test': {'n_resamples': 20}},
    }))
    args = ['run', str(original / 'config.yaml'), '--data', 'synthetic', '--fake']
    assert cli.main(args + ['--out', str(original / 'out'), '--stage', 'dev']) == 0
    original.rename(moved)
    args[1] = str(moved / 'config.yaml')
    protocol = moved / 'protocol.yaml'
    content = protocol.read_text()
    protocol.write_text(content + '\nchanged: true\n')
    with pytest.raises(SystemExit):
        cli.main(args + ['--out', str(moved / 'out'), '--stage', 'holdout'])
    assert not (moved / 'out/_state/locks/holdout_access.log').exists()
    protocol.write_text(content)
    assert cli.main(args + ['--out', str(moved / 'out'), '--stage', 'holdout']) == 0
    with pytest.raises(SystemExit):
        cli.main(args + ['--out', str(moved / 'out'), '--stage', 'holdout'])


@pytest.mark.parametrize('damage', ['outside', 'corrupt'])
def test_cli_rejects_invalid_moved_frozen_artifact(tmp_path, monkeypatch, damage):
    monkeypatch.chdir(tmp_path)
    original, moved = tmp_path / 'original', tmp_path / 'moved'
    args = ['run', str(SMOKE), '--data', 'synthetic', '--fake']
    assert cli.main(args + ['--out', str(original), '--stage', 'dev']) == 0
    state_path = original / '_state/runs/smoke/all_cb/dev.json'
    state = json.loads(state_path.read_text())
    if damage == 'outside':
        state['final_state']['directory'] = '../outside/' + state['final_state']['protocol_hash']
        state_path.write_text(json.dumps(state))
    else:
        (original / '_state' / state['final_state']['directory'] / 'model.pkl').write_bytes(b'corrupt')
    original.rename(moved)
    with pytest.raises(SystemExit):
        cli.main(args + ['--out', str(moved), '--stage', 'holdout'])
    assert not (moved / '_state/locks/holdout_access.log').exists()
