import json

import pandas as pd
import pytest

from appeals.eval.results import RawLeakError, check_no_raw, write_results


def test_write_results_rejects_text_leak(sample_df, tmp_path):
    payload = {"error_example": sample_df.text.iloc[0]}
    with pytest.raises(RawLeakError):
        write_results(tmp_path, payload, sample_df)
    assert not list(tmp_path.iterdir())


def test_write_results_rejects_id_leak(sample_df, tmp_path):
    with pytest.raises(RawLeakError):
        write_results(tmp_path, {"worst": [sample_df.id.iloc[0]]}, sample_df)


def test_text_window_leak_detected(sample_df):
    text = sample_df.text.iloc[3]
    with pytest.raises(RawLeakError):
        check_no_raw({"note": "префикс " + text[5:40] + " суффикс"}, sample_df)


def test_text_leak_across_escaped_chars(sample_df):
    text = sample_df.text.iloc[3]
    with pytest.raises(RawLeakError):
        check_no_raw({"note": 'кавычка " и перенос\n' + text[:30]}, sample_df)


def test_id_is_whole_token(sample_df):
    some_id = sample_df.id.iloc[0]
    check_no_raw({"note": "X" + some_id + "9"}, sample_df)  # не целый токен — не утечка
    with pytest.raises(RawLeakError):
        check_no_raw({"note": f"see:{some_id}."}, sample_df)


@pytest.fixture
def numeric_id_df():
    return pd.DataFrame({"id": ["750", "12"], "text": ["Синтетическое обращение о вкладе", "Ещё одно"]})


def test_numeric_id_not_confused_with_metric_digits(numeric_id_df):
    check_no_raw({"precision": 0.750, "recall": 0.1750, "share": 0.12, "n": 3}, numeric_id_df)


def test_numeric_id_leak_as_int_detected(numeric_id_df):
    with pytest.raises(RawLeakError):
        check_no_raw({"worst": [750]}, numeric_id_df)


def test_numeric_id_leak_as_string_detected(numeric_id_df):
    with pytest.raises(RawLeakError):
        check_no_raw({"worst": ["750"]}, numeric_id_df)


def test_leak_message_has_no_raw(sample_df):
    with pytest.raises(RawLeakError) as err:
        check_no_raw({"worst": [sample_df.id.iloc[0]]}, sample_df)
    assert sample_df.id.iloc[0] not in str(err.value)


def test_write_results_writes_metrics_and_manifest(sample_df, tmp_path):
    payload = {
        "metrics": {"precision": [0.5, 0.4, 0.6], "pr_auc": float("nan")},
        "manifest": {"data_hash": "dh", "split_fingerprint": "fp", "config_hash": "ch", "seed": 1,
                     "beta": 0.5, "cost_per_item": {"llm_calls": 0.0}},
    }
    out = write_results(tmp_path / "x", payload, sample_df)
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert metrics["metrics"]["precision"] == [0.5, 0.4, 0.6]
    assert metrics["metrics"]["pr_auc"] is None
    assert "manifest" not in metrics
    for key in ("git_commit", "data_hash", "split_fingerprint", "config_hash", "seed", "timestamp", "beta",
                "cost_per_item"):
        assert key in manifest
    assert manifest["timestamp"].endswith("+00:00")
    assert isinstance(manifest["git_dirty"], bool)
