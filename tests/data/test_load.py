import json

import pandas as pd
import pytest

from appeals.data.labels import LabelRule
from appeals.data.load import data_hash, load_labeled, load_unlabeled
from appeals.data.schema import COLUMNS, DataValidationError, UnknownCodeError

RULE = LabelRule(other_body_codes={"SYN-OTHER"}, known_codes={"SYN-OTHER", "SYN-CB"})


def _row(i, **kw):
    row = {"id": f"Q{i}", "text": f"синтетический текст {i}", "outcome_code": "SYN-CB",
           "category": "SYN-CAT-A", "banks_and_credit": True}
    row.update(kw)
    return row


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def test_load_merges_multiple_files(tmp_path):
    a = _write(tmp_path / "a.jsonl", [_row(1)])
    b = _write(tmp_path / "b.jsonl", [_row(2, outcome_code="SYN-OTHER", banks_and_credit=False)])
    df = load_labeled([a, b], RULE)
    assert df.id.tolist() == ["Q1", "Q2"]
    assert df.label.tolist() == [1, 0]
    assert df.banks.tolist() == [True, False]
    assert list(df.columns) == COLUMNS
    assert str(df.label.dtype) == "Int8"
    assert df.banks.dtype == bool


def test_load_unlabeled(sample_dir):
    df = load_unlabeled(sample_dir / "unlabeled.jsonl")
    assert len(df) == 500 and df["id"].is_unique
    assert df["label"].isna().all() and str(df["label"].dtype) == "Int8"
    assert df["outcome_code"].isna().all()
    assert list(df.columns) == COLUMNS


def test_duplicate_id_raises_without_leaking_id(tmp_path):
    p = _write(tmp_path / "a.jsonl", [_row(1), _row(2), _row(1)])
    with pytest.raises(DataValidationError) as e:
        load_labeled([p], RULE)
    msg = str(e.value)
    assert "Q1" not in msg and "синтетический" not in msg
    assert "3" in msg and "a.jsonl" in msg


def test_duplicate_id_across_files(tmp_path):
    a = _write(tmp_path / "a.jsonl", [_row(1)])
    b = _write(tmp_path / "b.jsonl", [_row(1)])
    with pytest.raises(DataValidationError) as e:
        load_labeled([a, b], RULE)
    assert "Q1" not in str(e.value)


def test_empty_text_raises_with_rows(tmp_path):
    p = _write(tmp_path / "a.jsonl", [_row(1), _row(2, text="  "), _row(3, text=None)])
    with pytest.raises(DataValidationError) as e:
        load_labeled([p], RULE)
    msg = str(e.value)
    assert "2" in msg and "3" in msg and "Q2" not in msg


def test_missing_code_raises_with_rows(tmp_path):
    p = _write(tmp_path / "a.jsonl", [_row(1, outcome_code=None), _row(2), _row(3, outcome_code="")])
    with pytest.raises(DataValidationError) as e:
        load_labeled([p], RULE)
    msg = str(e.value)
    assert "1" in msg and "3" in msg and "Q1" not in msg


def test_unknown_code_raises(tmp_path):
    p = _write(tmp_path / "a.jsonl", [_row(1, outcome_code="NEW-CODE")])
    with pytest.raises(UnknownCodeError) as e:
        load_labeled([p], RULE)
    assert "NEW-CODE" not in str(e.value) and "Q1" not in str(e.value)


def test_missing_field_raises(tmp_path):
    bad = _row(1)
    del bad["category"]
    p = _write(tmp_path / "a.jsonl", [bad])
    with pytest.raises(DataValidationError) as e:
        load_labeled([p], RULE)
    assert "category" in str(e.value)


def test_invalid_json_line_reports_row_only(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text(json.dumps(_row(1)) + "\n{не json секретный текст\n", encoding="utf-8")
    with pytest.raises(DataValidationError) as e:
        load_labeled([p], RULE)
    assert "2" in str(e.value) and "секретный" not in str(e.value)


def test_banks_must_be_bool(tmp_path):
    p = _write(tmp_path / "a.jsonl", [_row(1, banks_and_credit="да")])
    with pytest.raises(DataValidationError):
        load_labeled([p], RULE)


def test_unsupported_extension(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("x", encoding="utf-8")
    with pytest.raises(DataValidationError):
        load_labeled([p], RULE)


def test_load_xlsx_with_column_mapping(tmp_path):
    columns = {"Номер": "id", "Текст": "text", "Код": "outcome_code",
               "Категория": "category", "Банки": "banks"}
    rule = LabelRule(other_body_codes={"SYN-OTHER"}, known_codes={"SYN-OTHER", "SYN-CB"},
                     columns=columns)
    xlsx = tmp_path / "x.xlsx"
    pd.DataFrame({
        "Номер": [101, 102, 103],
        "Текст": ["один", "два", "три"],
        "Код": ["SYN-CB", "SYN-OTHER", "SYN-CB"],
        "Категория": ["SYN-CAT-A"] * 3,
        "Банки": [True, False, True],
        "Лишняя": [1, 2, 3],
    }).to_excel(xlsx, index=False)
    df = load_labeled([xlsx], rule)
    assert df["id"].tolist() == ["101", "102", "103"]
    assert df["label"].tolist() == [1, 0, 1]
    assert df["banks"].tolist() == [True, False, True]
    assert list(df.columns) == COLUMNS


def test_xlsx_row_numbers_are_sheet_rows(tmp_path):
    columns = {"Номер": "id", "Текст": "text", "Код": "outcome_code",
               "Категория": "category", "Банки": "banks"}
    rule = LabelRule(other_body_codes={"SYN-OTHER"}, known_codes={"SYN-OTHER", "SYN-CB"},
                     columns=columns)
    xlsx = tmp_path / "x.xlsx"
    pd.DataFrame({
        "Номер": [1, 2], "Текст": ["один", ""], "Код": ["SYN-CB", "SYN-CB"],
        "Категория": ["c", "c"], "Банки": [True, True],
    }).to_excel(xlsx, index=False)
    with pytest.raises(DataValidationError) as e:
        load_labeled([xlsx], rule)
    assert "3" in str(e.value)  # заголовок — строка 1, вторая запись — строка 3


def test_xlsx_without_mapping_raises(tmp_path):
    xlsx = tmp_path / "x.xlsx"
    pd.DataFrame({"a": [1]}).to_excel(xlsx, index=False)
    with pytest.raises(DataValidationError):
        load_labeled([xlsx], RULE)


def test_data_hash_is_order_independent(sample_df):
    assert data_hash(sample_df) == data_hash(sample_df.sample(frac=1, random_state=0))


def test_data_hash_changes_with_text_or_label(sample_df):
    base = data_hash(sample_df)
    changed_text = sample_df.copy()
    changed_text.loc[changed_text.index[0], "text"] += " ."
    assert data_hash(changed_text) != base
    changed_label = sample_df.copy()
    i = changed_label.index[0]
    changed_label.loc[i, "label"] = 1 - changed_label.loc[i, "label"]
    assert data_hash(changed_label) != base


def test_data_hash_ignores_other_columns(sample_df):
    other = sample_df.copy()
    other["unused_metadata"] = "x"
    assert data_hash(other) == data_hash(sample_df)


def test_data_hash_is_sha256_hex(sample_df):
    h = data_hash(sample_df)
    assert len(h) == 64 and int(h, 16) >= 0


@pytest.fixture
def single_xlsx(tmp_path):
    # Все заголовки и значения искусственные; четыре страты в одном файле.
    rows = [_row(i, id=f"000{i}", outcome_code=code, banks_and_credit=banks)
            for i, (code, banks) in enumerate([
                ("SYN-CB", True), ("SYN-OTHER", True),
                ("SYN-CB", False), ("SYN-OTHER", False)], 1)]
    columns = {"syn_id": "id", "syn_text": "text", "syn_code": "outcome_code",
               "syn_category": "category", "syn_banks": "banks"}
    frame = pd.DataFrame(rows).rename(columns={
        "id": "syn_id", "text": "syn_text", "outcome_code": "syn_code",
        "category": "syn_category", "banks_and_credit": "syn_banks"})
    path = tmp_path / "labeled.xlsx"
    rule = LabelRule(other_body_codes={"SYN-OTHER"}, known_codes={"SYN-OTHER", "SYN-CB"},
                     columns=columns)
    return path, frame, rule


def test_single_xlsx_preserves_all_strata_ids_and_texts(single_xlsx):
    path, frame, rule = single_xlsx
    frame.to_excel(path, index=False)
    df = load_labeled([path], rule)
    assert df.id.tolist() == frame.syn_id.tolist()
    assert df.text.tolist() == frame.syn_text.tolist()
    assert set(zip(df.label, df.banks)) == {(0, False), (0, True), (1, False), (1, True)}


@pytest.mark.parametrize("field,value", [("syn_id", "0001"), ("syn_text", "  "),
                                         ("syn_banks", "invalid")])
def test_single_xlsx_rejects_invalid_records(single_xlsx, field, value):
    path, frame, rule = single_xlsx
    frame[field] = frame[field].astype(object)
    frame.loc[1, field] = value
    frame.to_excel(path, index=False)
    with pytest.raises(DataValidationError):
        load_labeled([path], rule)


@pytest.mark.parametrize('field,value', [('banks', False), ('category', 'synthetic-new'), ('outcome_code', 'synthetic-new')])
def test_hash_covers_all_significant_fields(sample_df, field, value):
    from appeals.data.load import data_hash
    changed = sample_df.copy()
    if field == 'banks':
        value = not bool(changed.loc[0, field])
    changed.loc[0, field] = value
    assert data_hash(changed) != data_hash(sample_df)

def test_expert_outcomes_preserved_for_identical_text(tmp_path):
    outcomes = ["SYN-OTHER", "SYN-CB", "SYN-CB-442", "SYN-MIXED"]
    rule = LabelRule({"SYN-OTHER"}, set(outcomes))
    rows = [_row(i, text="Прошу помочь", outcome_code=code, label=0,
                 registry={"organization": i}) for i, code in enumerate(outcomes)]
    frame = load_labeled([_write(tmp_path / "a.jsonl", rows)], rule)
    assert frame.label.tolist() == [0, 1, 1, 1]
    assert frame.outcome_code.tolist() == outcomes
    assert frame.columns.tolist() == COLUMNS


def test_ambiguous_outcome_rejected(tmp_path):
    path = _write(tmp_path / "a.jsonl", [_row(1, outcome_code=["SYN-CB", "SYN-OTHER"])])
    with pytest.raises(DataValidationError) as error:
        rule = LabelRule({"SYN-OTHER"}, {"SYN-OTHER", "['SYN-CB', 'SYN-OTHER']"})
        load_labeled([path], rule)
    assert "SYN-CB" not in str(error.value)

def test_duplicate_outcome_rejected(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text(json.dumps(_row(1))[:-1] + ', "outcome_code": "SYN-OTHER"}')
    with pytest.raises(DataValidationError, match="Неоднозначный"):
        load_labeled([path], RULE)
