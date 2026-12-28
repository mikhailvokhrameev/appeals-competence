import pandas as pd
import pytest

from appeals.data.labels import LabelRule
from appeals.data.schema import UnknownCodeError

RULE = LabelRule(
    other_body_codes={"SYN-OTHER"},
    known_codes={"SYN-OTHER", "SYN-CB", "SYN-CB-442", "SYN-MIXED"},
)


def test_only_other_body_is_not_cb():
    s = RULE.apply(pd.Series(["SYN-OTHER", "SYN-CB", "SYN-CB-442", "SYN-MIXED"]))
    assert s.tolist() == [0, 1, 1, 1]
    assert str(s.dtype) == "Int8"


def test_unknown_code_raises_without_codes():
    with pytest.raises(UnknownCodeError) as e:
        RULE.apply(pd.Series(["SYN-CB", "NEW-CODE", "NEW-CODE", "ANOTHER"]))
    msg = str(e.value)
    assert "2" in msg and "NEW-CODE" not in msg and "ANOTHER" not in msg


def test_apply_keeps_index():
    s = RULE.apply(pd.Series(["SYN-OTHER", "SYN-CB"], index=[5, 9]))
    assert s.index.tolist() == [5, 9]


def test_from_yaml(tmp_path):
    p = tmp_path / "rule.yaml"
    p.write_text(
        "other_body_codes: [SYN-OTHER]\n"
        "known_codes: [SYN-OTHER, SYN-CB]\n"
        "columns: {Номер: id, Текст: text}\n",
        encoding="utf-8",
    )
    rule = LabelRule.from_yaml(p)
    assert rule.other_body_codes == {"SYN-OTHER"}
    assert rule.known_codes == {"SYN-OTHER", "SYN-CB"}
    assert rule.columns == {"Номер": "id", "Текст": "text"}


def test_from_yaml_without_columns(sample_dir):
    rule = LabelRule.from_yaml(sample_dir / "label_rule.yaml")
    assert rule.columns == {}
    assert rule.other_body_codes <= rule.known_codes


def test_other_body_code_must_be_known():
    with pytest.raises(ValueError):
        LabelRule(other_body_codes={"X"}, known_codes={"Y"})


def test_integer_codes_from_yaml_match_string_codes(tmp_path):
    p = tmp_path / "rule.yaml"
    p.write_text("other_body_codes: [12]\nknown_codes: [12, 30]\n", encoding="utf-8")
    rule = LabelRule.from_yaml(p)
    assert rule.other_body_codes == {"12"} and rule.known_codes == {"12", "30"}
    assert rule.apply(pd.Series(["12", "30"])).tolist() == [0, 1]
    assert rule.apply(pd.Series([12, 30, None])).tolist()[:2] == [0, 1]
