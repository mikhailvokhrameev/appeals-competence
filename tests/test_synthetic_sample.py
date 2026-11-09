import json
from collections import Counter
from itertools import combinations

import pytest
import yaml


@pytest.fixture
def sample_records(sample_dir):
    return {
        name: [json.loads(line) for line in (sample_dir / f"{name}.jsonl").read_text().splitlines()]
        for name in ("labeled", "unlabeled")
    }


def test_sample_fields_and_unique_ids(sample_records):
    records = sample_records["labeled"] + sample_records["unlabeled"]
    for record in records:
        assert set(record) == {"id", "text", "outcome_code", "category", "banks_and_credit"}
        for field in ("id", "text"):
            assert isinstance(record[field], str) and record[field].strip()
        assert isinstance(record["banks_and_credit"], bool)
    ids = [record["id"] for record in records]
    assert len(ids) == len(set(ids))
    assert all(record["outcome_code"] is None for record in sample_records["unlabeled"])


def test_sample_codes_labels_and_strata(sample_records, sample_dir):
    rule = yaml.safe_load((sample_dir / "label_rule.yaml").read_text())
    records = sample_records["labeled"]
    codes = {record["outcome_code"] for record in records}
    assert codes == set(rule["known_codes"])
    strata = Counter(
        (record["outcome_code"] not in rule["other_body_codes"], record["banks_and_credit"])
        for record in records
    )
    assert set(strata) == {(True, True), (True, False), (False, True), (False, False)}
    assert min(strata.values()) >= 12


def test_duplicates_differ_in_one_or_two_words_with_same_label(sample_records, sample_dir):
    records = sample_records["labeled"]
    rule = yaml.safe_load((sample_dir / "label_rule.yaml").read_text())
    by_id = {record["id"]: record for record in records}
    duplicates = [record for record in records if record["id"].endswith("d")]
    assert 3 <= len(duplicates) <= 4
    for duplicate in duplicates:
        original = by_id[duplicate["id"][:-1]]
        a, b = original["text"].split(), duplicate["text"].split()
        assert len(a) == len(b)
        assert 1 <= sum(x != y for x, y in zip(a, b)) <= 2
        assert (original["outcome_code"] in rule["other_body_codes"]) == (
            duplicate["outcome_code"] in rule["other_body_codes"]
        )


def test_labeled_text_diversity_except_duplicate_pairs(sample_records):
    for a, b in combinations(sample_records["labeled"], 2):
        is_pair = a["id"] + "d" == b["id"] or b["id"] + "d" == a["id"]
        words_a, words_b = set(a["text"].lower().split()), set(b["text"].lower().split())
        similarity = len(words_a & words_b) / len(words_a | words_b)
        if is_pair:
            assert similarity >= 0.8, (a["id"], b["id"], similarity)
        else:
            assert similarity < 0.6, (a["id"], b["id"], similarity)
