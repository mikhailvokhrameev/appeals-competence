import json

from make_synthetic_sample import generate, main

SEED = 20261022


def test_sample_is_deterministic():
    assert generate(seed=SEED) == generate(seed=SEED)


def test_sample_covers_strata():
    recs = generate(seed=SEED)["labeled"]
    strata = {(r["outcome_code"] == "SYN-OTHER", r["banks_and_credit"]) for r in recs}
    assert strata == {(True, True), (True, False), (False, True), (False, False)}


def test_sample_has_near_duplicates():
    recs = generate(seed=SEED)["labeled"]
    assert sum(r["id"].endswith("d") for r in recs) >= 3


def test_duplicates_differ_in_one_or_two_words_with_same_label():
    recs = generate(seed=SEED)["labeled"]
    by_id = {r["id"]: r for r in recs}
    dups = [r for r in recs if r["id"].endswith("d")]
    assert 3 <= len(dups) <= 4
    for d in dups:
        o = by_id[d["id"][:-1]]
        a, b = o["text"].split(), d["text"].split()
        assert len(a) == len(b)
        assert 1 <= sum(x != y for x, y in zip(a, b)) <= 2
        assert o["outcome_code"] == d["outcome_code"]


def test_sizes_codes_and_fields():
    s = generate(seed=SEED)
    labeled = s["labeled"]
    assert 100 <= len(labeled) <= 140
    share = sum(r["outcome_code"] == "SYN-OTHER" for r in labeled) / len(labeled)
    assert 0.2 <= share <= 0.3
    assert {r["outcome_code"] for r in labeled} == {"SYN-OTHER", "SYN-CB", "SYN-CB-442", "SYN-MIXED"}
    assert 400 <= len(s["unlabeled"]) <= 600
    for r in labeled + s["unlabeled"]:
        assert set(r) == {"id", "text", "outcome_code", "category", "banks_and_credit"}
        assert isinstance(r["banks_and_credit"], bool)
    assert all(r["outcome_code"] is None for r in s["unlabeled"])
    ids = [r["id"] for r in labeled + s["unlabeled"]]
    assert len(ids) == len(set(ids))


def test_banks_and_other_files_are_split_by_flag():
    s = generate(seed=SEED)
    assert all(r["banks_and_credit"] for r in s["banks"])
    assert not any(r["banks_and_credit"] for r in s["other"])
    assert len(s["banks"]) + len(s["other"]) == len(s["labeled"])
    for part in ("banks", "other"):
        assert {r["outcome_code"] == "SYN-OTHER" for r in s[part]} == {True, False}


def test_every_stratum_has_at_least_12_records():
    from collections import Counter
    c = Counter((r["outcome_code"] == "SYN-OTHER", r["banks_and_credit"])
                for r in generate(seed=SEED)["labeled"])
    assert len(c) == 4 and min(c.values()) >= 12


def test_no_shared_core_sentences_except_duplicate_pairs():
    from itertools import combinations
    from make_synthetic_sample import jaccard
    recs = generate(seed=SEED)["labeled"]
    for a, b in combinations(recs, 2):
        is_pair = a["id"] + "d" == b["id"] or b["id"] + "d" == a["id"]
        j = jaccard(a["text"], b["text"])
        if is_pair:
            assert j >= 0.8, (a["id"], b["id"], j)
        else:
            assert j < 0.6, (a["id"], b["id"], j)


def test_committed_files_match_generator(tmp_path):
    from pathlib import Path
    main(out_dir=tmp_path)
    committed = Path(__file__).resolve().parent.parent / "data" / "synthetic-sample"
    for p in tmp_path.iterdir():
        assert (committed / p.name).read_bytes() == p.read_bytes(), p.name


def test_main_writes_reproducible_files(tmp_path):
    main(out_dir=tmp_path)
    first = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert set(first) == {"banks.jsonl", "other.jsonl", "unlabeled.jsonl", "label_rule.yaml"}
    main(out_dir=tmp_path)
    assert first == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    raw = first["banks.jsonl"].decode("utf-8")
    assert raw.endswith("\n") and "\\u" not in raw
    json.loads(raw.splitlines()[0])
