import hashlib

import numpy as np
import pandas as pd
import pytest

from appeals.models import registry
from appeals.models.keywords import DEFAULT_LEXICON, Keywords

EMPTY = pd.DataFrame({"id": [], "banks": [], "category": []})
META2 = pd.DataFrame({"id": ["a", "b"], "banks": [True, True], "category": ["x", "y"]})


@pytest.fixture
def lex(tmp_path):
    p = tmp_path / "lex.yaml"
    p.write_text(
        "cb:\n  - кредит\n  - вклад\n  - бюро кредитных историй\n"
        "other:\n  - мусор\n  - управляющая компания\n  - ёлк\n",
        encoding="utf-8",
    )
    return p


def test_keywords_scores_direction(lex):
    m = Keywords(lex).fit([], np.array([]), EMPTY)
    p = m.predict_proba(["не вывозят мусор, управляющая компания", "банк не одобрил кредит"], META2)
    assert p[0] < 0.5 < p[1]


def test_keywords_no_hits_is_half(lex):
    m = Keywords(lex)
    p = m.predict_proba(["погода хорошая", ""], META2)
    assert p.dtype == float and (p == 0.5).all()


def test_keywords_score_is_sigmoid_of_distinct_hit_difference(lex):
    m = Keywords(lex)
    # кредит (повтор не считается) и вклад против мусора: 2 - 1 = 1
    p = m.predict_proba(["Кредит, кредиты, КРЕДИТ и вклад; мусор"], META2.head(1))
    assert p[0] == pytest.approx(1 / (1 + np.exp(-1)))


def test_keywords_normalises_yo_and_matches_multiword_substring(lex):
    m = Keywords(lex)
    p = m.predict_proba(["Ёлка во дворе", "жалоба на бюро Кредитных Историй"], META2)
    assert p[0] < 0.5 < p[1]


def test_keywords_frozen_state_is_lexicon_hash(lex):
    m = Keywords(lex)
    assert m.frozen_state() == {"lexicon_sha256": hashlib.sha256(lex.read_bytes()).hexdigest()}
    assert m.cost.seconds >= 0.0


def test_keywords_records_inference_time(lex):
    m = Keywords(lex)
    m.predict_proba(["кредит"], META2.head(1))
    assert m.cost.seconds > 0.0


def test_default_lexicon_exists_and_is_lowercase():
    import yaml

    data = yaml.safe_load(DEFAULT_LEXICON.read_text(encoding="utf-8"))
    assert set(data) == {"cb", "other"}
    for stems in data.values():
        assert stems and all(s == s.lower() and "ё" not in s for s in stems)


def test_registry_builds_keywords(settings):
    m = registry.build({"method": "keywords"}, settings)
    assert isinstance(m, Keywords) and m.name == "keywords"
    assert m.predict_proba(["банк не одобрил кредит"], META2.head(1))[0] > 0.5


def test_multiword_stem_matches_across_newline_and_double_space(lex):
    m = Keywords(lex).fit([], np.array([]), EMPTY)
    p = m.predict_proba(["бюро\nкредитных   историй", "бюро кредитных историй"], META2)
    assert p[0] == p[1] > 0.5


@pytest.mark.parametrize(
    ("text", "above"),
    [
        ("Банк выдал дорогой кредит", True),
        ("Не начислили страховую пенсию", False),
        ("Финансовое положение семьи тяжёлое, не платят пособие", False),
        ("Во дворе не убирают снег", False),
        ("Страховая компания отказала по ОСАГО", True),
    ],
)
def test_default_lexicon_avoids_noisy_stems(text, above):
    p = Keywords().predict_proba([text], META2.head(1))[0]
    assert (p > 0.5) if above else (p < 0.5)
