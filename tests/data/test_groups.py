import numpy as np

from appeals.data.groups import near_duplicate_groups


def test_near_duplicates_share_group():
    g = near_duplicate_groups(["Банк списал деньги с карты", "банк  списал деньги с карты!", "Не вывозят мусор"])
    assert g[0] == g[1] != g[2]


def test_exact_duplicates_after_normalization():
    g = near_duplicate_groups(["Счёт 123 закрыт", "счёт  456   закрыт", "Совсем другой текст про вклад"])
    assert g[0] == g[1] != g[2]


def test_groups_are_consecutive_and_one_per_unrelated_text():
    g = near_duplicate_groups(["аааа ббб вв", "кккк лллл мм", "жжжж зззз ии"])
    assert list(g) == [0, 1, 2]
    assert g.dtype.kind == "i"


def test_threshold_controls_merging():
    texts = ["банк списал деньги с карты без моего согласия", "банк списал деньги с карты"]
    assert len(set(near_duplicate_groups(texts, threshold=0.99))) == 2
    assert len(set(near_duplicate_groups(texts, threshold=0.5))) == 1


def test_transitive_union():
    a = "банк списал деньги с карты без предупреждения вчера"
    b = "банк списал деньги с карты без предупреждения вчера вечером"
    c = "банк списал деньги с карты без предупреждения вчера вечером снова"
    g = near_duplicate_groups([a, b, c], threshold=0.85)
    assert g[0] == g[1] == g[2]


def test_empty_and_short_texts_do_not_crash():
    g = near_duplicate_groups(["", "", "ab", "ab", "нормальный текст обращения"])
    assert g[0] == g[1] and g[2] == g[3]
    assert len(set(g)) == 3
    assert len(near_duplicate_groups([])) == 0


def test_blocked_computation_matches_small(monkeypatch):
    import appeals.data.groups as groups

    texts = [f"вклад номер {i} закрыт банком без уведомления клиента" for i in range(5)] + [
        "ремонт дороги во дворе", "ремонт дороги во дворе!", "шум от соседей ночью"]
    full = near_duplicate_groups(texts, threshold=0.95)
    monkeypatch.setattr(groups, "_BLOCK", 2)
    assert np.array_equal(near_duplicate_groups(texts, threshold=0.95), full)


def test_sample_pairs_are_grouped(sample_df):
    g = near_duplicate_groups(sample_df.text.tolist(), threshold=0.8)
    assert len(set(g)) < len(sample_df)
