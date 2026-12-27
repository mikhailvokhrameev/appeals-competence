import pytest

from appeals.experiments.grouped import combine_scores, components_for


def test_selected_route_uses_same_frozen_decisions_as_grouped_run():
    methods = {
        "llm_zero": {"threshold": .5},
        "llm_verify": {"threshold": .5},
        "cascade": {"policy": {"low": .25, "high": .75, "second_threshold": .5}},
    }
    scores = {"llm_zero": [0., .5, 1.], "llm_verify": [1., 1., 0.]}
    selected = {"cascade": methods["cascade"]}
    assert components_for(selected) == ("llm_zero", "llm_verify")
    result = combine_scores(selected, scores, 3)
    assert result == {"cascade": {"decisions": [0, 1, 1], "routed": 1}}
    assert combine_scores(methods, scores, 3)["cascade"] == result["cascade"]
    with pytest.raises(ValueError, match="llm_verify"):
        combine_scores(selected, {"llm_zero": scores["llm_zero"]}, 3)
