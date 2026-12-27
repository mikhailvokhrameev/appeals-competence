import pandas as pd
import pytest

from appeals.experiments.preflight import validate_training_parts


def _part(groups: int = 6) -> pd.DataFrame:
    return pd.DataFrame(
        [(group, label, banks) for group in range(groups) for label in (0, 1) for banks in (0, 1)],
        columns=["group", "label", "banks"],
    )


def test_preflight_accepts_sufficient_inner_training_parts():
    validate_training_parts([_part()], k_values=(0, 3, 8), inner_folds=3)


@pytest.mark.parametrize(
    "bad_part, k, reason",
    [
        (_part().query("label == 1"), 8, "class"),
        (_part(2), 8, "group"),
        (_part(3), 9, "inner fold 1 train: k_shot=9"),
    ],
)
def test_preflight_rejects_last_part(bad_part, k, reason):
    with pytest.raises(ValueError, match=f"part 2.*{reason}"):
        validate_training_parts([_part(), bad_part], k_values=(0, k), inner_folds=3)


def test_preflight_requires_both_observed_categorical_classes():
    part = _part().query("label == 0").copy()
    part["label"] = pd.Categorical(part["label"], categories=[0, 1])

    with pytest.raises(ValueError, match="part 1: train: both classes"):
        validate_training_parts([part], k_values=(0,), inner_folds=3)
