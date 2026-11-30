import pandas as pd
import pytest

from recommendation.profile import build_target_profile
from recommendation.scoring import score_candidates


def make_candidates(target):
    near = dict(target)                                # 목표와 똑같은 곡
    far = dict(target, energy=0.95, valence=0.9)       # 목표와 먼 곡
    df = pd.DataFrame([near, far], index=[5, 9])
    df["track_name"] = ["near", "far"]
    df["popularity"] = [10, 100]
    return df


@pytest.fixture
def profile():
    return build_target_profile({"energy": "low", "valence": "low"})


def test_closer_track_ranks_first(profile):
    result = score_candidates(
        make_candidates(profile["target"]), profile, popularity_weight=0
    )
    assert result.iloc[0]["track_name"] == "near"
    assert result.iloc[0]["similarity"] > result.iloc[1]["similarity"]


def test_popularity_weight_can_flip_order(profile):
    result = score_candidates(
        make_candidates(profile["target"]), profile, popularity_weight=1
    )
    assert result.iloc[0]["track_name"] == "far"


def test_scores_between_0_and_1(profile):
    result = score_candidates(make_candidates(profile["target"]), profile)
    assert result["score"].between(0, 1).all()


def test_condition_rate(profile):
    result = score_candidates(make_candidates(profile["target"]), profile)
    assert result.loc[5, "condition_rate"] == 1.0
    assert result.loc[9, "condition_rate"] == 0.0


def test_index_is_preserved(profile):
    result = score_candidates(make_candidates(profile["target"]), profile)
    assert set(result.index) == {5, 9}


def test_invalid_weight_raises(profile):
    with pytest.raises(ValueError):
        score_candidates(
            make_candidates(profile["target"]), profile, popularity_weight=1.5
        )