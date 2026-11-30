import pytest

from machine_learning.features import FEATURES
from recommendation.profile import build_target_profile


def test_target_has_all_features():
    result = build_target_profile({"energy": "low"})
    assert set(result["target"]) == set(FEATURES)


def test_level_value_is_applied():
    result = build_target_profile({"energy": "low"})
    assert result["target"]["energy"] == pytest.approx(0.432, abs=0.001)


def test_ranges_only_for_given_levels():
    result = build_target_profile({"energy": "low", "valence": "low"})
    assert set(result["ranges"]) == {"energy", "valence"}


def test_unknown_feature_raises():
    with pytest.raises(ValueError):
        build_target_profile({"unknown": "low"})