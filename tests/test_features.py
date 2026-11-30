import numpy as np
import pandas as pd
import pytest

from machine_learning.features import (
    FEATURES, LEVELS, build_feature_levels, level_range, level_to_value, to_feature_frame,
)


def frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.random((n, len(FEATURES))), columns=FEATURES)
    df["tempo"] = df["tempo"] * 120 + 60
    df["loudness"] = df["loudness"] * -30
    return df


def test_to_feature_frame_fixes_order_and_drops_extra_columns():
    df = frame(3)[FEATURES[::-1]].assign(track_name="x")
    out = to_feature_frame(df)
    assert list(out.columns) == FEATURES
    assert (out.dtypes == float).all()


def test_to_feature_frame_accepts_single_dict():
    out = to_feature_frame(dict(zip(FEATURES, range(8))))
    assert out.shape == (1, 8)


def test_to_feature_frame_rejects_missing_or_empty():
    with pytest.raises(KeyError):
        to_feature_frame(frame(3).drop(columns="tempo"))
    bad = frame(3)
    bad.loc[0, "energy"] = None
    with pytest.raises(ValueError):
        to_feature_frame(bad)


def test_levels_are_increasing_and_inside_their_band():
    table = build_feature_levels(frame())
    for f in FEATURES:
        values = [table[f][lv]["value"] for lv in LEVELS]
        assert values == sorted(values)
        for lv in LEVELS:
            lo, hi = level_range(f, lv, table)
            assert lo <= table[f][lv]["value"] <= hi


def test_level_to_value_aliases_and_errors():
    table = build_feature_levels(frame())
    assert level_to_value("tempo", "slow", table) == level_to_value("tempo", "low", table)
    assert level_to_value("tempo", "fast", table) == level_to_value("tempo", "high", table)
    with pytest.raises(ValueError):
        level_to_value("energy", "super_high", table)
    with pytest.raises(KeyError):
        level_to_value("liveness", "low", table)


def test_zero_heavy_feature_gets_distinct_levels():
    """instrumentalness처럼 0에 몰린 피처도 단계마다 값이 달라야 한다."""
    df = frame(1000)
    df["instrumentalness"] = np.where(np.arange(1000) < 700, 0.0, df["instrumentalness"])
    table = build_feature_levels(df)
    values = [table["instrumentalness"][lv]["value"] for lv in LEVELS]
    assert values[0] == 0.0
    assert all(a < b for a, b in zip(values, values[1:]))
