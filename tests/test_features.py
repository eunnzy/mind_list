import numpy as np
import pandas as pd
import pytest

from machine_learning.features import (
    FEATURES, LEVELS, build_feature_levels, fill_target, level_range, level_to_value, to_feature_frame,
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


# ── fill_target (조건부 중앙값) ─────────────────────────────────────
def correlated(n=2000, seed=1):
    """energy가 낮을수록 acousticness가 높고 loudness가 낮은 가짜 곡들 (실제 데이터와 같은 방향)."""
    df = frame(n, seed)
    df["acousticness"] = (1 - df["energy"]).clip(0, 1)
    df["loudness"] = -30 + 25 * df["energy"]
    return to_feature_frame(df)


@pytest.fixture
def ref(monkeypatch):
    import machine_learning.features as F
    df = correlated()
    monkeypatch.setattr(F, "_reference_tracks", lambda: df)
    return df, build_feature_levels(df)


def test_fill_target_uses_tracks_matching_given_levels(ref):
    df, table = ref
    t = fill_target({"energy": "low"}, table)
    assert set(t) == set(FEATURES)
    assert t["energy"] == table["energy"]["low"]["value"]          # 준 단계는 그대로
    assert t["acousticness"] > df["acousticness"].median() + 0.2   # 잔잔한 곡 쪽으로 따라옴
    assert t["loudness"] < df["loudness"].median() - 4


def test_fill_target_without_levels_is_overall_median(ref):
    df, table = ref
    assert fill_target({}, table) == pytest.approx(df.median().to_dict())
    assert fill_target({"tempo": None}, table) == pytest.approx(df.median().to_dict())


def test_fill_target_falls_back_to_nearest_when_combination_is_rare(ref):
    df, table = ref
    # energy 매우 높음 + acousticness 매우 높음: 이 가짜 데이터에선 동시에 만족하는 곡이 0
    t = fill_target({"energy": "very_high", "acousticness": "very_high", "tempo": "fast"}, table)
    assert t["energy"] == table["energy"]["very_high"]["value"]
    assert t["acousticness"] == table["acousticness"]["very_high"]["value"]
    assert t["tempo"] == table["tempo"]["high"]["value"]           # fast → high
    assert all(np.isfinite(v) for v in t.values())


def test_fill_target_rejects_unknown_feature_or_level(ref):
    _, table = ref
    with pytest.raises(KeyError):
        fill_target({"liveness": "low"}, table)
    with pytest.raises(ValueError):
        fill_target({"energy": "super"}, table)
