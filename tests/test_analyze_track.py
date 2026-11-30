import json

import pandas as pd

from machine_learning.features import FEATURES
from recommendation.tools import analyze_track


def feature_catalog():
    """피처 값이 곡마다 0/20, 1/20, ... 19/20인 가짜 카탈로그 (song0이 가장 낮고 song19가 가장 높음)."""
    rows = []
    for i in range(20):
        rows.append(
            {
                "track_id": f"id{i}",
                "track_name": f"song{i}",
                "artists": f"artist{i}",
                "album_name": f"album{i}",
                "genres": ["pop"],
                "popularity": 50,
                "explicit": False,
                "cluster_name": "테스트 군집",
                **{f: i / 20 for f in FEATURES},
            }
        )
    return pd.DataFrame(rows)


def test_lowest_track_gets_low_phrases():
    result = analyze_track("song0", catalog=feature_catalog())
    assert result["found"] is True
    assert result["features"]["energy"]["level"] == "very_low"
    assert "조용하고 잔잔한 느낌" in result["highlights"]


def test_highest_track_gets_high_phrases():
    result = analyze_track("song19", catalog=feature_catalog())
    assert result["features"]["energy"]["level"] == "very_high"
    assert "강렬하고 에너지 넘치는 느낌" in result["highlights"]


def test_middle_track_has_no_highlights():
    result = analyze_track("song10", catalog=feature_catalog())
    assert result["highlights"] == []
    assert "중간 수준" in result["summary"]


def test_highlights_are_limited_to_four():
    result = analyze_track("song0", catalog=feature_catalog())
    assert len(result["highlights"]) <= 4


def test_unknown_track_returns_not_found():
    result = analyze_track("no such song", catalog=feature_catalog())
    assert result["found"] is False


def test_real_catalog_track():
    result = analyze_track("Perfect", "Ed Sheeran")
    assert result["found"] is True
    assert result["cluster_name"] == "잔잔한 어쿠스틱"
    assert set(result["features"]) == set(FEATURES)
    json.dumps(result)  # JSON으로 바꿀 수 있어야 한다