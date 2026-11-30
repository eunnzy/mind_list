import pandas as pd

from recommendation.filtering import filter_candidates


def make_catalog():
    return pd.DataFrame(
        {
            "track_name": ["a", "b", "c", "d"],
            "energy": [0.2, 0.3, 0.9, 0.35],
            "popularity": [50, 80, 90, 10],
            "explicit": [False, True, False, False],
        }
    )


def test_range_filter():
    result = filter_candidates(
        {"energy": (0.1, 0.4)}, min_candidates=1, catalog=make_catalog()
    )
    assert set(result["track_name"]) == {"a", "b", "d"}


def test_excludes_explicit():
    result = filter_candidates(
        {"energy": (0.1, 0.4)},
        allow_explicit=False,
        min_candidates=1,
        catalog=make_catalog(),
    )
    assert set(result["track_name"]) == {"a", "d"}


def test_min_popularity():
    result = filter_candidates(
        {"energy": (0.1, 0.4)},
        min_popularity=40,
        min_candidates=1,
        catalog=make_catalog(),
    )
    assert set(result["track_name"]) == {"a", "b"}


def test_fallback_fills_to_min_candidates():
    result = filter_candidates(
        {"energy": (0.8, 0.95)}, min_candidates=3, catalog=make_catalog()
    )
    assert len(result) == 3