import json

import pandas as pd
import pytest

from recommendation.tools import find_similar_tracks, find_track


def small_catalog():
    return pd.DataFrame(
        {
            "track_name": ["Perfect", "Perfect Day", "Shallow"],
            "artists": ["Ed Sheeran", "Lou Reed", "Lady Gaga;Bradley Cooper"],
            "popularity": [87, 70, 84],
        },
        index=[10, 20, 30],
    )


def test_find_track_prefers_exact_name():
    assert find_track("perfect", catalog=small_catalog()) == 10


def test_find_track_partial_name():
    assert find_track("day", catalog=small_catalog()) == 20


def test_find_track_with_artist_hint():
    assert find_track("perfect", "lou reed", catalog=small_catalog()) == 20


def test_find_track_not_found():
    assert find_track("no such song", catalog=small_catalog()) is None


def test_find_track_empty_query():
    assert find_track("  ", catalog=small_catalog()) is None


def test_similar_returns_requested_count():
    result = find_similar_tracks("Perfect", "Ed Sheeran", n=8)
    assert result["found"] is True
    assert result["count"] == 8


def test_query_track_is_excluded():
    result = find_similar_tracks("Perfect", "Ed Sheeran", n=10)
    ids = {t["track_id"] for t in result["tracks"]}
    assert result["query"]["track_id"] not in ids


def test_results_are_sorted_by_similarity():
    result = find_similar_tracks("Perfect", "Ed Sheeran", n=10, max_per_artist=10)
    sims = [t["similarity"] for t in result["tracks"]]
    assert sims == sorted(sims, reverse=True)


def test_result_is_json_serializable():
    json.dumps(find_similar_tracks("Perfect", "Ed Sheeran", n=5))


def test_unknown_track_returns_not_found():
    result = find_similar_tracks("zzzz no such song 12345")
    assert result["found"] is False
    assert result["tracks"] == []


def test_invalid_n_raises():
    with pytest.raises(ValueError):
        find_similar_tracks("Perfect", n=0)