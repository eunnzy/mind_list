import json
from collections import Counter

import pytest

from recommendation.playlist import recommend_playlist

LEVELS = {"energy": "low", "valence": "low", "tempo": "slow"}


def test_returns_requested_number_of_tracks():
    result = recommend_playlist(LEVELS, n=8)
    assert result["count"] == 8
    assert len(result["tracks"]) == 8


def test_result_is_json_serializable():
    result = recommend_playlist(LEVELS, n=5)
    json.dumps(result)  # 오류 없이 통과해야 한다


def test_track_has_required_fields():
    track = recommend_playlist(LEVELS, n=3)["tracks"][0]
    for key in ("track_name", "artists", "energy", "score"):
        assert key in track


def test_flow_up_sorts_energy_ascending():
    tracks = recommend_playlist(LEVELS, n=10, flow="up")["tracks"]
    energies = [t["energy"] for t in tracks]
    assert energies == sorted(energies)


def test_artist_cap_is_applied():
    tracks = recommend_playlist(LEVELS, n=10, max_per_artist=2)["tracks"]
    counts = Counter(t["artists"].split(";")[0].lower() for t in tracks)
    assert max(counts.values()) <= 2


def test_min_popularity_is_applied():
    tracks = recommend_playlist(LEVELS, n=10, min_popularity=60)["tracks"]
    assert all(t["popularity"] >= 60 for t in tracks)


def test_excludes_explicit_when_requested():
    tracks = recommend_playlist(LEVELS, n=10, allow_explicit=False)["tracks"]
    assert all(not t["explicit"] for t in tracks)


def test_invalid_flow_raises():
    with pytest.raises(ValueError):
        recommend_playlist(LEVELS, flow="zigzag")