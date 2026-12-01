import pytest

from recommendation.profile import build_target_profile
from recommendation.scoring import score_external_tracks
from recommendation.tools import rank_external_tracks

LEVELS = {"energy": "low", "valence": "low"}


def make_track(target, name, artist, **change):
    values = dict(target)
    values.update(change)
    return {"track_id": name, "track_name": name, "artists": artist, "source": "reccobeats", **values}


def make_lookup(table):
    def lookup(name, artist=None):
        if name in table:
            return {"status": "reccobeats", "message": "", "track": table[name]}
        return {"status": "not_found", "message": "못 찾음", "candidates": []}
    return lookup


def setup():
    target = build_target_profile(LEVELS)["target"]
    table = {
        "near": make_track(target, "near", "A"),
        "far": make_track(target, "far", "B", energy=0.95, valence=0.9),
    }
    return target, table


def test_closer_track_ranks_first():
    _, table = setup()
    items = [{"track_name": "far", "artist": "B"}, {"track_name": "near", "artist": "A"}]
    result = rank_external_tracks(items, LEVELS, lookup=make_lookup(table))
    assert [t["track_name"] for t in result["tracks"]] == ["near", "far"]
    assert result["found"] is True


def test_unresolved_tracks_are_reported():
    _, table = setup()
    items = [{"track_name": "near", "artist": "A"}, {"track_name": "ghost", "artist": "Z"}]
    result = rank_external_tracks(items, LEVELS, lookup=make_lookup(table))
    assert result["count"] == 1
    assert result["unresolved"][0]["track_name"] == "ghost"


def test_version_duplicates_are_removed():
    target, _ = setup()
    table = {
        "Song": make_track(target, "Song", "A"),
        "Song (Remix)": make_track(target, "Song (Remix)", "A"),
    }
    items = [{"track_name": "Song", "artist": "A"}, {"track_name": "Song (Remix)", "artist": "A"}]
    result = rank_external_tracks(items, LEVELS, lookup=make_lookup(table))
    assert result["count"] == 1


def test_respects_n():
    target, _ = setup()
    table = {f"s{i}": make_track(target, f"s{i}", f"artist{i}") for i in range(3)}
    items = [{"track_name": f"s{i}", "artist": f"artist{i}"} for i in range(3)]
    result = rank_external_tracks(items, LEVELS, n=2, lookup=make_lookup(table))
    assert result["count"] == 2


def test_lookup_error_is_handled_per_track():
    def broken(name, artist=None):
        raise RuntimeError("network down")

    result = rank_external_tracks([{"track_name": "x", "artist": "y"}], LEVELS, lookup=broken)
    assert result["found"] is False
    assert result["unresolved"][0]["status"] == "error"


def test_requires_levels_or_profile():
    with pytest.raises(ValueError):
        rank_external_tracks([{"track_name": "x"}])


def test_track_with_missing_feature_is_dropped():
    profile = build_target_profile(LEVELS)
    track = make_track(profile["target"], "t", "A", energy=None)
    assert score_external_tracks([track], profile).empty
    