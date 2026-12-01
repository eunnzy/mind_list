import json

import pandas as pd
import pytest

import recommendation
from recommendation import TOOL_FUNCTIONS, TOOL_SCHEMAS, run_function_call
from recommendation import find_artist_tracks as safe_find_artist_tracks
from recommendation.safe import MAX_N
from recommendation.tools import find_artist_tracks


def artist_catalog():
    return pd.DataFrame(
        {
            "track_name": ["Perfect", "Shape of You", "Beautiful People", "Stay", "Darius Song"],
            "artists": [
                "Ed Sheeran", "Ed Sheeran", "Ed Sheeran;Khalid",
                "The Kid LAROI;Justin Bieber", "Darius Rucker",
            ],
            "popularity": [87, 90, 70, 95, 60],
        },
        index=[1, 2, 3, 4, 5],
    )


def test_returns_artist_tracks_by_popularity():
    result = find_artist_tracks("ed sheeran", n=10, catalog=artist_catalog())
    assert result["found"] is True
    assert [t["track_name"] for t in result["tracks"]] == [
        "Shape of You", "Perfect", "Beautiful People",
    ]


def test_collaboration_is_included():
    result = find_artist_tracks("khalid", catalog=artist_catalog())
    assert [t["track_name"] for t in result["tracks"]] == ["Beautiful People"]


def test_no_partial_match_inside_other_names():
    # "iu"는 "Darius Rucker" 안에 글자로만 들어 있으므로 찾으면 안 된다
    result = find_artist_tracks("iu", catalog=artist_catalog())
    assert result["found"] is False


def test_not_found_gives_suggestions():
    result = find_artist_tracks("ed", catalog=artist_catalog())
    assert result["found"] is False
    assert "Ed Sheeran" in result["suggestions"]


def test_respects_n():
    result = find_artist_tracks("ed sheeran", n=2, catalog=artist_catalog())
    assert result["count"] == 2


def test_korean_alias_is_resolved():
    cat = pd.DataFrame(
        {"track_name": ["Eight"], "artists": ["IU;SUGA"], "popularity": [80]},
        index=[1],
    )
    result = find_artist_tracks("아이유", catalog=cat)
    assert result["found"] is True


def test_status_ok_and_partial():
    ok = find_artist_tracks("ed sheeran", n=3, catalog=artist_catalog())
    assert ok["status"] == "ok" and ok["next_step"] is None

    partial = find_artist_tracks("ed sheeran", n=10, catalog=artist_catalog())
    assert partial["status"] == "partial" and partial["next_step"] == "web_search"
    assert partial["requested"] == 10 and partial["count"] == 3


def test_not_found_points_to_web_search():
    result = find_artist_tracks("nobody", catalog=artist_catalog())
    assert result["status"] == "not_in_catalog"
    assert result["next_step"] == "web_search"


# ---- safe.py 안전 버전 (에이전트가 쓰는 진입점) ----
@pytest.fixture
def fake_catalog(monkeypatch):
    monkeypatch.setattr("recommendation.feedback.get_catalog", artist_catalog)


def test_safe_version_is_exported_and_registered():
    assert recommendation.find_artist_tracks is safe_find_artist_tracks
    assert "find_artist_tracks" in TOOL_FUNCTIONS
    schema = next(s for s in TOOL_SCHEMAS if s["name"] == "find_artist_tracks")
    assert schema["parameters"]["required"] == ["artist"]


def test_safe_ok_and_partial_and_not_found_are_all_ok_true(fake_catalog):
    ok = safe_find_artist_tracks("ed sheeran", n=3)
    assert ok["ok"] and ok["status"] == "ok" and ok["next_step"] is None and ok["count"] == 3

    partial = safe_find_artist_tracks("ed sheeran", n=10)     # 모자라도 오류가 아니라 web_search 안내
    assert partial["ok"] and partial["status"] == "partial" and partial["next_step"] == "web_search"

    missing = safe_find_artist_tracks("nobody")
    assert missing["ok"] and missing["found"] is False and missing["next_step"] == "web_search"


def test_safe_korean_alias_and_default_n(fake_catalog):
    r = safe_find_artist_tracks("아이유")
    assert r["ok"] is True and r["requested"] == 10


@pytest.mark.parametrize("artist", ["", "   ", None, 123])
def test_safe_bad_artist_returns_bad_argument(fake_catalog, artist):
    r = safe_find_artist_tracks(artist)
    assert not r["ok"] and r["error"]["code"] == "BAD_ARGUMENT"


def test_safe_n_is_clipped_with_warning(fake_catalog):
    r = safe_find_artist_tracks("ed sheeran", n=1000)
    assert r["ok"] and r["requested"] == MAX_N and r["warnings"]


def test_safe_run_function_call_returns_json(fake_catalog):
    r = json.loads(run_function_call("find_artist_tracks", '{"artist": "ed sheeran", "n": 2}'))
    assert r["ok"] and r["count"] == 2
    bad = json.loads(run_function_call("find_artist_tracks", "{}"))
    assert bad["error"]["code"] == "BAD_ARGUMENTS"


def test_safe_missing_catalog_becomes_error(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("catalog.csv")
    monkeypatch.setattr("recommendation.feedback.get_catalog", boom)
    assert safe_find_artist_tracks("ed sheeran")["error"]["code"] == "CATALOG_MISSING"
