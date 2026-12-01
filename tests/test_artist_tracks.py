import pandas as pd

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