"""선호/제외 장르, 선호 아티스트 테스트."""
import pytest

from machine_learning.data import CATALOG_PATH

pytestmark = pytest.mark.skipif(not CATALOG_PATH.exists(), reason="catalog.csv 없음 (python -m machine_learning.train)")

from recommendation import recommend_playlist  # noqa: E402
from recommendation.preferences import resolve_genres  # noqa: E402

VOCAB = ["k-pop", "j-pop", "pop", "rock", "hard-rock", "j-rock", "hip-hop", "r-n-b", "jazz", "house", "deep-house"]


def genres_of(result):
    return [set(t["genres"]) for t in result["tracks"]]


def test_resolve_exact_alias_and_partial():
    assert resolve_genres(["k-pop"], VOCAB) == (["k-pop"], [])
    assert resolve_genres(["케이팝", "재즈", "R&B"], VOCAB)[0] == ["jazz", "k-pop", "r-n-b"]
    assert resolve_genres(["rock"], VOCAB)[0] == ["hard-rock", "j-rock", "rock"]      # 이름이 들어간 장르까지
    assert resolve_genres(["House"], VOCAB)[0] == ["deep-house", "house"]


def test_resolve_unknown_genre_is_reported():
    # VOCAB에는 k-ballad가 없으므로 '발라드'도 못 찾은 이름으로 보고됨
    found, unknown = resolve_genres(["발라드", "jazz", "zzzz"], VOCAB)
    assert found == ["jazz"] and unknown == ["발라드", "zzzz"]


def test_korean_indie_and_ballad_aliases():
    vocab = VOCAB + ["indie", "indie-pop", "k-indie", "k-ballad"]
    assert resolve_genres(["발라드"], vocab) == (["k-ballad"], [])
    assert resolve_genres(["한국 인디"], vocab) == (["k-indie"], [])       # 띄어쓰기 → '한국-인디'
    assert resolve_genres(["인디"], vocab)[0] == ["indie", "indie-pop", "k-indie"]   # 해외+한국 인디
    assert resolve_genres(["한국 노래"], vocab)[0] == ["k-ballad", "k-indie", "k-pop"]


def test_preferred_genre_filters_every_track():
    r = recommend_playlist(levels={"energy": "high"}, preferred_genres=["k-pop"], n=8)
    assert r["ok"] and r["count"] == 8
    assert all("k-pop" in g for g in genres_of(r))
    assert r["preferences"]["genres"] == ["k-pop"]


def test_korean_genre_name_works():
    r = recommend_playlist(situation="chill", preferred_genres=["재즈"], n=5)
    assert r["ok"] and all("jazz" in g for g in genres_of(r))


def test_unknown_genre_is_ignored_with_warning():
    r = recommend_playlist(situation="chill", preferred_genres=["트로트"], n=5)   # 카탈로그에 없는 장르
    assert r["ok"] and r["count"] == 5 and any("트로트" in w for w in r["warnings"])


def test_ballad_filters_to_korean_ballad():
    r = recommend_playlist(situation="chill", preferred_genres=["발라드"], n=5)
    assert r["ok"] and r["count"] == 5 and all("k-ballad" in g for g in genres_of(r))


def test_excluded_genre_never_appears():
    r = recommend_playlist(situation="party", excluded_genres=["rock", "metal"], n=15)
    banned = {"rock", "hard-rock", "alt-rock", "j-rock", "psych-rock", "punk-rock", "rock-n-roll",
              "metal", "heavy-metal", "death-metal", "black-metal", "metalcore"}
    assert r["ok"] and not any(banned & g for g in genres_of(r))


def test_genre_only_request_without_levels():
    r = recommend_playlist(preferred_genres=["jazz"], n=4)
    assert r["ok"] and all("jazz" in g for g in genres_of(r)) and not r["warnings"]


def test_preferred_artist_is_included_and_missing_is_reported():
    r = recommend_playlist(situation="party", preferred_artists=["BLACKPINK", "없는가수zzz"], n=10)
    assert r["ok"]
    assert any("blackpink" in t["artists"].lower() for t in r["tracks"])
    assert r["preferences"]["artists"] == ["BLACKPINK"]
    assert r["preferences"]["missing_artists"] == ["없는가수zzz"]


def test_artist_limit_still_applies():
    r = recommend_playlist(situation="party", preferred_artists=["BLACKPINK"], n=10, max_per_artist=1)
    count = sum("blackpink" in t["artists"].split(";")[0].lower() for t in r["tracks"])
    assert count <= 1