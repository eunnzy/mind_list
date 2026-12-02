"""선호/제외 장르, 선호 아티스트 테스트."""
import pytest

from machine_learning.data import CATALOG_PATH

pytestmark = pytest.mark.skipif(not CATALOG_PATH.exists(), reason="catalog.csv 없음 (python -m machine_learning.train)")

from recommendation import recommend_playlist  # noqa: E402
from recommendation.feedback import get_catalog  # noqa: E402
from recommendation.preferences import apply_genre_filters, resolve_genres  # noqa: E402
from recommendation.tools import find_artist_tracks  # noqa: E402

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
    r = recommend_playlist(situation="chill", preferred_genres=["없는장르zzz"], n=5)   # 카탈로그에 없는 장르
    assert r["ok"] and r["count"] == 5 and any("없는장르zzz" in w for w in r["warnings"])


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


# ---- 선호 아티스트: 그 가수 곡을 최대한 많이, 모자란 곡만 다른 가수로 ----
def artist_count(result, name):
    """결과에서 name 이 (협업 포함) 참여한 곡 수."""
    return sum(name.lower() in [a.strip().lower() for a in t["artists"].split(";")] for t in result["tracks"])


def available(name):
    """카탈로그에서 그 가수의 곡 수 (같은 곡의 다른 버전은 하나로)."""
    return find_artist_tracks(name, n=1000, catalog=get_catalog())["count"]


def test_preferred_artist_fills_every_slot_when_enough_tracks():
    n = 10
    assert available("IVE") >= n
    r = recommend_playlist(preferred_artists=["ive"], n=n)      # 대소문자·분위기 조건 상관없이
    assert r["ok"] and r["count"] == n
    assert artist_count(r, "IVE") == n
    assert r["preferences"]["artist_track_count"] == n
    assert not r["warnings"]


def test_artist_limit_is_lifted_for_preferred_artist():
    r = recommend_playlist(preferred_artists=["IVE"], n=10, max_per_artist=1)
    assert artist_count(r, "IVE") == 10


def test_without_levels_preferred_artist_is_ordered_by_popularity():
    r = recommend_playlist(preferred_artists=["IVE"], n=10)
    pops = [t["popularity"] for t in r["tracks"]]
    assert pops == sorted(pops, reverse=True)


def test_korean_artist_name_is_resolved():
    r = recommend_playlist(preferred_artists=["아이브"], n=5)
    assert artist_count(r, "IVE") == 5 and r["preferences"]["missing_artists"] == []


def test_shortage_is_filled_with_other_artists_and_warned():
    have = available("NewJeans")
    n = have + 5
    assert n <= 40
    r = recommend_playlist(preferred_artists=["NewJeans"], n=n)
    assert r["ok"] and r["count"] == n
    assert artist_count(r, "NewJeans") == have
    assert any("다른 가수" in w for w in r["warnings"])
    ids = [t["track_id"] for t in r["tracks"]]
    assert len(ids) == len(set(ids))
    # 채워 넣은 다른 가수 곡에는 아티스트 제한(기본 2곡)이 그대로 적용된다
    others = [t["artists"].split(";")[0].lower() for t in r["tracks"] if "newjeans" not in t["artists"].lower()]
    assert max(others.count(a) for a in set(others)) <= 2


def test_other_artists_keep_the_limit_without_preferred_artist():
    r = recommend_playlist(situation="party", n=10, max_per_artist=1)
    firsts = [t["artists"].split(";")[0].lower() for t in r["tracks"]]
    assert len(firsts) == len(set(firsts))


def test_multiple_preferred_artists_alternate():
    r = recommend_playlist(preferred_artists=["IVE", "aespa"], n=10)
    assert r["count"] == 10
    assert artist_count(r, "IVE") == 5 and artist_count(r, "aespa") == 5


def test_levels_order_preferred_artist_by_mood():
    low = recommend_playlist(preferred_artists=["IVE"], levels={"energy": "low"}, n=5)
    high = recommend_playlist(preferred_artists=["IVE"], levels={"energy": "high"}, n=5)
    assert artist_count(low, "IVE") == 5 and artist_count(high, "IVE") == 5
    mean = lambda r: sum(t["energy"] for t in r["tracks"]) / len(r["tracks"])
    assert mean(low) < mean(high)


def test_exclude_ids_are_respected_for_preferred_artist():
    first = recommend_playlist(preferred_artists=["IVE"], n=10)
    shown = [t["track_id"] for t in first["tracks"]]
    second = recommend_playlist(preferred_artists=["IVE"], n=10, exclude_ids=shown)
    assert not set(shown) & {t["track_id"] for t in second["tracks"]}
    assert artist_count(second, "IVE") == 10          # 다음 IVE 곡들로 채워진다


def test_liked_ids_stay_and_artist_fills_the_rest():
    first = recommend_playlist(preferred_artists=["IVE"], n=6)
    keep = first["tracks"][0]["track_id"]
    r = recommend_playlist(preferred_artists=["IVE"], n=6, liked_ids=[keep])
    ids = [t["track_id"] for t in r["tracks"]]
    assert keep in ids and r["count"] == 6 and len(ids) == len(set(ids))


# ---- 발라드·트로트: 라벨이 붙으면 찾고, 없으면 '없다'고 알린다 ----
import pandas as pd  # noqa: E402

LABELED = VOCAB + ["k-ballad", "trot"]


@pytest.mark.parametrize("name", ["트로트", "트롯", "한국 트로트", "k-trot", "trot", "Trot"])
def test_trot_names_resolve_when_label_exists(name):
    assert resolve_genres([name], LABELED) == (["trot"], [])


@pytest.mark.parametrize("name", ["발라드", "한국 발라드", "ballad", "k-ballad"])
def test_ballad_names_resolve_when_label_exists(name):
    assert resolve_genres([name], LABELED) == (["k-ballad"], [])


def test_trot_label_may_be_named_k_trot():
    # A파트가 라벨을 k-trot 으로 붙여도 B쪽 코드는 그대로 찾는다
    assert resolve_genres(["트로트"], VOCAB + ["k-trot"]) == (["k-trot"], [])


def tiny_catalog():
    return pd.DataFrame({"track_id": ["a", "b", "c"], "genres": [["k-pop"], ["pop"], ["k-pop", "k-ballad"]]})


def test_missing_genre_is_reported_as_unknown_and_not_filtered():
    cat = tiny_catalog()
    out, applied, warnings = apply_genre_filters(cat, ["트로트"], [])
    assert len(out) == len(cat)                                # 라벨이 없으면 장르 제한 없이 진행
    assert applied["genres"] == [] and applied["unknown_genres"] == ["트로트"]
    assert any("트로트" in w and "없" in w for w in warnings)


def test_partly_missing_genre_keeps_found_ones():
    out, applied, warnings = apply_genre_filters(tiny_catalog(), ["발라드", "트로트"], [])
    assert list(out["track_id"]) == ["c"]
    assert applied["genres"] == ["k-ballad"] and applied["unknown_genres"] == ["트로트"]


def test_unknown_excluded_genre_is_reported_too():
    _, applied, _ = apply_genre_filters(tiny_catalog(), [], ["트로트"])
    assert applied["unknown_excluded_genres"] == ["트로트"]


def test_recommend_playlist_reports_unknown_genre_to_agent():
    r = recommend_playlist(situation="party", preferred_genres=["없는장르zzz"], n=5)
    assert r["ok"] and r["count"] == 5                         # 추천은 계속하되
    assert r["preferences"]["unknown_genres"] == ["없는장르zzz"]  # 에이전트가 읽을 수 있게 알려준다
    assert any("없는장르zzz" in w for w in r["warnings"])
