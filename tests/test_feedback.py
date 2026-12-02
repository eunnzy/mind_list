"""재추천(제외·고정·무작위)과 한 곡 교체 테스트."""
import pytest

from machine_learning.data import CATALOG_PATH

pytestmark = pytest.mark.skipif(not CATALOG_PATH.exists(), reason="catalog.csv 없음 (python -m machine_learning.train)")

from recommendation import recommend_playlist, replace_track  # noqa: E402
from recommendation.playlist import recommend_playlist as raw_recommend  # noqa: E402
from recommendation.safe import _resolve_levels  # noqa: E402


def ids(result):
    return [t["track_id"] for t in result["tracks"]]


def code(result):
    return result["error"]["code"]


def test_without_feedback_same_as_original_engine(monkeypatch):
    # 상황 확률 섞기(A팀 상황 분류기)는 끄고 비교: 기존 엔진은 상황 확률을 쓰지 않음
    monkeypatch.setattr("recommendation.scoring.SITUATION_WEIGHT", 0.0)
    for kw in [dict(situation="study", n=8), dict(situation="party", n=10, flow="arc"),
               dict(levels={"energy": "low", "valence": "low"}, n=8, flow="up")]:
        _, levels = _resolve_levels(kw.get("levels"), kw.get("situation"))
        raw = raw_recommend(levels, n=kw["n"], flow=kw.get("flow", "keep"))
        assert ids(recommend_playlist(**kw)) == ids(raw)


def test_exclude_ids_never_return():
    base = ids(recommend_playlist(situation="study", n=8))
    again = recommend_playlist(situation="study", n=8, exclude_ids=base)
    assert again["ok"] and again["count"] == 8 and not set(base) & set(ids(again))


def test_liked_ids_are_kept_even_from_same_artist():
    base = recommend_playlist(situation="study", n=8)
    liked = ids(base)[:2]
    r = recommend_playlist(situation="study", n=8, liked_ids=liked, exclude_ids=ids(base)[2:])
    assert r["count"] == 8 and set(liked) <= set(ids(r)) and r["liked_ids"] == liked


def test_exclude_wins_over_liked_with_warning():
    base = ids(recommend_playlist(situation="study", n=5))
    r = recommend_playlist(situation="study", n=5, liked_ids=[base[0], "nope"], exclude_ids=[base[0]])
    assert base[0] not in ids(r) and len(r["warnings"]) == 2


def test_flow_is_applied_with_liked_tracks():
    base = ids(recommend_playlist(situation="party", n=8))
    r = recommend_playlist(situation="party", n=8, flow="up", liked_ids=base[:2])
    energy = [t["energy"] for t in r["tracks"]]
    assert energy == sorted(energy)


def test_variety_is_reproducible_with_seed_and_differs_by_seed():
    a = ids(recommend_playlist(situation="study", n=8, variety=0.5, seed=1))
    b = ids(recommend_playlist(situation="study", n=8, variety=0.5, seed=1))
    c = ids(recommend_playlist(situation="study", n=8, variety=0.5, seed=2))
    assert a == b and a != c and a != ids(recommend_playlist(situation="study", n=8))


def test_bad_ids_are_rejected():
    assert code(recommend_playlist(situation="study", exclude_ids=[1, 2])) == "BAD_ARGUMENT"
    assert code(recommend_playlist(situation="study", liked_ids={"a": 1})) == "BAD_ARGUMENT"


def test_replace_track_changes_only_that_slot():
    base = recommend_playlist(situation="study", n=8, flow="up")
    current = ids(base)
    r = replace_track(current_ids=current, replace_id=current[3], situation="study")
    new = ids(r)
    assert r["ok"] and r["replaced"] == current[3]
    assert [a == b for a, b in zip(current, new)] == [i != 3 for i in range(8)]
    assert r["track"]["track_id"] == new[3] and new[3] not in current


def test_replace_track_respects_exclude_and_keeps_artist_limit():
    base = recommend_playlist(situation="party", n=8)
    current = ids(base)
    first = replace_track(current_ids=current, replace_id=current[0], situation="party")
    banned = [first["track"]["track_id"]]
    second = replace_track(current_ids=current, replace_id=current[0], situation="party", exclude_ids=banned)
    assert second["ok"] and second["track"]["track_id"] not in banned
    artists = [t["artists"].split(";")[0].lower() for t in second["tracks"]]
    assert max(artists.count(a) for a in set(artists)) <= 2


def test_replace_track_keeps_genre_condition():
    base = recommend_playlist(levels={"energy": "high"}, preferred_genres=["k-pop"], n=6)
    r = replace_track(current_ids=ids(base), replace_id=ids(base)[1], levels={"energy": "high"},
                      preferred_genres=["k-pop"])
    assert r["ok"] and "k-pop" in r["track"]["genres"]


def test_replace_track_errors():
    base = ids(recommend_playlist(situation="study", n=5))
    assert code(replace_track(current_ids=base, replace_id="not-in-list", situation="study")) == "TRACK_NOT_FOUND"
    assert code(replace_track(current_ids=[], replace_id="x", situation="study")) == "BAD_ARGUMENT"
    assert code(replace_track(current_ids=base + ["zzz-unknown-id"], replace_id=base[0],
                              situation="study")) == "TRACK_NOT_FOUND"