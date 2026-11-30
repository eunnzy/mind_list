import pytest

from machine_learning.data import CATALOG_PATH
from machine_learning.train import KMEANS_PATH, NN_PATH

pytestmark = pytest.mark.skipif(
    not (CATALOG_PATH.exists() and KMEANS_PATH.exists() and NN_PATH.exists()),
    reason="python -m machine_learning.train 먼저 실행",
)
from machine_learning import track_lookup as tl  # noqa: E402

FEATS = dict(danceability=.7, energy=.8, valence=.6, acousticness=.1, instrumentalness=0.0,
             speechiness=.05, tempo=120.0, loudness=-5.0)


def fake_api(monkeypatch, search_content, feats=None, fail=False):
    def get(path, **params):
        if fail:
            raise RuntimeError("down")
        return {"content": search_content} if path == "track/search" else None
    monkeypatch.setattr(tl.rb, "get", get)
    monkeypatch.setattr(tl.rb, "find_artist", lambda *a, **k: None)
    monkeypatch.setattr(tl.rb, "audio_features", lambda ids: {i: {**FEATS, "href": i} for i in ids} if feats is None else feats)


def track(title, artist, sid, pop=50):
    return {"trackTitle": title, "artists": [{"name": artist}], "href": f"https://open.spotify.com/track/{sid}",
            "popularity": pop}


def test_catalog_hit_needs_no_api(monkeypatch):
    fake_api(monkeypatch, [], fail=True)                     # API를 부르면 실패하게 → 안 불러야 통과
    res = tl.lookup_track("Someone Like You", "adele")       # 대소문자 무시
    assert res["status"] == "catalog" and res["track"]["artists"] == "Adele"


def test_falls_back_to_reccobeats_and_recommends(monkeypatch):
    fake_api(monkeypatch, [track("Zzq Test Song (feat. X)", "Zzq Artist", "sid1")])
    out = tl.similar_to_example("Zzq Test Song", "Zzq Artist", n=5)
    assert out["lookup"]["status"] == "reccobeats"
    assert out["lookup"]["track"]["source"] == "reccobeats" and out["lookup"]["track"]["cluster_name"]
    assert len(out["tracks"]) == 5 and out["tracks"]["distance"].is_monotonic_increasing


def test_not_found_and_error_give_message_and_empty_result(monkeypatch):
    fake_api(monkeypatch, [track("Other", "Someone", "x")])
    out = tl.similar_to_example("Zzq No Such Song", "Nobody")
    assert out["lookup"]["status"] == "not_found" and "찾을 수 없어요" in out["lookup"]["message"]
    assert out["tracks"].empty
    fake_api(monkeypatch, [], fail=True)
    assert tl.lookup_track("Zzq No Such Song", "Nobody")["status"] == "error"


def test_same_title_different_artists_is_ambiguous(monkeypatch):
    fake_api(monkeypatch, [track("Zzq Dup", "A1", "s1", 80), track("Zzq Dup", "A2", "s2", 60)])
    res = tl.lookup_track("Zzq Dup")
    assert res["status"] == "ambiguous" and [c["artists"] for c in res["candidates"]] == ["A1", "A2"]
