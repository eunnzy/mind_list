"""카탈로그에 없는 예시 곡 → lookup_track(ReccoBeats) 연결 확인. 실제 API는 부르지 않는다."""
import pytest

from machine_learning.data import CATALOG_PATH
from machine_learning.train import NN_PATH

pytestmark = pytest.mark.skipif(
    not (CATALOG_PATH.exists() and NN_PATH.exists()),
    reason="python -m machine_learning.train 먼저 실행",
)

import machine_learning.track_lookup as tl  # noqa: E402
from recommendation.tools import find_similar_tracks  # noqa: E402

FEATS = dict(danceability=.7, energy=.8, valence=.6, acousticness=.1, instrumentalness=0.0,
             speechiness=.05, tempo=120.0, loudness=-5.0)


def fake_lookup(monkeypatch, status, track=None, candidates=()):
    def lookup(title, artist=None):
        return {"status": status, "message": tl.MESSAGES[status].format(title=title),
                "track": track, "candidates": list(candidates)}
    monkeypatch.setattr(tl, "lookup_track", lookup)


def test_catalog_hit_does_not_call_lookup(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("카탈로그에 있으면 lookup_track을 부르면 안 됨")
    monkeypatch.setattr(tl, "lookup_track", boom)
    out = find_similar_tracks("Someone Like You", "Adele", n=3)
    assert out["found"] and out["query"]["source"] == "dataset"


def test_missing_track_uses_reccobeats_features(monkeypatch):
    track = {"track_id": "zzq1", "track_name": "Zzq Song", "artists": "Zzq Artist",
             "cluster_name": "밝고 신나는 댄스", "source": "reccobeats", **FEATS}
    fake_lookup(monkeypatch, "reccobeats", track)
    out = find_similar_tracks("Zzq Song", "Zzq Artist", n=5)
    assert out["found"] and out["query"]["source"] == "reccobeats"
    assert out["query"]["track_name"] == "Zzq Song"
    assert out["count"] == 5
    assert all(t["track_id"] != "zzq1" for t in out["tracks"])


def test_not_found_and_ambiguous_return_lookup_message(monkeypatch):
    fake_lookup(monkeypatch, "not_found")
    out = find_similar_tracks("Zzq Nothing", "Nobody")
    assert not out["found"] and out["status"] == "not_found"
    assert "찾을 수 없어요" in out["message"] and out["tracks"] == []

    fake_lookup(monkeypatch, "ambiguous", {"track_name": "Zzq"},
                [{"track_name": "Zzq", "artists": "A1"}, {"track_name": "Zzq", "artists": "A2"}])
    out = find_similar_tracks("Zzq")
    assert out["status"] == "ambiguous" and [c["artists"] for c in out["candidates"]] == ["A1", "A2"]
