"""유사곡 추천의 음악권 가산점 (recommendation/tools.find_similar_tracks, docs/MUSIC_REGION.md)."""
import pandas as pd
import pytest

from machine_learning.data import CATALOG_PATH
from machine_learning.train import NN_PATH

pytestmark = pytest.mark.skipif(not (CATALOG_PATH.exists() and NN_PATH.exists()),
                                reason="python -m machine_learning.train 먼저 실행")

from machine_learning.music_region import regions_of  # noqa: E402
from recommendation import tools  # noqa: E402


def same_region_count(result):
    return int((regions_of(pd.DataFrame(result["tracks"])) == result["query"]["region"]).sum())


@pytest.mark.parametrize("track, artist, region", [
    ("Blueming", "IU", "korean"),
    ("Despacito", "Luis Fonsi", "latin"),
])
def test_bonus_brings_same_region_tracks(track, artist, region):
    off = tools.find_similar_tracks(track, artist, n=10, region_bonus=0)
    on = tools.find_similar_tracks(track, artist, n=10)
    assert on["query"]["region"] == region and on["query"]["region_name"]
    assert same_region_count(on) > same_region_count(off)
    assert on["count"] == off["count"] == 10


def test_bonus_zero_keeps_nearest_order():
    """가산점 0이면 기존처럼 가까운 순 (similarity가 줄어드는 순서)."""
    sims = [t["similarity"] for t in tools.find_similar_tracks("Blueming", "IU", n=10, region_bonus=0)["tracks"]]
    assert sims == sorted(sims, reverse=True)


def test_similarity_values_unchanged_by_bonus():
    """가산점은 순서만 바꾸고 결과의 similarity 값은 실제 거리 그대로다."""
    on = tools.find_similar_tracks("Blueming", "IU", n=10)
    assert all(0 < t["similarity"] <= 1 for t in on["tracks"])
    assert "_score" not in on["tracks"][0]


def test_reccobeats_seed_uses_artist_region(monkeypatch):
    """카탈로그에 없는 곡(장르 없음)도 같은 가수의 카탈로그 곡으로 음악권을 정해 가산점을 준다."""
    import machine_learning.track_lookup as tl

    seed = tools._load_resources()[0].query("artists == 'IU'").iloc[0].to_dict()
    fake = {**seed, "track_id": "zzq_new", "track_name": "Zzq New Song", "genres": [], "source": "reccobeats"}
    monkeypatch.setattr(tl, "lookup_track", lambda *a, **k: {"status": "reccobeats", "track": fake, "message": ""})

    res = tools.find_similar_tracks("Zzq New Song", "IU", n=10)
    assert res["query"]["source"] == "reccobeats" and res["query"]["region"] == "korean"
    assert same_region_count(res) > same_region_count(tools.find_similar_tracks("Zzq New Song", "IU", n=10, region_bonus=0))


def test_unknown_region_behaves_like_before(monkeypatch):
    """음악권을 정할 수 없는 곡(카탈로그에 없는 신인)은 가산점 없이 기존과 같다."""
    import machine_learning.track_lookup as tl

    seed = tools._load_resources()[0].iloc[0].to_dict()
    fake = {**seed, "track_id": "zzq", "track_name": "Zzq Song", "artists": "Zzq Nobody", "genres": [], "source": "reccobeats"}
    monkeypatch.setattr(tl, "lookup_track", lambda *a, **k: {"status": "reccobeats", "track": fake, "message": ""})

    on, off = tools.find_similar_tracks("Zzq Song", n=10), tools.find_similar_tracks("Zzq Song", n=10, region_bonus=0)
    assert on["query"]["region"] is None and on["query"]["region_name"] == "알 수 없음"
    assert [t["track_id"] for t in on["tracks"]] == [t["track_id"] for t in off["tracks"]]
