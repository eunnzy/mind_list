"""특정 곡 요청(request_track): 카탈로그에 있는 곡인지는 source가 아니라 lookup status로 판단한다.

ReccoBeats로 보강한 곡(예: NewJeans - Super Shy)은 카탈로그 안에 있어도 source가 "reccobeats"라서,
source == "dataset"으로 판단하면 '데이터에 없어요'로 잘못 안내하던 문제를 막는다.
"""
import pytest

from machine_learning.data import CATALOG_PATH

pytestmark = pytest.mark.skipif(not CATALOG_PATH.exists(), reason="catalog.csv 없음 (python -m machine_learning.train)")

import machine_learning.track_lookup as tl  # noqa: E402
from agent.tools import request_track  # noqa: E402


def test_catalog_extra_track_is_in_catalog():
    """보강 곡: 카탈로그에 있고 source는 reccobeats → in_catalog True."""
    res = request_track("Super Shy", "NewJeans")
    assert res["tracks"], res
    assert res["tracks"][0]["source"] == "reccobeats"   # source만 보면 '없는 곡'처럼 보이는 경우
    assert res["in_catalog"] is True


def test_dataset_track_is_in_catalog():
    """원본 데이터셋 곡 → in_catalog True."""
    res = request_track("Someone Like You", "Adele")
    assert res["tracks"] and res["in_catalog"] is True


def test_live_reccobeats_track_is_not_in_catalog(monkeypatch):
    """카탈로그에 없어 ReccoBeats 실시간 조회로만 찾은 곡 → in_catalog False (네트워크 없이 가짜 조회)."""
    real = tl.lookup_track

    def fake(title, artist=None):
        res = real("Super Shy", "NewJeans")       # 특성값이 있는 곡 정보를 빌려 쓴다
        track = {**res["track"], "track_id": "live_only_id", "track_name": title, "artists": artist or ""}
        return {**res, "status": "reccobeats", "track": track, "candidates": [track]}

    monkeypatch.setattr(tl, "lookup_track", fake)
    res = request_track("Viva La Vida", "Coldplay")
    assert res["tracks"] and res["in_catalog"] is False


def test_not_found_track(monkeypatch):
    """못 찾은 곡 → 곡 없음, in_catalog False, 안내 문구는 unresolved에 담김."""
    monkeypatch.setattr(tl, "lookup_track",
                        lambda title, artist=None: {"status": "not_found", "message": "곡을 찾을 수 없어요",
                                                    "track": None, "candidates": []})
    res = request_track("없는곡zzqx", "없는가수zzqx")
    assert not res["tracks"] and res["in_catalog"] is False
    assert res["unresolved"][0]["status"] == "not_found"
