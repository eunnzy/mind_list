"""YouTube 영상 파일 캐시 테스트 (services/youtube.py).

찾은 영상의 ID 를 .cache/youtube_videos.json 에 적어 두면, 서버를 다시 켜도 같은 곡은
YouTube 를 다시 검색하지 않는다 (하루 할당량 절약). 이 파일은 그 저장 · 정리 규칙을 확인한다.

- 실제 YouTube 는 부르지 않는다: requests.get 을 가짜로 바꾼다.
- 캐시 파일은 테스트마다 임시 폴더(tmp_path)에 만든다. 내 PC 의 진짜 캐시를 건드리지 않기 위해서다.

실행: .venv\\Scripts\\python -m pytest tests/test_youtube_cache.py -q
"""
from __future__ import annotations

import json
import time

import pytest

from services import youtube as yt


class FakeResponse:
    """requests.Response 대신 쓰는 가짜 응답."""

    def __init__(self, status=200, body=None):
        self.status_code = status
        self._body = body or {}
        self.text = str(self._body)

    @property
    def ok(self):
        return 200 <= self.status_code < 400

    def json(self):
        return self._body


QUOTA_403 = FakeResponse(403, {"error": {"errors": [{"reason": "quotaExceeded"}]}})


def found(url, params):
    """검색하면 '제목_v' 영상이 나오고, 재생 가능 확인도 통과하는 정상 응답."""
    if url == yt.SEARCH_API:
        vid = params["q"].split()[-1] + "_v"
        return FakeResponse(200, {"items": [{"id": {"videoId": vid}, "snippet": {"title": "제목"}}]})
    return FakeResponse(200, {"items": [{"id": v, "status": {"privacyStatus": "public", "embeddable": True},
                                         "contentDetails": {}} for v in params["id"].split(",")]})


@pytest.fixture
def youtube(monkeypatch, tmp_path):
    """가짜 YouTube + 임시 캐시 파일. handler(url, params) 로 응답을 정하고, 보낸 요청을 calls 에 남긴다."""
    monkeypatch.setattr(yt, "YOUTUBE_API_KEY", "dummy")
    monkeypatch.setattr(yt, "_quota_blocked_until", 0.0)
    monkeypatch.setattr(yt, "CACHE_PATH", tmp_path / "youtube_videos.json")
    yt.find_video.cache_clear()

    class Fake:
        handler = staticmethod(found)
        calls: list = []

    def fake_get(url, params=None, **_):
        Fake.calls.append((url, params))
        return Fake.handler(url, params)

    monkeypatch.setattr(yt.requests, "get", fake_get)
    yield Fake
    yt.find_video.cache_clear()


def saved_file() -> dict:
    return json.loads(yt.CACHE_PATH.read_text(encoding="utf-8"))


def days_later(monkeypatch, days):
    """지금부터 days 일 뒤인 것처럼 시계를 돌린다."""
    later = time.time() + days * 86400
    monkeypatch.setattr(yt.time, "time", lambda: later)


def test_found_video_is_saved_to_file(youtube):
    """찾은 영상은 파일에 적혀서, 서버를 다시 켠 것처럼 메모리 캐시를 비워도 검색하지 않는다."""
    assert yt.find_video("Song", "Artist").video_id == "Song_v"
    n = len(youtube.calls)                                           # 검색 + 재생 가능 확인

    yt.find_video.cache_clear()                                      # 서버 재시작 흉내
    assert yt.find_video("Song", "Artist").video_id == "Song_v"      # 파일에서 그대로 복원
    assert len(youtube.calls) == n                                   # API 를 다시 부르지 않음
    assert set(saved_file()["artist song"]) == {"video_id", "saved_at"}   # 영상 ID 와 저장 시각만


def test_not_found_and_failures_are_not_saved_to_file(youtube):
    """'영상 없음'과 쿼터 초과는 파일에 적지 않는다 → 나중에 다시 찾을 수 있다."""
    youtube.handler = lambda url, params: FakeResponse(200, {"items": []})
    assert yt.find_video("Song", "Artist") is None
    youtube.handler = lambda url, params: QUOTA_403
    with pytest.raises(yt.YouTubeQuotaError):
        yt.find_video("Other", "Artist")
    assert not yt.CACHE_PATH.exists()


def test_old_cache_entry_is_searched_again(youtube, monkeypatch):
    """CACHE_DAYS 가 지난 기록은 영상이 지워졌을 수 있어 다시 검색한다."""
    yt.find_video("Song", "Artist")
    yt.find_video.cache_clear()
    days_later(monkeypatch, yt.CACHE_DAYS + 1)
    n = len(youtube.calls)
    yt.find_video("Song", "Artist")
    assert len(youtube.calls) > n                                    # 다시 검색


def test_old_entries_are_deleted_from_file(youtube, monkeypatch):
    """다시 찾지 않은 곡이라도 CACHE_DAYS 가 지나면 파일에서 지워진다 (YouTube 30일 규칙)."""
    yt.find_video("Old", "Artist")                                   # 오래될 기록
    yt.find_video.cache_clear()
    days_later(monkeypatch, yt.CACHE_DAYS + 1)
    yt.find_video("New", "Artist")                                   # 다른 곡을 찾으면
    assert list(saved_file()) == ["artist new"]                      # 오래된 곡 기록은 사라짐


def test_old_format_entries_keep_only_video_id(youtube):
    """예전 형식(제목·채널·썸네일까지 저장)의 기록은 읽을 때 영상 ID 와 저장 시각만 남긴다."""
    old = {"artist song": {"video_id": "Song_v", "title": "제목", "channel": "채널",
                           "thumbnail": None, "saved_at": time.time()}}
    yt.CACHE_PATH.write_text(json.dumps(old), encoding="utf-8")
    assert yt.find_video("Song", "Artist").video_id == "Song_v"
    assert youtube.calls == []                                       # 파일에서 꺼냄 (검색 안 함)
    assert set(saved_file()["artist song"]) == {"video_id", "saved_at"}   # 제목·채널은 지워짐


def test_broken_cache_file_is_ignored(youtube):
    """캐시 파일이 깨져 있어도 오류 없이 검색하고, 파일을 새로 쓴다."""
    yt.CACHE_PATH.write_text("{깨진 json", encoding="utf-8")
    assert yt.find_video("Song", "Artist").video_id == "Song_v"
    assert "artist song" in saved_file()
