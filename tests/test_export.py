"""Spotify 내보내기 · YouTube 재생목록 에러 처리 테스트.

- 실제 Spotify / YouTube 는 부르지 않는다. requests 를 가짜로 바꿔 429 · 403 같은 응답을 재현한다.
- time.sleep 도 가짜로 바꿔 재시도할 때 실제로 기다리지 않는다.
- 할당량·쿼터 차단 상태는 모듈 변수라 테스트마다 0 으로 되돌린다.

실행: .venv\\Scripts\\python -m pytest tests/test_export.py -q
"""
from __future__ import annotations

import time

import pytest

from services import spotify_export as sx
from services import youtube as yt


class FakeResponse:
    """requests.Response 대신 쓰는 가짜 응답."""

    def __init__(self, status=200, body=None, headers=None, text=""):
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.text = text or (str(body) if body is not None else "")

    @property
    def ok(self):
        return 200 <= self.status_code < 400

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


TOKEN = {"access_token": "t", "refresh_token": "r", "expires_at": time.time() + 3600}
QUOTA_429 = {"error": {"status": 429, "message": "quota", "reason": "QUOTA_EXCEEDED"}}


# ── Spotify ────────────────────────────────────────

@pytest.fixture
def spotify(monkeypatch):
    """가짜 Spotify: responses 를 차례로 돌려주고, 보낸 요청과 sleep 기록을 남긴다."""
    monkeypatch.setattr(sx, "_quota_blocked_until", 0.0)
    calls, sleeps, queue = [], [], []

    def fake_request(method, url, **kw):
        calls.append((method, url.replace(sx.API_URL, "")))
        return queue.pop(0)

    monkeypatch.setattr(sx.requests, "request", fake_request)
    monkeypatch.setattr(sx.time, "sleep", lambda s: sleeps.append(s))

    class Fake:
        def respond(self, *responses):
            queue.extend(responses)
            return self

    fake = Fake()
    fake.calls, fake.sleeps, fake.queue = calls, sleeps, queue
    return fake


def created(pid="pl1"):
    return FakeResponse(201, {"id": pid, "external_urls": {"spotify": f"https://open.spotify.com/playlist/{pid}"}})


def test_create_playlist_success(spotify):
    spotify.respond(created(), FakeResponse(201, {}))
    res = sx.create_playlist(TOKEN, "이름", ["a", "b"])
    assert res == {"id": "pl1", "url": "https://open.spotify.com/playlist/pl1"}
    assert spotify.calls == [("POST", "/me/playlists"), ("POST", "/playlists/pl1/items")]


def test_tracks_are_added_100_at_a_time(spotify):
    spotify.respond(created(), FakeResponse(201, {}), FakeResponse(201, {}))
    sx.create_playlist(TOKEN, "이름", [f"t{i}" for i in range(150)])
    assert [c for c in spotify.calls if c[1].endswith("/items")] == [("POST", "/playlists/pl1/items")] * 2


def test_items_endpoint_fallback_to_tracks(spotify):
    spotify.respond(created(), FakeResponse(404, text="not found"), FakeResponse(201, {}))
    sx.create_playlist(TOKEN, "이름", ["a"])
    assert spotify.calls[-1] == ("POST", "/playlists/pl1/tracks")


@pytest.mark.parametrize("body", [
    QUOTA_429,                                        # reason 이 error 안에
    {"reason": "QUOTA_EXCEEDED"},                     # reason 이 맨 위에
])
def test_quota_exceeded_blocks_without_retry(spotify, body):
    spotify.respond(FakeResponse(429, body, {"Retry-After": "120"}))
    with pytest.raises(sx.SpotifyExportError) as e:
        sx.create_playlist(TOKEN, "이름", ["a"])
    assert str(e.value) == sx.QUOTA_MESSAGE
    assert len(spotify.calls) == 1 and spotify.sleeps == []     # 재시도·대기 없음
    assert 100 < sx.quota_remaining() <= 120                    # Retry-After 만큼 막힘


def test_quota_without_retry_after_blocks_one_hour(spotify):
    spotify.respond(FakeResponse(429, QUOTA_429))
    with pytest.raises(sx.SpotifyExportError):
        sx.create_playlist(TOKEN, "이름", ["a"])
    assert sx.QUOTA_BLOCK_DEFAULT - 5 < sx.quota_remaining() <= sx.QUOTA_BLOCK_DEFAULT


def test_while_quota_blocked_no_request_is_sent(spotify, monkeypatch):
    monkeypatch.setattr(sx, "_quota_blocked_until", time.time() + 600)
    with pytest.raises(sx.SpotifyExportError) as e:
        sx.create_playlist(TOKEN, "이름", ["a"])
    assert str(e.value) == sx.QUOTA_MESSAGE
    assert spotify.calls == []


def test_rate_limit_waits_and_retries(spotify):
    spotify.respond(FakeResponse(429, {"error": {"status": 429}}, {"Retry-After": "2"}),
                    created(), FakeResponse(201, {}))
    res = sx.create_playlist(TOKEN, "이름", ["a"])
    assert res["id"] == "pl1"
    assert spotify.sleeps == [2]
    assert sx.quota_remaining() == 0                             # 속도 한도는 할당량 차단이 아님


def test_rate_limit_too_long_gives_up_immediately(spotify):
    spotify.respond(FakeResponse(429, None, {"Retry-After": "30"}))  # MAX_WAIT(10초)보다 김
    with pytest.raises(sx.SpotifyExportError, match="약 30초"):
        sx.create_playlist(TOKEN, "이름", ["a"])
    assert spotify.sleeps == []


def test_rate_limit_gives_up_after_max_retries(spotify):
    spotify.respond(*[FakeResponse(429, None, {"Retry-After": "1"})] * (sx.MAX_RETRIES + 1))
    with pytest.raises(sx.SpotifyExportError, match="요청 한도"):
        sx.create_playlist(TOKEN, "이름", ["a"])
    assert len(spotify.calls) == sx.MAX_RETRIES + 1
    assert spotify.sleeps == [1] * sx.MAX_RETRIES


def test_403_explains_user_management(spotify):
    spotify.respond(FakeResponse(403, text="forbidden"))
    with pytest.raises(sx.SpotifyExportError, match="User Management"):
        sx.create_playlist(TOKEN, "이름", ["a"])


def test_403_premium_required(spotify):
    """앱 주인 계정에 Premium 이 없을 때: 계정 등록이 아니라 Premium 안내 + Spotify 원문."""
    text = "Active premium subscription required for the owner of the app."
    spotify.respond(FakeResponse(403, text=text))
    with pytest.raises(sx.SpotifyExportError) as e:
        sx.create_playlist(TOKEN, "이름", ["a"])
    msg = str(e.value)
    assert "Premium 구독이 필요해요" in msg and "User Management" not in msg
    assert msg.split("  \n") == ["플레이리스트 생성 실패 (403)", msg.split("  \n")[1], text]   # 3줄


# ── Spotify 버튼: 로그인은 같은 탭, 앱에서 열기는 새 탭 ───────────────

def login_button_page():
    """로그인 전 상태의 [Spotify 로그인 후 플레이리스트 만들기] 버튼만 그린다."""
    import pandas as pd
    from views import export
    export._spotify_create("이름", pd.DataFrame({"track_id": ["a"]}))


def open_in_app_page():
    """플레이리스트를 이미 만든 상태(①)의 Spotify 탭을 그린다 → [Spotify 앱에서 열기]."""
    import pandas as pd
    import streamlit as st
    from views import export
    tracks = pd.DataFrame({"track_id": ["a"]})
    st.session_state.spotify_export = {"id": "pl1", "url": "https://open.spotify.com/playlist/pl1",
                                       "sig": export._signature(tracks)}
    export._spotify_tab(tracks, "이름")


def _anchor_html(page) -> str:
    """페이지를 실행하고 Spotify 초록 버튼(<a class="spotify-btn">)이 든 마크다운을 돌려준다."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(page, default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    found = [m.value for m in at.markdown if "spotify-btn" in m.value and "<a " in m.value]
    assert len(found) == 1, found
    return found[0]


def test_login_button_opens_in_same_tab(monkeypatch):
    """st.link_button 은 항상 새 탭이라 로그인 후 Mind List 탭이 2개가 된다 → 같은 탭(_self) 링크여야 한다."""
    monkeypatch.setattr(sx, "_quota_blocked_until", 0.0)
    monkeypatch.setattr(sx, "SPOTIFY_CLIENT_ID", "cid")
    monkeypatch.setattr(sx, "SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8501/")
    html = _anchor_html(login_button_page)
    assert 'target="_self"' in html and "_blank" not in html
    assert 'href="https://accounts.spotify.com/authorize?' in html


def test_open_in_app_button_opens_new_tab():
    """Spotify 로 넘어가도 Mind List 는 남아 있어야 한다 → 새 탭(_blank) + noopener."""
    html = _anchor_html(open_in_app_page)
    assert 'target="_blank"' in html and 'rel="noopener noreferrer"' in html
    assert 'href="https://open.spotify.com/playlist/pl1"' in html


def test_ensure_fresh(monkeypatch):
    fresh = {"access_token": "t", "refresh_token": "r", "expires_at": time.time() + 3600}
    assert sx.ensure_fresh(fresh) is fresh                       # 아직 남았으면 그대로

    with pytest.raises(sx.SpotifyExportError, match="다시 로그인"):
        sx.ensure_fresh({"access_token": "t", "expires_at": 0})  # 만료 + refresh_token 없음

    monkeypatch.setattr(sx.requests, "post",
                        lambda *a, **k: FakeResponse(200, {"access_token": "new", "expires_in": 3600}))
    new = sx.ensure_fresh({"access_token": "t", "refresh_token": "r", "expires_at": 0})
    assert new["access_token"] == "new" and new["refresh_token"] == "r"   # 빠진 refresh_token 은 유지


def test_is_configured(monkeypatch):
    for name in ("SPOTIFY_CLIENT_ID", "SPOTIFY_CLIENT_SECRET", "SPOTIFY_REDIRECT_URI"):
        monkeypatch.setattr(sx, name, "x")
    assert sx.is_configured()
    monkeypatch.setattr(sx, "SPOTIFY_CLIENT_SECRET", "")
    assert not sx.is_configured()


# ── YouTube ────────────────────────────────────────

def search_result(*video_ids):
    return {"items": [{"id": {"videoId": v}, "snippet": {"title": f"{v} &amp; 제목", "channelTitle": "채널",
                                                       "thumbnails": {}}} for v in video_ids]}


def video_status(vid, *, public=True, embeddable=True, age=False, blocked=(), allowed=None):
    cd = {}
    if age:
        cd["contentRating"] = {"ytRating": "ytAgeRestricted"}
    region = {}
    if blocked:
        region["blocked"] = list(blocked)
    if allowed is not None:
        region["allowed"] = list(allowed)
    if region:
        cd["regionRestriction"] = region
    return {"id": vid, "status": {"privacyStatus": "public" if public else "private", "embeddable": embeddable},
            "contentDetails": cd}


QUOTA_403 = FakeResponse(403, {"error": {"errors": [{"reason": "quotaExceeded"}]}})


@pytest.fixture
def youtube(monkeypatch, tmp_path):
    """가짜 YouTube: handler(url, params) 로 응답을 정한다. 캐시·쿼터 차단은 매번 초기화.

    파일 캐시는 임시 폴더로 돌린다 (내 PC 의 진짜 .cache 를 읽거나 덮어쓰지 않게). 캐시 테스트: test_youtube_cache.py
    """
    monkeypatch.setattr(yt, "YOUTUBE_API_KEY", "dummy")
    monkeypatch.setattr(yt, "_quota_blocked_until", 0.0)
    monkeypatch.setattr(yt, "CACHE_PATH", tmp_path / "youtube_videos.json")
    yt.find_video.cache_clear()
    calls = []

    class Fake:
        handler = None

    def fake_get(url, params=None, **_):
        calls.append((url, params))
        return Fake.handler(url, params)

    monkeypatch.setattr(yt.requests, "get", fake_get)
    Fake.calls = calls
    yield Fake
    yt.find_video.cache_clear()


def ok_handler(url, params):
    if url == yt.SEARCH_API:
        return FakeResponse(200, search_result(params["q"].split()[-1] + "_v"))
    ids = params["id"].split(",")
    return FakeResponse(200, {"items": [video_status(v) for v in ids]})


def test_find_video_success(youtube):
    youtube.handler = ok_handler
    v = yt.find_video("Song", "Artist;Other")
    assert v == yt.YouTubeVideo("Song_v")                            # 영상 ID 만 (제목·채널은 받아 두지 않음)
    assert youtube.calls[0][1]["q"] == "Artist Song"                 # 대표 아티스트 + 제목


def test_quota_exceeded_blocks_and_falls_back_to_search(youtube):
    youtube.handler = lambda url, params: QUOTA_403
    with pytest.raises(yt.YouTubeQuotaError):
        yt.find_video("Song", "Artist")
    assert yt.quota_blocked()

    n = len(youtube.calls)
    links = yt.playback_links("Other", "Artist", resolve=True)       # 막힌 동안
    assert len(youtube.calls) == n                                   # API 를 부르지 않고
    assert not links["resolved"] and "results?search_query=" in links["watch_url"]   # 검색 링크로


def test_quota_error_is_not_cached(youtube, monkeypatch):
    youtube.handler = lambda url, params: QUOTA_403
    with pytest.raises(yt.YouTubeQuotaError):
        yt.find_video("Song", "Artist")

    monkeypatch.setattr(yt, "_quota_blocked_until", 0.0)            # 쿼터가 풀렸다고 치면
    youtube.handler = ok_handler
    assert yt.find_video("Song", "Artist").video_id == "Song_v"      # 다시 찾는다 (실패를 기억하지 않음)


def test_not_found_is_cached(youtube):
    youtube.handler = lambda url, params: FakeResponse(200, {"items": []})
    assert yt.find_video("Song", "Artist") is None
    assert yt.find_video("Song", "Artist") is None
    assert len(youtube.calls) == 1                                   # '영상 없음'은 기억해 쿼터 절약


def test_unplayable_videos_are_skipped(youtube):
    statuses = {"age": dict(age=True), "kr": dict(blocked=["KR"]), "us": dict(allowed=["US"]),
                "noembed": dict(embeddable=False), "good": {}}

    def handler(url, params):
        if url == yt.SEARCH_API:
            return FakeResponse(200, search_result(*statuses))
        return FakeResponse(200, {"items": [video_status(v, **statuses[v]) for v in params["id"].split(",")]})

    youtube.handler = handler
    assert yt.find_video("Song", "Artist").video_id == "good"


def test_resolve_playlist_partial_quota(youtube):
    def handler(url, params):
        if url == yt.SEARCH_API and params["q"].endswith("B"):
            return QUOTA_403                                         # 두 번째 곡에서 쿼터 초과
        return ok_handler(url, params)

    youtube.handler = handler
    pl = yt.resolve_playlist([("A", "X")], max_workers=1)
    assert pl.video_ids == ("A_v",) and not pl.quota_exceeded

    pl = yt.resolve_playlist([("A", "X"), ("B", "X")], max_workers=1)
    assert pl.video_ids == ("A_v",)                                  # 찾은 곡까지는 재생
    assert pl.missing == ("B",) and pl.quota_exceeded                # 못 찾은 곡 + 쿼터 안내
    assert pl.embed_url == "https://www.youtube.com/embed/A_v?playlist=A_v"   # 첫 곡도 playlist 에 포함


def test_without_key_no_api_call(monkeypatch):
    monkeypatch.setattr(yt, "YOUTUBE_API_KEY", "")
    monkeypatch.setattr(yt.requests, "get", lambda *a, **k: pytest.fail("API 를 부르면 안 됨"))
    yt.find_video.cache_clear()
    assert yt.resolve_playlist([("A", "X")]) is None
    assert yt.find_video("A", "X") is None
    assert not yt.playback_links("A", "X", resolve=True)["resolved"]
    yt.find_video.cache_clear()
