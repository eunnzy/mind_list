"""Spotify 로그인(OAuth) 복귀 처리 테스트 (views/export.py).

로그인하러 간 탭과 돌아온 탭은 서로 다른 세션이다. 그래서 로그인 전에 상태를 서버 메모리(_pending_store)에
맡기고, 돌아오면 주소의 ?state= 로 찾아 복원한다. 이 흐름을 Streamlit AppTest 로 재현한다.

- 실제 Spotify 는 부르지 않는다: exchange_code(토큰 교환) · create_playlist 를 가짜로 바꾼다.
- 보관함(_pending_store)은 서버 전체에서 공유되므로 테스트마다 비운다.

실행: .venv\\Scripts\\python -m pytest tests/test_oauth.py -q
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from services import spotify_export
from views import export

STATE = "state-123"
TRACKS = pd.DataFrame({"track_id": ["a", "b", "c"]})


def callback_page(state, pending):
    """로그인 전 세션이 맡겨 둔 상태(pending)를 보관함에 넣고, 앱 맨 앞처럼 복귀 처리를 한다."""
    import streamlit as st
    from views import export

    if pending is not None and "seeded" not in st.session_state:
        export._pending_store()[state] = pending
        st.session_state["seeded"] = True
    export.handle_oauth_callback()


def remember_page(old_state):
    """로그인 링크를 그릴 때처럼 _remember_for_login 을 두 번 부른다."""
    import time

    import streamlit as st
    from views import export

    store = export._pending_store()
    store[old_state] = {"ts": time.time() - 16 * 60, "name": "old", "snapshot": {}}   # 15분 넘은 항목
    st.session_state.messages = [{"role": "user", "content": "hi"}]
    st.session_state.length = 7
    st.session_state.unrelated = "맡기지 않음"
    st.session_state.first = export._remember_for_login("이름1")
    st.session_state.second = export._remember_for_login("이름2")


def make_pending(**snapshot):
    snap = {"messages": [{"role": "user", "content": "잔잔한 노래"}],
            "playlist": SimpleNamespace(tracks=TRACKS), "liked": {"a"}}
    snap.update(snapshot)
    return {"ts": time.time(), "name": "내 플레이리스트", "snapshot": snap}


@pytest.fixture
def spotify(monkeypatch):
    """가짜 토큰 교환 · 플레이리스트 생성. 호출 기록을 남긴다."""
    export._pending_store.clear()
    calls = {"exchange": [], "create": []}

    def fake_exchange(code):
        calls["exchange"].append(code)
        return {"access_token": "tok", "refresh_token": "ref", "expires_at": time.time() + 3600}

    def fake_create(token, name, track_ids, description="", public=False):
        calls["create"].append((name, list(track_ids)))
        return {"id": "pl1", "url": "https://open.spotify.com/playlist/pl1"}

    monkeypatch.setattr(spotify_export, "exchange_code", fake_exchange)
    monkeypatch.setattr(spotify_export, "create_playlist", fake_create)
    yield calls
    export._pending_store.clear()


def run_callback(pending, **query):
    at = AppTest.from_function(callback_page, args=(STATE, pending), default_timeout=30)
    at.query_params.update(query)
    at.run()
    assert not at.exception, at.exception
    return at


def test_callback_restores_state_and_creates_playlist(spotify):
    at = run_callback(make_pending(), code="abc", state=STATE)

    S = at.session_state
    assert S["messages"] == [{"role": "user", "content": "잔잔한 노래"}]   # 맡긴 대화 복원
    assert S["liked"] == {"a"}
    assert spotify["exchange"] == ["abc"]
    assert spotify["create"] == [("내 플레이리스트", ["a", "b", "c"])]
    assert S["spotify_export"]["id"] == "pl1"
    assert S["spotify_export"]["sig"] == ("a", "b", "c")               # 곡 목록 서명
    assert "export_error" not in S
    assert STATE not in export._pending_store()                        # 꺼내면서 지움


def test_refresh_after_callback_does_not_create_twice(spotify):
    at = run_callback(make_pending(), code="abc", state=STATE)
    at.run()                                                           # 같은 화면 다시 실행 (새로고침)
    assert not at.exception, at.exception
    assert len(spotify["create"]) == 1


def test_expired_state_shows_message(spotify):
    at = run_callback(None, code="abc", state=STATE)                   # 15분 지남 · 서버 재시작 → 보관 내용 없음
    assert at.session_state["export_error"] == "로그인 정보가 만료됐어요. 내보내기를 다시 눌러 주세요."
    assert spotify["exchange"] == [] and spotify["create"] == []


def test_cancelled_login(spotify):
    at = run_callback(make_pending(), error="access_denied", state=STATE)
    assert "취소" in at.session_state["export_error"]
    assert at.session_state["messages"][0]["content"] == "잔잔한 노래"   # 취소해도 대화는 복원
    assert spotify["exchange"] == [] and spotify["create"] == []


def test_token_exchange_failure(spotify, monkeypatch):
    def fail(code):
        raise spotify_export.SpotifyExportError("Spotify 로그인 실패 (400)")

    monkeypatch.setattr(spotify_export, "exchange_code", fail)
    at = run_callback(make_pending(), code="bad", state=STATE)
    assert at.session_state["export_error"] == "Spotify 로그인 실패 (400)"
    assert spotify["create"] == []


def test_normal_visit_does_nothing(spotify):
    at = run_callback(make_pending())                                  # 주소에 code · state 없음
    assert "export_error" not in at.session_state
    assert spotify["exchange"] == []
    assert STATE in export._pending_store()                            # 맡긴 상태도 그대로


def test_remember_for_login(spotify):
    at = AppTest.from_function(remember_page, args=("old-state",), default_timeout=30)
    at.run()
    assert not at.exception, at.exception

    S = at.session_state
    assert S["first"] == S["second"]                                   # 세션당 state 하나를 재사용
    store = export._pending_store()
    assert "old-state" not in store                                    # 15분 넘은 항목은 정리
    saved = store[S["first"]]
    assert saved["name"] == "이름2"                                    # 마지막(최신) 상태로 덮어씀
    assert saved["snapshot"]["messages"] == [{"role": "user", "content": "hi"}]
    assert saved["snapshot"]["length"] == 7
    assert "unrelated" not in saved["snapshot"]                        # 정해진 키만 맡김
