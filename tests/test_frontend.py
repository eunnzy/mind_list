"""프론트(Streamlit 화면) 테스트.

- AI 에이전트(run_agent)는 가짜로 바꾼다 → OpenAI 를 부르지 않는다.
- 앨범 사진 조회(track_meta)도 가짜로 바꾼다 → Spotify 를 부르지 않는다.
- 추천 엔진·화면 코드는 실제 것을 쓴다. 화면은 Streamlit AppTest 로 app.py 를 그대로 실행한다.
- datasets/processed/catalog.csv 가 없으면(= machine_learning.train 을 안 돌림) 건너뛴다.

실행: .venv\\Scripts\\python -m pytest tests/test_frontend.py -q
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")

# agent.config 는 키가 없으면 import 때 멈춘다. 실제 키를 먼저 읽고, 없을 때만 가짜 값으로 채운다 (호출은 안 함)
load_dotenv(ROOT / ".env")
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("OPENAI_MODEL", "gpt-4.1-mini")

pytestmark = pytest.mark.skipif(
    not (ROOT / "datasets" / "processed" / "catalog.csv").exists(),
    reason="catalog.csv 없음: python -m machine_learning.train 먼저 실행",
)

import agent.service as service  # noqa: E402
from agent.profile_builder import RecommendationProfile  # noqa: E402
from services import spotify_export, youtube  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402
from views import components  # noqa: E402


# ── 도우미 ─────────────────────────────────────────

def make_reply(text="응답", tools=(), artifacts=None, profile=None):
    """가짜 에이전트 답변 (run_agent 가 돌려주는 (turn, ctx) 모양)."""
    turn = service.AgentTurn(text=text, response_id="resp_test",
                             artifacts=artifacts or {}, tool_calls=list(tools))
    ctx = service.AgentContext(profile=profile, liked=set(), disliked=set())
    return turn, ctx


@pytest.fixture(scope="module")
def playlist_reply():
    """실제 추천 엔진으로 만든 '일반 추천' 답변 (모듈에서 한 번만 계산)."""
    from agent.tools import recommend_playlist

    profile = RecommendationProfile(
        levels={"energy": "high", "danceability": "high"}, length=6,
        target_mood="신나는 분위기", situation="운동", flow="down", by="energy",
    )
    result = recommend_playlist(profile)
    reasons = [{"track_id": t["track_id"], "why": "테스트 이유"} for t in result["tracks"]]
    return profile, result, reasons


@pytest.fixture
def run_app(monkeypatch, tmp_path):
    """replies(가짜 답변 목록)를 차례로 돌려주는 에이전트로 app.py 를 실행한다."""
    # YouTube 파일 캐시는 임시 폴더로 (내 PC 의 진짜 .cache 를 읽거나 덮어쓰지 않게)
    monkeypatch.setattr(youtube, "CACHE_PATH", tmp_path / "youtube_videos.json")

    def _run(replies, keys: dict | None = None):
        it = iter(replies)
        monkeypatch.setattr(service, "run_agent", lambda text, **_: next(it))
        monkeypatch.setattr(components, "track_meta", lambda ids: {})
        for name, value in (keys or {}).items():
            module = youtube if name == "YOUTUBE_API_KEY" else spotify_export
            monkeypatch.setattr(module, name, value)
        at = AppTest.from_file(APP, default_timeout=120)
        at.run()
        assert not at.exception, at.exception
        return at

    return _run


def send(at, text="테스트 입력"):
    at.chat_input[0].set_value(text).run()
    assert not at.exception, at.exception
    return at


def last_reply_text(at) -> str:
    return at.chat_message[-1].markdown[0].value


def all_texts(at) -> list[str]:
    return ([m.value for m in at.markdown] + [c.value for c in at.caption]
            + [w.value for w in at.warning] + [e.label for e in at.expander])


# ── AI 답변이 JSON 으로 와도 요약 문장만 (readable_reply) ───────────

@pytest.mark.parametrize("text, expected", [
    ('{"analysis": {"track_name": "X", "features": {"energy": "중간"}, "summary": "요약 문장이에요."}}',
     "요약 문장이에요."),
    ('{ "summary": "추천 요약이에요.", "details": {"a": 1} }', "추천 요약이에요."),
    ('{ "message": "곡을 찾지 못했어요." }', "곡을 찾지 못했어요."),
    ("공부할 때 듣기 좋은 음악을 골라봤어요.", "공부할 때 듣기 좋은 음악을 골라봤어요."),
    ('{ "summary": "끝이 안 닫힘', '{ "summary": "끝이 안 닫힘'),   # 깨진 JSON 은 원래대로
])
def test_json_reply_shows_summary_only(run_app, text, expected):
    at = send(run_app([make_reply(text=text)]))
    assert last_reply_text(at) == expected


# ── 말풍선 아래 도구 표시 ────────────────────────────

def test_tool_labels_in_korean(run_app):
    at = send(run_app([make_reply(tools=["recommend_playlist"])]))
    assert "🎵 플레이리스트 추천" in [c.value for c in at.caption]


def test_unknown_tool_is_hidden(run_app):
    at = send(run_app([make_reply(tools=["new_tool"])]))
    captions = [c.value for c in at.caption]
    assert not any("new_tool" in c or "🛠" in c for c in captions)


# ── 곡 분석 카드 ─────────────────────────────────────

ANALYSIS = {
    "found": True,
    "track": {"track_id": "7HrE6HtYNBbGqp5GmHbFV0", "track_name": "Test Song", "artists": "IU",
              "album_name": "Test Album", "genres": ["k-pop"], "popularity": 50, "explicit": False},
    "cluster_name": "잔잔한 어쿠스틱",
    "features": {f: {"value": 0.5, "percentile": 0.5, "level": "mid"} for f in [
        "danceability", "energy", "valence", "acousticness",
        "instrumentalness", "speechiness", "tempo", "loudness"]},
    "highlights": ["어쿠스틱 악기 중심의 사운드"],
    "summary": "테스트 요약",
}


def test_listen_opens_only_selected_player(run_app, playlist_reply, monkeypatch):
    """곡 카드 [Spotify] [YouTube]: 고른 쪽만 열리고, YouTube 검색은 YouTube 를 골랐을 때만 한다."""
    calls = []
    real = youtube.playback_links
    monkeypatch.setattr(youtube, "playback_links", lambda *a, **k: calls.append(a) or real(*a, **{**k, "resolve": False}))
    # 아래 '전체 재생' 영역의 YouTube 탭은 곡별 검색 링크를 미리 만든다(쿼터 사용 없음).
    # 이 테스트는 곡 카드의 듣기 버튼만 보므로 그 영역의 호출은 세지 않는다.
    from views import export as export_ui
    monkeypatch.setattr(export_ui, "_youtube_track_list", lambda *a, **k: None)
    profile, result, reasons = playlist_reply
    at = send(run_app([make_reply(profile=profile, artifacts={"playlist": result, "track_reasons": reasons})]))
    tid = at.session_state["playlist"].tracks["track_id"].iloc[0]
    links = lambda: [b.label for b in at.get("link_button") if "YouTube" in b.proto.label]  # noqa: E731

    assert at.button_group(key=f"play_{tid}").value is None      # 기본: 닫힘
    assert not links() and calls == []

    at.button_group(key=f"play_{tid}").set_value("Spotify").run()
    assert not at.exception, at.exception
    assert not links() and calls == []                              # Spotify 만 → YouTube 검색 안 함

    at.button_group(key=f"play_{tid}").set_value("YouTube").run()
    assert not at.exception, at.exception
    assert len(calls) == 1 and links()                              # 고른 곡 하나만 검색 · YouTube 링크 표시


def test_track_card_tags_in_percent(run_app, playlist_reply):
    """곡 카드 태그: 분위기 뱃지 뒤에는 · 없이, 에너지·밝기는 그래프와 같은 % 단위."""
    profile, result, reasons = playlist_reply
    at = send(run_app([make_reply(profile=profile, artifacts={"playlist": result, "track_reasons": reasons})]))
    first = at.session_state["playlist"].tracks.iloc[0]
    expected = (f":blue-badge[{first['mood_name']}] "
                f"에너지 {first['energy'] * 100:.0f}% · 밝기 {first['valence'] * 100:.0f}%")
    assert expected in [c.value for c in at.caption]


def test_analysis_card_listen(run_app, monkeypatch):
    """곡 분석 카드에도 [Spotify에서 듣기] [YouTube에서 듣기]가 있고, 고른 쪽만 열린다."""
    calls = []
    monkeypatch.setattr(youtube, "playback_links",
                        lambda *a, **k: calls.append(a) or {"resolved": False, "watch_url": "https://y",
                                                            "music_url": "https://m"})
    at = send(run_app([make_reply(tools=["analyze_track"], artifacts={"track_analysis": ANALYSIS})]))
    group = next(g for g in at.button_group if str(g.key).startswith("analysis_play_"))
    assert group.value is None and calls == []                      # 기본: 닫힘

    group.set_value("Spotify").run()
    assert not at.exception, at.exception                           # Spotify 플레이어가 에러 없이 열림
    assert calls == []                                              # Spotify 만 → YouTube 검색 안 함

    next(g for g in at.button_group if str(g.key).startswith("analysis_play_")).set_value("YouTube").run()
    assert not at.exception, at.exception
    assert calls == [("Test Song", "IU")]                           # 분석한 곡으로 검색


def test_track_analysis_card(run_app):
    at = send(run_app([make_reply(tools=["analyze_track"], artifacts={"track_analysis": ANALYSIS})]))
    assert "🎧 Test Song 분석" in [e.label for e in at.expander]
    assert len(at.get("progress")) == 8                 # 특성 8개 막대
    captions = [c.value for c in at.caption]
    assert "랩 비중" in captions                        # speechiness 이름
    assert "전체 곡과 비교하면" not in captions
    assert len(at.json) == 0                            # JSON 을 그대로 보여 주지 않음


def test_track_analysis_not_found(run_app):
    missing = {"found": False, "message": "'없는곡' 곡을 카탈로그에서 찾지 못했습니다"}
    at = send(run_app([make_reply(tools=["analyze_track"], artifacts={"track_analysis": missing})]))
    assert any("'없는곡' 곡은 아직 분석할 수 없어요" in c.value for c in at.caption)


# ── 추천 조건 편집기 ───────────────────────────────────

def test_profile_editor_rerecommend(run_app, playlist_reply):
    profile, result, reasons = playlist_reply
    at = send(run_app([make_reply(tools=["recommend_playlist"], profile=profile,
                                  artifacts={"playlist": result, "track_reasons": reasons})]),
              "런닝할 때 들을 노래")

    assert "🎛 추천 조건 변경하기" in [e.label for e in at.expander]
    sliders = {s.label: s.value for s in at.select_slider}
    assert sliders["에너지"] == "high" and sliders["밝기"] == "any"   # AI 지정값 / 미지정 = 상관없음

    next(s for s in at.select_slider if s.label == "에너지").set_value("low")
    next(s for s in at.selectbox if s.label == "재생 흐름").set_value("up")
    next(s for s in at.slider if s.label == "곡 수").set_value(10)
    next(b for b in at.button if "다시 추천" in b.label).click().run()
    assert not at.exception, at.exception

    new_profile = at.session_state["profile"]
    assert new_profile.levels["energy"] == "low"
    assert new_profile.flow == "up" and new_profile.length == 10
    assert [t.value for t in at.toast] == ["변경한 조건으로 10곡을 다시 골랐어요."]   # 알림 한 번
    assert "toast" not in at.session_state                                         # 띄운 뒤 지움
    playlist = at.session_state["playlist"]
    assert len(playlist.tracks) == 10
    assert (playlist.tracks["why"] == "").all()        # 곡이 바뀌어 AI 추천 이유는 비움

    # 한 번 더 다시 추천해도 제목 뒤 표시는 한 번만
    next(b for b in at.button if "다시 추천" in b.label).click().run()
    assert at.session_state["playlist"].title == "런닝할 때 들을 노래 (직접 수정)"


def test_similar_tracks_hide_editor(run_app, playlist_reply):
    profile, result, reasons = playlist_reply
    at = send(run_app([make_reply(tools=["find_similar_tracks"], profile=profile,
                                  artifacts={"similar_tracks": result, "track_reasons": reasons})]))
    assert at.session_state["playlist"].source == "similar"
    assert "🎛 추천 조건 변경하기" not in [e.label for e in at.expander]


# ── 전체 재생: 키가 없을 때는 안내 없이 숨김 ─────────────────

NO_KEYS = {"SPOTIFY_CLIENT_ID": "", "SPOTIFY_CLIENT_SECRET": "", "SPOTIFY_REDIRECT_URI": "",
           "YOUTUBE_API_KEY": ""}
DUMMY_KEYS = {"SPOTIFY_CLIENT_ID": "dummy", "SPOTIFY_CLIENT_SECRET": "dummy",
              "SPOTIFY_REDIRECT_URI": "http://127.0.0.1:8501/", "YOUTUBE_API_KEY": "dummy"}


def test_playback_without_keys(run_app, playlist_reply):
    profile, result, reasons = playlist_reply
    at = send(run_app([make_reply(profile=profile, artifacts={"playlist": result, "track_reasons": reasons})],
                      keys=NO_KEYS))
    texts = all_texts(at)
    assert not any(".env" in t for t in texts)                       # 개발자용 안내 없음
    assert "플레이리스트 이름" not in [t.label for t in at.text_input]   # 만들기 기능 숨김
    assert not any("YouTube" in b.label for b in at.button)
    copy = [e for e in at.expander if "링크 복사" in e.label]
    assert copy and copy[0].proto.expanded                            # 대신 링크 복사를 펼쳐서


def test_playback_with_keys(run_app, playlist_reply):
    profile, result, reasons = playlist_reply
    at = send(run_app([make_reply(profile=profile, artifacts={"playlist": result, "track_reasons": reasons})],
                      keys=DUMMY_KEYS))
    assert "플레이리스트 이름" in [t.label for t in at.text_input]
    assert any(b.label == "YouTube 재생목록 만들기" for b in at.button)


# ── 기분 흐름 그래프: y축 0~100% ───────────────────────

def test_flow_chart_percent(monkeypatch):
    captured = {}
    monkeypatch.setattr(components.st, "altair_chart", lambda chart, **_: captured.setdefault("chart", chart))
    tracks = pd.DataFrame([
        {"position": 1, "track_name": "A", "primary_artist": "x", "energy": 0.73, "valence": 0.4,
         "target_energy": 0.7, "target_valence": float("nan")},
        {"position": 2, "track_name": "B", "primary_artist": "y", "energy": 0.5, "valence": 0.61,
         "target_energy": 0.6, "target_valence": 0.5},
    ])
    components.render_flow_chart(tracks)

    chart = captured["chart"]
    y = chart.to_dict()["layer"][0]["encoding"]["y"]
    assert y["scale"]["domain"] == [0, 100]
    assert "%" in y["axis"]["labelExpr"]

    # 두 그래프를 겹치면(layer) Altair 가 공통 데이터를 바깥으로 옮긴다
    data = chart.data if isinstance(chart.data, pd.DataFrame) else chart.layer[0].data
    assert data.loc[data["구분"] == "에너지", "퍼센트"].tolist() == ["73%", "50%"]
    assert data.loc[data["구분"] == "목표 밝기", "퍼센트"].tolist() == ["-", "50%"]   # 값 없음 → "-"


# ── 👍👎 · 칩 · 대화 초기화 ──────────────────────────

def test_feedback_buttons_toggle(run_app, playlist_reply):
    profile, result, reasons = playlist_reply
    at = send(run_app([make_reply(profile=profile, artifacts={"playlist": result, "track_reasons": reasons})]))
    tid = at.session_state["playlist"].tracks["track_id"].iloc[0]

    def click(kind):
        at.button(key=f"{kind}_{tid}").click().run()
        assert not at.exception, at.exception

    click("like")
    assert tid in at.session_state["liked"]
    click("dis")                                                       # 👍 → 👎 로 바꾸면
    assert tid in at.session_state["disliked"] and tid not in at.session_state["liked"]
    click("dis")                                                       # 다시 누르면 취소
    assert tid not in at.session_state["disliked"]


def test_chip_sentence_goes_to_chat(run_app):
    """칩을 누르면 queue_prompt 가 pending 에 문장을 넣고, 다음 실행에서 채팅처럼 처리된다."""
    at = run_app([make_reply(text="추천했어요")])
    chip_sentence = components.CHIPS["🏃 운동"]
    at.session_state["pending"] = chip_sentence
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["messages"][0] == {"role": "user", "content": chip_sentence}
    assert last_reply_text(at) == "추천했어요"
    assert at.session_state["pending"] is None


def test_reset_conversation(run_app, playlist_reply):
    profile, result, reasons = playlist_reply
    at = send(run_app([make_reply(profile=profile, artifacts={"playlist": result, "track_reasons": reasons})]))
    at.session_state["liked"] = {"x"}
    next(b for b in at.button if "대화 초기화" in b.label).click().run()
    assert not at.exception, at.exception
    S = at.session_state
    assert S["messages"] == [] and S["playlist"] is None and S["profile"] is None
    assert S["liked"] == set() and S["response_id"] is None


# ── 빠진 API 키는 화면 대신 터미널 경고로 ────────────────────

def test_log_missing_keys(monkeypatch):
    import dotenv
    from views import export

    warnings = []
    monkeypatch.setattr(export.log, "warning", lambda msg, *args: warnings.append(msg % args))
    monkeypatch.setattr(dotenv, "dotenv_values",
                        lambda *a, **k: {"YOUTUBE_API_KEY": "in-file", "SPOTIFY_CLIENT_ID": None})
    monkeypatch.setenv("SPOTIFY_CLIENT_SECRET", "set")
    monkeypatch.setenv("SPOTIFY_REDIRECT_URI", "set")
    monkeypatch.setenv("YOUTUBE_API_KEY", "")                          # .env 에 있는데 빈 환경변수가 덮어씀
    monkeypatch.delenv("SPOTIFY_CLIENT_ID", raising=False)             # .env 에도 없음

    export.log_missing_keys.clear()
    export.log_missing_keys()
    export.log_missing_keys.clear()

    assert len(warnings) == 2
    assert any(w.startswith("SPOTIFY_CLIENT_ID: .env 에 값이 없어요") for w in warnings)
    assert any(w.startswith("YOUTUBE_API_KEY:") and "새 터미널" in w for w in warnings)


# ── 상황 칩: 누르면 항상 추천으로 가도록 요청 문장 ────────────────

def test_chips_ask_for_music():
    assert len(components.CHIPS) == 6
    for label, sentence in components.CHIPS.items():
        assert sentence.endswith("추천해 줘"), label
