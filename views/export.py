"""플레이리스트 전체 재생 · 내보내기: Spotify 탭 / YouTube 탭.

Spotify 로그인(OAuth)은 브라우저가 Spotify 를 거쳐 앱으로 '돌아오는' 방식이라
돌아온 탭은 새 Streamlit 세션이다. 그래서 로그인 전에 현재 대화·플레이리스트를
서버 메모리에 state 키로 맡겨 두고, 돌아오면 복원한 뒤 플레이리스트를 만든다.

[화면 구성] render_playback() 하나가 아래를 모두 그린다.
    ▶ 전체 재생
    [ 🟢 Spotify ] [ 🔴 YouTube ]   ← 탭
    ── 🟢 Spotify 탭 ───────────────────────────────────────────
      전체를 이어 들으려면 내 Spotify 계정에 플레이리스트를 만들어야 한다
      플레이리스트 이름 → [로그인 후 만들기] → 만든 뒤 전체 재생 플레이어
      📋 로그인 없이: 링크 복사 → 데스크톱 앱에 붙여넣기 (접는 영역)
    ── 🔴 YouTube 탭 (YOUTUBE_API_KEY 필요) ─────────────────────
      [YouTube 재생목록 만들기] → 전체 이어 재생 플레이어 + YouTube에서 전체 재생 링크
      곡 목록: 각 곡을 누르면 그 곡의 YouTube 영상으로 이동

[Spotify 로그인(OAuth) 흐름]
    1. 사용자가 [Spotify 로그인 후 만들기] 링크를 누른다.
       → 누르기 전에 _remember_for_login() 이 현재 세션 상태를 서버 메모리에 맡겨 두고,
         그 '보관함 번호'(state)를 로그인 주소에 붙여 둔다.
    2. 같은 탭에서 Spotify 로그인 · 동의.
    3. Spotify 가 앱 주소로 돌려보낸다: http://127.0.0.1:8501/?code=…&state=…
       → 같은 탭이어도 페이지를 새로 불러온 '새 세션'이라 session_state 가 비어 있다.
    4. app.py 맨 앞에서 handle_oauth_callback() 이 주소의 state 로 보관함을 찾아 상태를 복원하고,
       code 를 토큰으로 바꾼 뒤 Spotify 플레이리스트를 만든다.
"""
from __future__ import annotations

import html
import os
import secrets   # 추측할 수 없는 무작위 문자열(state) 생성용
import time

import logging

import pandas as pd
import streamlit as st

from services import spotify, spotify_export, youtube

# 내보내기 오류는 화면에 한 번만 보이고 사라지므로, streamlit 을 실행한 터미널에도 남긴다
log = logging.getLogger(__name__)
if not log.handlers:   # Streamlit 은 자기 로거만 설정하므로, 이 로거에도 시각·수준이 찍히는 출력을 붙인다
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s", "%H:%M:%S"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)
    log.propagate = False   # 다른 곳에서 루트 로거를 설정해도 두 번 찍히지 않게

# 로그인하러 갈 때 맡겨 둘 세션 상태 키들 (돌아오면 이 값들로 화면을 복원한다)
SNAPSHOT_KEYS = ["messages", "response_id", "playlist", "profile", "liked", "disliked", "length"]
PENDING_TTL = 15 * 60   # 맡겨 둔 상태의 보관 시간: 15분 (그 안에 로그인하고 돌아와야 한다)

# 브랜드 색 (Spotify 로고의 초록 · YouTube 로고의 빨강)
SPOTIFY_GREEN = "#1ED760"
SPOTIFY_GREEN_HOVER = "#1AA34A"   # 마우스를 올렸을 때 조금 어둡게
YOUTUBE_RED = "#FF0000"


# 키가 없을 때 꺼지는 기능 (사용자 화면에는 안내하지 않고 터미널 로그로만 알린다)
_KEY_FEATURES = {
    "SPOTIFY_CLIENT_ID": "Spotify 플레이리스트 만들기 · 앨범 정보",
    "SPOTIFY_CLIENT_SECRET": "Spotify 플레이리스트 만들기 · 앨범 정보",
    "SPOTIFY_REDIRECT_URI": "Spotify 플레이리스트 만들기",
    "YOUTUBE_API_KEY": "YouTube 재생목록 · 곡별 영상 바로가기",
}


@st.cache_resource
def log_missing_keys() -> None:
    """서버가 켜질 때 한 번, 비어 있는 키와 꺼지는 기능을 터미널에 경고로 남긴다 (app.py 에서 호출).

    .env 에는 값이 있는데 못 읽은 경우(터미널에 같은 이름의 빈 환경변수가 있으면
    load_dotenv 가 .env 값을 무시한다)도 따로 알려 준다.
    """
    from dotenv import dotenv_values
    from config import ROOT

    in_file = dotenv_values(ROOT / ".env")
    for key, feature in _KEY_FEATURES.items():
        if os.getenv(key):
            continue
        if in_file.get(key):
            log.warning("%s: .env 에는 값이 있지만 터미널 환경변수가 덮어써서 읽지 못했어요 → %s 기능 꺼짐. "
                        "새 터미널에서 다시 실행하세요.", key, feature)
        else:
            log.warning("%s: .env 에 값이 없어요 → %s 기능 꺼짐", key, feature)


@st.cache_resource
def _pending_store() -> dict[str, dict]:
    """state → {'ts', 'snapshot', 'name'} (프로세스 전체에서 공유)."""
    # cache_resource 로 만든 dict 는 서버가 켜져 있는 동안 모든 세션이 같은 객체를 본다.
    # → 로그인 전 세션이 넣어 둔 것을, 로그인 후 '새 세션'이 꺼내 쓸 수 있다.
    # (서버를 재시작하면 비워진다)
    return {}


def _signature(tracks: pd.DataFrame) -> tuple[str, ...]:
    """곡 목록의 '서명' = track_id 순서 그대로의 튜플. 곡이 하나라도 바뀌면 달라진다."""
    return tuple(tracks["track_id"])


def _remember_for_login(name: str) -> str:
    """로그인하러 가기 전에 현재 세션 상태를 보관함에 맡기고, 보관함 번호(state)를 돌려준다."""
    S = st.session_state
    store = _pending_store()
    now = time.time()
    # 15분 넘게 찾아가지 않은 오래된 보관 항목은 지운다 (메모리 정리)
    for k in [k for k, v in store.items() if now - v["ts"] > PENDING_TTL]:
        store.pop(k, None)
    # 세션당 state 하나를 만들어 재사용한다. secrets 로 만들어 다른 사람이 추측할 수 없다.
    state = S.setdefault("oauth_state", secrets.token_urlsafe(16))
    # 이 함수는 화면이 그려질 때마다 불리므로, 보관 내용도 항상 '가장 최신 상태'로 덮어써진다.
    store[state] = {"ts": now, "name": name,
                    "snapshot": {k: S[k] for k in SNAPSHOT_KEYS if k in S}}
    return state


def _create_spotify(name: str, tracks: pd.DataFrame) -> None:
    """로그인 토큰으로 사용자 Spotify 계정에 플레이리스트를 만든다. 결과/오류는 session_state 에 남긴다."""
    S = st.session_state
    try:
        # 토큰은 1시간이면 만료 → 필요하면 refresh_token 으로 새로 받는다
        S.spotify_token = spotify_export.ensure_fresh(S.spotify_token)
        desc = "Mind List 가 기분 흐름에 맞춰 만든 플레이리스트"
        res = spotify_export.create_playlist(S.spotify_token, name, list(tracks["track_id"]), desc)
        S.spotify_export = {**res, "sig": _signature(tracks)}   # {"id", "url", "sig"}
    except spotify_export.SpotifyExportError as e:
        log.warning("Spotify 플레이리스트 만들기 실패 (%d곡): %s", len(tracks), e)
        # 오류는 바로 그리지 않고 저장해 두었다가 render_playback 에서 빨간 상자로 보여 준다
        S.export_error = str(e)


def handle_oauth_callback() -> None:
    """앱 맨 앞에서 호출. Spotify 로그인에서 돌아온 경우 상태 복원 + 플레이리스트 생성."""
    # st.query_params: 주소창의 ?key=value 부분을 dict 처럼 읽는다
    qp = st.query_params
    # 로그인에서 돌아온 게 아니면(평소 접속) 아무것도 하지 않는다
    if "state" not in qp or ("code" not in qp and "error" not in qp):
        return
    S = st.session_state
    # 보관함에서 꺼내면서 지운다(pop) → 같은 주소로 새로고침해도 두 번 처리되지 않는다
    pending = _pending_store().pop(qp["state"], None)
    code, error = qp.get("code"), qp.get("error")
    st.query_params.clear()   # 주소창에서 ?code=… 를 지운다 (깔끔하게 + 재처리 방지)

    if pending:
        # 맡겨 둔 대화·플레이리스트를 이 새 세션에 그대로 복원
        for k, v in pending["snapshot"].items():
            S[k] = v
        S.oauth_state = None
    if error:                 # 사용자가 Spotify 동의 화면에서 '취소'한 경우 등
        log.info("Spotify 로그인 취소: %s", error)
        S.export_error = f"Spotify 로그인이 취소됐어요 ({error})."
        return
    if not pending:           # 15분이 지났거나 서버가 재시작돼 보관 내용이 없는 경우
        log.warning("Spotify 로그인 후 맡겨 둔 상태를 찾지 못함 (15분 초과 또는 서버 재시작)")
        S.export_error = "로그인 정보가 만료됐어요. 내보내기를 다시 눌러 주세요."
        return
    try:
        # code(일회용 인증 코드) → access_token(실제 API 호출용 열쇠)으로 교환
        S.spotify_token = spotify_export.exchange_code(code)
    except spotify_export.SpotifyExportError as e:
        log.warning("Spotify 로그인 토큰 교환 실패: %s", e)
        S.export_error = str(e)
        return
    if S.get("playlist") is not None:
        _create_spotify(pending["name"], S.playlist.tracks)


def _spotify_tab(tracks: pd.DataFrame, default_name: str) -> None:
    """🟢 Spotify 탭. 상황에 따라 네 가지 중 하나를 보여 준다.

    15곡을 이어 들으려면 먼저 내 Spotify 계정에 플레이리스트를 만들어야 한다.
    """
    S = st.session_state
    done = S.get("spotify_export")
    if done and done["sig"] == _signature(tracks):
        # ① 지금 곡 목록으로 이미 만들었음 → 전체 재생 플레이어 + 열기 링크
        st.success("내 Spotify 계정에 만든 플레이리스트예요. 아래 플레이어에서 들을 수 있어요.")
        st.iframe(spotify_export.playlist_embed_url(done["id"]), height=380)
        _spotify_button("Spotify 앱에서 열기", done["url"], same_tab=False)
        _copy_links_expander(tracks)
        return

    if not spotify_export.is_configured():
        # ② Spotify 키가 없음 → 만들기 기능은 숨기고, 링크 복사 방법만 펼쳐서 보여 준다
        #    (이유는 사용자 화면이 아니라 터미널 로그로: log_missing_keys)
        _copy_links_expander(tracks, expanded=True)
        return

    st.caption("내 Spotify 계정에 플레이리스트를 추가해서 들어 보세요.")
    # key 가 있으므로 사용자가 고친 이름은 rerun 후에도 유지된다
    name = st.text_input("플레이리스트 이름", value=default_name, key="export_name")
    _spotify_create(name, tracks)
    _copy_links_expander(tracks)


def _spotify_create(name: str, tracks: pd.DataFrame) -> None:
    """Spotify 플레이리스트를 만드는 버튼 (할당량 소진 / 로그인됨 / 로그인 전). 키가 없으면 호출되지 않는다."""
    S = st.session_state
    if left := spotify_export.quota_remaining():
        # ⑤ 할당량 소진으로 막힌 동안 → 눌러도 실패하므로 버튼을 막고 대체 방법을 안내 (모든 사용자 공통)
        st.warning(f"{spotify_export.QUOTA_MESSAGE}  \n(약 {max(left // 60, 1)}분 뒤에 다시 만들 수 있어요)")
        st.button("Spotify 플레이리스트 만들기", width="stretch", disabled=True, key="spotify_create_blocked")
    elif S.get("spotify_token"):
        # ③ 이 탭에서 이미 로그인함 → 버튼 한 번으로 바로 생성
        # st.button 은 색을 정할 수 없어서, key 로 생기는 .st-key-spotify_create 에 CSS 로 Spotify 초록을 입힌다
        st.html(
            "<style>"
            f".st-key-spotify_create button{{background:{SPOTIFY_GREEN};border-color:{SPOTIFY_GREEN};color:#000;}}"
            f".st-key-spotify_create button:hover,.st-key-spotify_create button:active"
            f"{{background:{SPOTIFY_GREEN_HOVER};border-color:{SPOTIFY_GREEN_HOVER};color:#000;}}"
            "</style>"
        )
        if st.button("Spotify 플레이리스트 만들기", width="stretch", type="primary", key="spotify_create"):
            with st.spinner("Spotify 에 만드는 중..."):
                _create_spotify(name, tracks)
            st.rerun()   # 결과(①)를 바로 보여 주기 위해 다시 실행
    else:
        # ④ 아직 로그인 안 함 → 로그인 링크 (같은 탭에서 Spotify 로그인 후 이 탭으로 돌아온다)
        url = spotify_export.authorize_url(_remember_for_login(name))
        _spotify_button("Spotify 로그인 후 플레이리스트 만들기", url, same_tab=True)


def _spotify_button(label: str, url: str, same_tab: bool) -> None:
    """Spotify 초록 링크 버튼.

    st.link_button 은 색을 정할 수 없고 항상 새 탭으로 열린다. 그래서 HTML 링크를 버튼처럼 꾸민다.
    - same_tab=True : 로그인처럼 현재 탭에서 이동 (새 탭이면 로그인 후 Mind List 탭이 2개가 된다)
    - same_tab=False: Spotify 앱·웹처럼 Mind List 를 그대로 두고 새 탭으로 연다
    target 을 직접 준 링크는 Streamlit 이 그 값을 그대로 쓴다.
    """
    target = 'target="_self"' if same_tab else 'target="_blank" rel="noopener noreferrer"'
    st.markdown(
        "<style>"
        ".spotify-btn{display:flex;align-items:center;justify-content:center;width:100%;"
        "min-height:2.5rem;padding:0.25rem 0.75rem;border-radius:0.5rem;box-sizing:border-box;"
        "margin-bottom:1rem;"   # 마크다운 요소는 아래 여백이 거의 없어서, 다음 요소와 붙어 보이지 않게 띄운다
        f"background:{SPOTIFY_GREEN};border:1px solid {SPOTIFY_GREEN};color:#000 !important;"
        "text-decoration:none !important;font-weight:400;line-height:1.6;}"
        f".spotify-btn:hover{{background:{SPOTIFY_GREEN_HOVER};border-color:{SPOTIFY_GREEN_HOVER};}}"
        "</style>"
        f'<a class="spotify-btn" href="{html.escape(url, quote=True)}" {target}>'
        f"{html.escape(label)}</a>",
        unsafe_allow_html=True,
    )


def _copy_links_expander(tracks: pd.DataFrame, expanded: bool = False) -> None:
    """Spotify API 연동 없이, 곡 링크를 데스크톱 앱 플레이리스트에 붙여넣는 방법 (접는 영역)."""
    # 플레이리스트를 만들 수 없을 때(키 없음 · 할당량 소진)는 이 대체 방법을 펼쳐서 보여 준다
    with st.expander("📋 로그인 없이: 곡 링크 복사 → Spotify 데스크톱 앱에 붙여넣기",
                     expanded=expanded or spotify_export.quota_remaining() > 0):
        st.caption(
            "⚠️ 웹 플레이어(open.spotify.com)에서는 안 되고, **데스크톱 앱**에서만 돼요.  \n"
            "1. 아래 상자 오른쪽 위 📋 아이콘으로 전체 복사  \n"
            "2. 데스크톱 앱에서 플레이리스트를 열고, 빈 목록에서 **Ctrl+V**"
        )
        # st.code 상자에는 오른쪽 위에 복사 버튼이 자동으로 붙는다. 한 줄에 곡 링크 하나.
        st.code("\n".join(spotify.track_url(t) for t in tracks["track_id"]),
                language=None, wrap_lines=True, height=160)


def _youtube_track_list(tracks: pd.DataFrame, resolve: bool) -> None:
    """곡 목록. 각 곡을 누르면 그 곡의 YouTube 영상(키가 없으면 검색 결과)이 새 탭에 열린다.

    resolve=True 여도 '재생목록 만들기'에서 이미 찾은 영상은 캐시돼 있어 쿼터를 다시 쓰지 않는다.
    """
    lines = []
    for r in tracks.itertuples():
        links = youtube.playback_links(r.track_name, r.artists, resolve=resolve)
        mark = "▶" if links["resolved"] else "🔎"     # ▶ = 영상으로 바로, 🔎 = 검색 결과로
        artist = r.artists.split(";")[0]
        lines.append(f"{int(r.position)}. {mark} [{r.track_name} — {artist}]({links['watch_url']})")
    st.markdown("  \n".join(lines))


def _youtube_tab(tracks: pd.DataFrame) -> None:
    """🔴 YouTube 탭: 전체 이어 재생 플레이어 + 곡별 YouTube 영상 링크."""
    S = st.session_state
    if not youtube.is_api_enabled():
        # 키가 없으면 영상 ID 를 찾을 수 없다 → 곡별 '검색 결과' 링크만
        # (이유는 사용자 화면이 아니라 터미널 로그로: log_missing_keys)
        _youtube_track_list(tracks, resolve=False)
        return

    done = S.get("youtube_export")
    if done and done["sig"] == _signature(tracks):
        # 이미 만든 재생목록이 지금 곡 목록과 같으면: 전체 재생 플레이어 + 곡별 영상 링크
        pl: youtube.YouTubePlaylist = done["playlist"]
        st.iframe(pl.embed_url, height=320)
        st.link_button("YouTube에서 전체 재생", pl.watch_url, width="stretch")
        if pl.quota_exceeded:
            # 일부 곡을 찾는 도중 쿼터가 바닥남 → 못 찾은 곡은 검색 결과(🔎)로 열린다
            st.warning(youtube.QUOTA_MESSAGE)
        if pl.missing:
            st.caption("영상을 못 찾은 곡: " + ", ".join(pl.missing))
        _youtube_track_list(tracks, resolve=True)
        return

    # (참고) 곡당 쿼터 100 → 하루 약 6번. 사용자 화면에는 보여 주지 않는다.
    st.caption("플레이리스트를 YouTube에서 들어 보세요.")
    if st.button("YouTube 재생목록 만들기", width="stretch", type="primary"):
        # 곡마다 YouTube 검색 → 하루 한도가 있으므로 버튼을 눌렀을 때만 실행
        with st.spinner("YouTube에서 곡을 찾는 중..."):
            pl = youtube.resolve_playlist(list(zip(tracks["track_name"], tracks["artists"])))
        if pl and pl.video_ids:
            S.youtube_export = {"playlist": pl, "sig": _signature(tracks)}
            st.rerun()   # 위의 '결과 보여 주기' 분기로 다시 그리기
        # 한 곡도 못 찾음 → 빈 재생목록은 저장하지 않는다 (embed_url 이 첫 영상을 쓰므로 오류가 난다)
        if pl and pl.quota_exceeded:
            log.warning("YouTube 쿼터 초과로 재생목록을 만들지 못함 (%d곡)", len(tracks))
            st.warning(youtube.QUOTA_MESSAGE)
        else:
            log.warning("YouTube 영상을 한 곡도 찾지 못함 (%d곡) — YOUTUBE_API_KEY 가 유효한지 확인", len(tracks))
            st.warning("YouTube 영상을 찾지 못했어요. 아래 곡을 누르면 검색 결과가 열려요.")
        _youtube_track_list(tracks, resolve=False)   # 쿼터를 더 쓰지 않고 곡별 검색 결과 링크만


def render_playback(tracks: pd.DataFrame, default_name: str) -> None:
    """▶ 전체 재생 영역 (app.py 오른쪽 플레이리스트 영역에서 호출). Spotify / YouTube 탭으로 나뉜다."""
    S = st.session_state
    st.markdown("##### ▶ 전체 재생")
    # 할당량 소진 오류는 Spotify 탭의 안내 상자(⑤)가 같은 내용을 보여 주므로 빨간 상자는 생략한다
    if S.get("export_error"):
        if not (S.export_error == spotify_export.QUOTA_MESSAGE and spotify_export.quota_remaining()):
            st.error(S.export_error)
        S.export_error = None   # 한 번 보여 주고(또는 생략하고) 지운다 (계속 남아 있지 않게)
    # 탭 이름 앞 동그라미: 이모지(🟢🔴)는 색을 바꿀 수 없어서 CSS 로 브랜드 색 원을 그린다
    st.html(
        "<style>"
        ".st-key-playback_tabs [data-testid='stTab'] p::before{content:'';display:inline-block;"
        "width:0.75em;height:0.75em;border-radius:50%;margin-right:0.4em;vertical-align:-0.05em;}"
        f".st-key-playback_tabs [data-testid='stTab']:nth-child(1) p::before{{background:{SPOTIFY_GREEN};}}"
        f".st-key-playback_tabs [data-testid='stTab']:nth-child(2) p::before{{background:{YOUTUBE_RED};}}"
        "</style>"
    )
    with st.container(key="playback_tabs"):
        # st.tabs: 탭 이름 목록을 주면 탭마다 그릴 영역(with 블록)을 돌려준다
        tab_spotify, tab_youtube = st.tabs(["Spotify", "YouTube"])
        with tab_spotify:
            _spotify_tab(tracks, default_name)
        with tab_youtube:
            _youtube_tab(tracks)
