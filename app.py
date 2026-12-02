
"""Mind List — ABCD 실제 연동 테스트 버전."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Mind List",
    page_icon="🎧",
    layout="wide",
)

from config import DEFAULT_PLAYLIST_LENGTH, ROOT
from views import components as ui
from views import export as export_ui

# 실제 C파트 AI Agent
from agent.service import run_agent
from agent.profile_builder import RecommendationProfile

# 실제 A파트 데이터 및 모델 정보
from machine_learning.data import load_catalog
from machine_learning.features import load_feature_levels


# ── 실제 카탈로그 ──────────────────────────────

@st.cache_data
def get_catalog():
    return load_catalog()


@st.cache_data
def get_cluster_names():
    path = ROOT / "models" / "cluster_names.json"

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    return {
        item["id"]: item["name"]
        for item in data
    }


catalog = get_catalog()
cluster_names = get_cluster_names()
feature_levels = load_feature_levels()

# 비어 있는 API 키는 화면 대신 터미널에 경고 (서버당 한 번)
export_ui.log_missing_keys()


# ── 대화 말풍선 아래 "AI가 한 일" 표시 ──────────────
# agent 의 도구 이름(agent/tools.py RECOMMENDATION_TOOLS, web_search) → 화면 이름
TOOL_LABELS = {
    "recommend_playlist": "🎵 플레이리스트 추천",
    "find_similar_tracks": "🔍 비슷한 곡 찾기",
    "replace_track": "🔁 곡 교체",
    "analyze_track": "📊 곡 분석",
    "web_search": "🌐 웹 검색",
}


# ── 화면 표시용 플레이리스트 ────────────────────

@dataclass
class DisplayPlaylist:
    tracks: pd.DataFrame
    profile: RecommendationProfile | None
    title: str
    # "playlist" = 감정·상황 기반 추천, "similar" = 유사곡 추천
    source: str = "playlist"


def convert_playlist(
    result: dict,
    reasons: list,
    profile: RecommendationProfile | None,
    title: str,
    source: str = "playlist",
) -> DisplayPlaylist | None:
    """실제 B파트 추천 결과를 D파트 화면 형식으로 변환."""

    tracks = result.get("tracks", [])

    if not tracks:
        return None

    # C파트가 생성한 실제 곡별 추천 이유
    reason_map = {
        item["track_id"]: item["why"]
        for item in reasons
    }

    target = result.get("target") or {}

    rows = []

    for position, track in enumerate(tracks, start=1):

        track_id = track["track_id"]
        artists = track.get("artists", "")

        if isinstance(artists, list):
            artists = ";".join(artists)

        row = {
            **track,

            "position": position,

            "track_id": track_id,

            "track_name": track["track_name"],

            "artists": artists,

            "primary_artist": artists.split(";")[0],

            "mood_name": track.get("cluster_name", ""),

            "energy": track["energy"],

            "valence": track["valence"],

            "target_energy": target.get(
                "energy", float("nan")
            ),

            "target_valence": target.get(
                "valence", float("nan")
            ),

            "why": reason_map.get(track_id, ""),

            "pinned": False,
        }

        rows.append(row)

    return DisplayPlaylist(
        tracks=pd.DataFrame(rows),
        profile=profile,
        title=title,
        source=source,
    )


# ── 사용자 상태 ────────────────────────────────

def init_state():

    defaults = {
        "messages": [],
        "response_id": None,
        "playlist": None,
        "profile": None,
        "liked": set(),
        "disliked": set(),
        "pending": None,
        "length": DEFAULT_PLAYLIST_LENGTH,
    }

    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


# 더미 버전에서 실제 버전으로 전환할 때
# 기존 더미 상태를 한 번만 초기화한다.
if st.session_state.get("app_mode") != "real_integration":

    for key in [
        "messages",
        "response_id",
        "playlist",
        "profile",
        "liked",
        "disliked",
        "pending",
    ]:
        st.session_state.pop(key, None)

    st.session_state["app_mode"] = "real_integration"


init_state()

S = st.session_state

export_ui.handle_oauth_callback()


# ── 사용자 피드백 ──────────────────────────────

def on_feedback(track_id: str, liked: bool):
    """좋아요/싫어요 상태를 저장한다.

    저장된 피드백은 다음 플레이리스트 추천에 반영한다.
    버튼 클릭만으로는 즉시 곡을 교체하지 않는다.
    대화를 통한 특정 곡 교체는 AI Agent에서 처리한다.
    """

    if liked:

        if track_id in S.liked:
            S.liked.discard(track_id)
        else:
            S.liked.add(track_id)
            S.disliked.discard(track_id)

    else:

        if track_id in S.disliked:
            S.disliked.discard(track_id)
        else:
            S.disliked.add(track_id)
            S.liked.discard(track_id)


# ── 실제 AI 결과 처리 ──────────────────────────

def readable_reply(text: str) -> str:
    """AI 답변이 JSON 으로 오면 사람이 읽을 문장만 꺼낸다 (프론트 안전장치).

    에이전트가 가끔 답변을 {"summary": …} 같은 JSON 으로 돌려준다 (대화에 남은 JSON 출력 지시 영향).
    곡 정보·특성은 아래 분석 카드·플레이리스트에 이미 나오므로, 말풍선에는 요약 문장만 보여 준다.
    JSON 이 아니거나 문장을 못 찾으면 원래 답변을 그대로 돌려준다.
    """
    stripped = (text or "").strip()
    if not stripped.startswith("{"):
        return text

    try:
        data = json.loads(stripped)
    except ValueError:
        return text

    if not isinstance(data, dict):
        return text

    # 바깥 → 안쪽 순서로 찾는다: {"summary"}, {"message"}, {"analysis": {"summary"}} 등
    for source in (data, *(v for v in data.values() if isinstance(v, dict))):
        for key in ("summary", "message", "text", "answer"):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    return text


def apply_turn(turn, ctx, user_input: str):

    artifacts = turn.artifacts

    new_playlist = None
    has_recommendation = False

    # 특정 곡 교체
    if "replaced_tracks" in artifacts:

        has_recommendation = True

        # 기존 플레이리스트 제목 유지
        playlist_title = (
            S.playlist.title
            if S.playlist is not None
            else user_input
        )

        new_playlist = convert_playlist(
            result=artifacts["playlist"],
            reasons=artifacts.get("track_reasons", []),
            profile=ctx.profile,
            title=playlist_title,
        )

        # 교체하지 않은 곡의 기존 pinned 상태 유지
        if (
            new_playlist is not None
            and S.playlist is not None
            and "pinned" in S.playlist.tracks.columns
        ):

            pinned_map = dict(zip(
                S.playlist.tracks["track_id"],
                S.playlist.tracks["pinned"],
            ))

            new_playlist.tracks["pinned"] = (
                new_playlist.tracks["track_id"]
                .map(pinned_map)
                .fillna(False)
                .astype(bool)
            )

    # 일반 플레이리스트 추천
    elif "playlist" in artifacts:

        has_recommendation = True

        new_playlist = convert_playlist(
            result=artifacts["playlist"],
            reasons=artifacts.get("track_reasons", []),
            profile=ctx.profile,
            title=user_input,
        )

    # 유사곡 추천
    elif "similar_tracks" in artifacts:

        has_recommendation = True

        new_playlist = convert_playlist(
            result=artifacts["similar_tracks"],
            reasons=artifacts.get("track_reasons", []),
            profile=ctx.profile,
            title=user_input,
            source="similar",
        )

    # 실제 대화 상태 저장
    S.response_id = turn.response_id
    S.profile = ctx.profile
    S.liked = ctx.liked
    S.disliked = ctx.disliked

    if has_recommendation:
        S.playlist = new_playlist

    # AI 응답 및 사용한 Tool 저장
    S.messages.append({
        "role": "assistant",
        "content": readable_reply(turn.text),
        "tools": turn.tool_calls,
        "sources": artifacts.get("sources", []),
        "track_analysis": artifacts.get("track_analysis"),
    })


# ── 실제 C파트 호출 ────────────────────────────


def handle_user_message(text: str):

    text = text.strip()

    if not text:
        return

    S.messages.append({
        "role": "user",
        "content": text,
    })

    with st.spinner(
        "플레이리스트를 만드는 중이에요..."
    ):

        try:

            # 현재 플레이리스트 정보 초기화
            current_ids = []
            current_playlist = []

            # 현재 일반 플레이리스트 정보 수집
            if (
                S.playlist is not None
                and S.playlist.source == "playlist"
            ):

                # 현재 화면의 곡 순서 유지
                tracks = S.playlist.tracks

                current_ids = (
                    tracks["track_id"].astype(str).tolist()
                )

                # 곡 교체에 필요한 정보 수집
                for position, (_, track) in enumerate(
                    tracks.iterrows(),
                    start=1
                ):

                    current_playlist.append({
                        "position": position,
                        "track_id": str(track["track_id"]),
                        "track_name": str(track["track_name"]),
                        "artists": str(track["artists"]),
                        "why": str(track.get("why", "")),
                    })

            # D → C → B → A → B → C
            turn, ctx = run_agent(
                text=text,
                response_id=S.response_id,
                length=S.length,
                profile=S.profile,
                liked=S.liked,
                disliked=S.disliked,
                current_ids=current_ids,
                current_playlist=current_playlist,
            )

            # C → D
            apply_turn(turn, ctx, text)

        except Exception:

            logging.exception("Agent 실행 오류")

            S.messages.append({
                "role": "assistant",
                "content": (
                    "⚠️ AI 실행 중 오류가 발생했어요. "
                    "VS Code 터미널의 오류 내용을 확인해 주세요."
                ),
            })

def queue_prompt(text: str):
    S.pending = text


# ── 추천 조건 직접 수정 ─────────────────────────

EDITED_SUFFIX = " (직접 수정)"


def on_profile_edit(new_profile: RecommendationProfile):
    """편집기에서 고친 프로필로 추천 엔진만 다시 실행한다 (LLM 호출 없음).

    곡이 바뀌므로 AI 추천 이유는 비워 둔다.
    """

    # 실제 B파트 추천 엔진 (C파트 Tool 과 같은 경로)
    from agent.tools import recommend_playlist as run_engine

    try:
        result = run_engine(
            new_profile,
            liked=S.liked,
            disliked=S.disliked,
        )
            
    
    
    except Exception:
        logging.exception("추천 조건 수정 후 재추천 오류")
        st.error("다시 추천하는 중 오류가 발생했어요. 터미널의 오류 내용을 확인해 주세요.")
        return

    base_title = S.playlist.title.removesuffix(EDITED_SUFFIX)

    new_playlist = convert_playlist(
        result=result,
        reasons=[],
        profile=new_profile,
        title=base_title + EDITED_SUFFIX,
    )

    if new_playlist is None:
        st.warning("이 조건에 맞는 곡을 찾지 못했어요. 조건을 조금 완화해 보세요.")
        return

    # 다음 대화도 고친 조건을 이어받도록 저장
    S.profile = new_profile
    S.playlist = new_playlist

    # 바로 st.toast 를 부르면 아래 st.rerun 에 묻혀 사라지므로, 다음 실행에서 띄우도록 맡겨 둔다
    S["toast"] = f"변경한 조건으로 {len(new_playlist.tracks)}곡을 다시 골랐어요."

    st.rerun()


# ── 사이드바 ───────────────────────────────────

with st.sidebar:

    st.header("🎧 Mind List")

    st.caption(
        "기분·상황을 말하면 AI가 해석하고, "
        "실제 ML 모델과 추천 엔진이 "
        "플레이리스트를 만듭니다."
    )

    S.length = st.slider(
        "기본 곡 수",
        5,
        40,
        S.length,
    )

    st.divider()

    st.markdown("**연결 상태**")

    # Spotify·YouTube 연결 여부는 사용자에게 보이지 않고 터미널 로그로만 (log_missing_keys)
    st.markdown(
        f"- 카탈로그: {len(catalog):,}곡\n"
        f"- 분위기 군집: {len(cluster_names)}개"
    )

    st.caption(
        "좋아요한 곡은 다음 플레이리스트에 우선 반영하고, "
        "싫어요한 곡은 추천에서 제외합니다."
    )

    st.divider()

    if st.button(
        "🗑 대화 초기화",
        width="stretch",
    ):

        for key in [
            "messages",
            "response_id",
            "playlist",
            "profile",
            "liked",
            "disliked",
            "pending",
        ]:
            S.pop(key, None)

        st.rerun()


# ── 사용자 입력 ────────────────────────────────

prompt = st.chat_input(
    "지금 기분이나 상황을 말해 주세요."
)

if S.pending:

    prompt = S.pending
    S.pending = None

if prompt:
    handle_user_message(prompt)


# ── 본문 ───────────────────────────────────────

# 맡겨 둔 알림(예: 추천 조건으로 다시 추천)을 화면 오른쪽 아래에 잠깐 띄우고 지운다
if toast_message := S.pop("toast", None):
    st.toast(toast_message, icon="🔁")

st.title("🎧 Mind List")

st.caption(
    "AI 기반 맞춤형 플레이리스트 추천 서비스 "
    "· 지금 감정과 상황을 말해 주세요"
)

ui.render_chips(queue_prompt)

left, right = st.columns(
    [2, 3],
    gap="large",
)


# ── 왼쪽: 대화 ─────────────────────────────────

with left:

    st.subheader("💬 대화")

    st.html(
        "<style>"
        ".st-key-chat_box {"
        "max-height: min(640px, 65vh);"
        "overflow-y: auto;"
        "}"
        "</style>"
    )

    box = st.container(
        key="chat_box",
        border=True,
    )

    with box:

        if not S.messages:

            st.info(
                "위의 상황 칩을 누르거나 "
                "아래에 기분을 적어 보세요.\n\n"
                "- 공부할 때 듣기 좋은 잔잔한 음악 5곡 추천해 줘.\n"
                "- 운동할 때 듣기 좋은 신나는 음악 추천해 줘.\n"
                "- Coldplay의 Yellow와 비슷한 음악 추천해 줘."
            )

        for msg_index, message in enumerate(S.messages):

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

                # 함수 이름 대신 사용자가 이해할 수 있는 한국어로.
                # TOOL_LABELS 에 없는 도구는 표시하지 않는다 (하나도 없으면 줄 자체를 그리지 않음)
                tool_labels = [
                    TOOL_LABELS[tool]
                    for tool in message.get("tools") or []
                    if tool in TOOL_LABELS
                ]

                if tool_labels:

                    st.caption(" → ".join(tool_labels))

                # 실제 Web Search 출처
                if message.get("sources"):

                    with st.expander("검색 출처"):

                        for source in message["sources"]:

                            st.markdown(
                                f"[{source['title']}]"
                                f"({source['url']})"
                            )

                # 실제 곡 분석 결과
                if message.get("track_analysis"):

                    ui.render_track_analysis(
                        message["track_analysis"],
                        key=str(msg_index),
                    )

    if S.messages:

        st.html(
            f"""<script>
            /* messages: {len(S.messages)} */

            setTimeout(() => {{

                const box =
                    window.parent.document.querySelector(
                        '.st-key-chat_box'
                    )
                    || document.querySelector(
                        '.st-key-chat_box'
                    );

                if (box)
                    box.scrollTop = box.scrollHeight;

            }}, 300);
            </script>""",
            unsafe_allow_javascript=True,
        )


# ── 오른쪽: 플레이리스트 ────────────────────────

with right:

    st.subheader("🎶 플레이리스트")

    if S.playlist is None:

        st.caption(
            "아직 추천된 플레이리스트가 없어요."
        )

    else:

        res = S.playlist

        tracks = res.tracks

        st.markdown(
            f"**{res.title}**"
            f" · {len(tracks)}곡"
        )

        # 실제 C파트 추천 프로필 (유사곡 추천은 프로필을 쓰지 않아 제외)
        if res.profile is not None and getattr(res, "source", "playlist") == "playlist":

            ui.render_profile_editor(
                res.profile,
                on_profile_edit,
            )

        # 실제 B파트 추천 결과의 오디오 피처
        st.space("small")   # 추천 조건 변경하기와 붙어 보이지 않게 여백
        st.markdown("##### 📈 기분 흐름")

        st.caption(
            "실제 추천곡의 에너지와 밝기입니다."
        )

        ui.render_flow_chart(tracks)

        # 기존 D파트 Spotify / YouTube 기능
        export_ui.render_playback(
            tracks,
            f"Mind List · {res.title}"[:100],
        )

        # 실제 추천곡 및 C파트 추천 이유
        st.markdown("##### 🎵 곡 목록")

        ui.render_track_cards(
            tracks,
            S.liked,
            S.disliked,
            on_feedback,
        )
