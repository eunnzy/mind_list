r"""Mind List — 더미 데이터 버전 (화면 개발용).

[이 파일은]
AI 에이전트·추천 엔진 대신 하드코딩한 더미 데이터를 쓴다.
어떤 메시지를 보내도 항상 같은 15곡 플레이리스트가 나온다. (곡은 실제 데이터셋의 곡이라
앨범 사진·Spotify 재생·YouTube 재생은 실제로 동작한다)
recommendation/ · agent/ · machine_learning/ 이 없어도 실행된다.

[실행]
    .venv\Scripts\python -m streamlit run app.py

[더미 동작]
    - 채팅 · 상황 칩     → 항상 같은 15곡 (메시지는 플레이리스트 제목으로만 쓴다)
    - 👍                  → 그 곡 고정 표시
    - 👎                  → 그 곡을 다른 곡으로 교체
    - [다시 추천]         → 새 시작·끝 값으로 그래프를 다시 그리고 플레이리스트를 새로 생성한다.

[실행 순서] 버튼을 누를 때마다 이 파일 전체가 위에서 아래로 다시 실행된다.
    1. 페이지 설정  2. 더미 데이터  3. 사용자별 상태 초기화
    4. 동작 함수 정의  5. 사이드바  6. 입력 처리  7. 본문(왼쪽 대화 · 오른쪽 플레이리스트)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace   # 결과 객체의 일부 값만 바꾼 복사본 만들기

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Mind List", page_icon="🎧", layout="wide")

from config import DEFAULT_PLAYLIST_LENGTH, ROOT, SITUATION_KO  # noqa: E402
from services import spotify, youtube  # noqa: E402  ← 외부 API
from views import components as ui  # noqa: E402  ← 화면 조각들 (칩, 슬라이더, 그래프, 곡 카드)
from views import export as export_ui  # noqa: E402  ← 내보내기 패널 (Spotify/YouTube)


# ── 더미 데이터 ─────────────────────────────────────
# 분위기 군집 이름 (추천 조건 편집기의 "선호 분위기 군집" 목록)
CLUSTER_NAMES = {
    0: "고요한 연주곡", 1: "잔잔한 어쿠스틱", 2: "밝고 신나는 댄스",
    3: "리듬·랩 섞인 댄스", 4: "비트 있는 연주곡", 5: "강렬하고 어두운",
}

# (track_id, 제목, 아티스트(';' 구분), 에너지, 밝기, 분위기 군집) — 에너지·밝기가 점점 올라가는 순서
DUMMY_TRACKS = [
    ("6xGruZOHLs39ZbVccQTuPZ", "Glimpse of Us", "Joji", 0.317, 0.268, "잔잔한 어쿠스틱"),
    ("6ocbgoVGwYJhOv1GgI9NsF", "7 rings", "Ariana Grande", 0.317, 0.327, "리듬·랩 섞인 댄스"),
    ("2TktkzfozZifbQhXjT6I33", "Evergreen (You Didn’t Deserve Me At All)", "Omar Apollo", 0.336, 0.310, "잔잔한 어쿠스틱"),
    ("7qEHsqek33rTcFNT9PFqLf", "Someone You Loved", "Lewis Capaldi", 0.405, 0.446, "잔잔한 어쿠스틱"),
    ("7795WJLVKJoAyVoOtCWqXN", "I'm Not The Only One", "Sam Smith", 0.485, 0.493, "잔잔한 어쿠스틱"),
    ("68Dni7IE4VyPkTOH9mRWHr", "No Role Modelz", "J. Cole", 0.521, 0.494, "리듬·랩 섞인 댄스"),
    ("2Ch7LmS7r2Gy2kc64wv3Bz", "Die For You", "The Weeknd", 0.525, 0.510, "밝고 신나는 댄스"),
    ("7dSZ6zGTQx66c2GF91xCrb", "PROVENZA", "KAROL G", 0.516, 0.530, "밝고 신나는 댄스"),
    ("3xKsf9qdS1CyvXSMEid6g8", "Pink + White", "Frank Ocean", 0.545, 0.549, "잔잔한 어쿠스틱"),
    ("1xzi1Jcr7mEi9K2RfzLOqS", "CUFF IT", "Beyoncé", 0.689, 0.642, "밝고 신나는 댄스"),
    ("7lQ8MOhq6IN2w8EYcFNSUk", "Without Me", "Eminem", 0.669, 0.662, "밝고 신나는 댄스"),
    ("4ZtFanR9U6ndgddUvNcjcG", "good 4 u", "Olivia Rodrigo", 0.664, 0.688, "밝고 신나는 댄스"),
    ("4zN21mbAuaD0WqtmaTZZeP", "Ferrari", "James Hype;Miggy Dela Rosa", 0.690, 0.692, "밝고 신나는 댄스"),
    ("4LRPiXqCikLlN15c3yImP7", "As It Was", "Harry Styles", 0.731, 0.662, "강렬하고 어두운"),
    ("7EyhPjrJzjx0fk2i7vUJCS", "Pink Venom", "BLACKPINK", 0.719, 0.690, "밝고 신나는 댄스"),
]
# 👎 를 누르면 이 순서대로 그 자리에 들어간다
DUMMY_SPARES = [
    ("1ZdhOMWyFR8Iv9eylMGYg2", "Mount Everest", "Labrinth", 0.428, 0.440, "리듬·랩 섞인 댄스"),
    ("2z9YkcLojiOE7Eu2p9lPZR", "Normal", "Feid", 0.557, 0.594, "밝고 신나는 댄스"),
    ("4HYDUMY0xSpeBr0AMY9cUz", "La Curiosidad", "Jay Wheeler;DJ Nelson;Myke Towers", 0.677, 0.680, "밝고 신나는 댄스"),
]
DUMMY_WHY = "🧪 더미 데이터"


@dataclass
class DummyProfile:
    """추천 조건. 추천 조건 편집기(views/components.py)가 읽고 고치는 필드를 모두 갖는다."""
    situation: str | None = None
    situation_text: str = ""
    start_energy: float = 0.3
    start_valence: float = 0.3
    end_energy: float = 0.7
    end_valence: float = 0.7
    prefs: dict[str, float] = field(default_factory=dict)
    mood_clusters: list[int] = field(default_factory=list)
    genres: list[str] = field(default_factory=list)
    length: int = DEFAULT_PLAYLIST_LENGTH

    def describe(self, catalog=None) -> dict:  # noqa: ARG002  (화면이 catalog 를 넘겨 줌)
        return {"상황": SITUATION_KO.get(self.situation or "", "지정 안 함")}


@dataclass
class DummyPlaylist:
    tracks: pd.DataFrame        # 곡 표 (곡 카드 · 그래프 · 전체 재생이 읽는 열)
    profile: DummyProfile
    n_candidates: int
    n_replaced: int = 0


@dataclass
class DummyTurn:
    """에이전트 답변 한 번. 화면(apply_turn)이 읽는 속성만 갖는다."""
    text: str
    artifacts: dict = field(default_factory=dict)
    response_id: str | None = None
    tool_calls: list = field(default_factory=list)


@dataclass
class DummyContext:
    """답변 후의 사용자 상태."""
    profile: DummyProfile
    liked: set = field(default_factory=set)
    disliked: set = field(default_factory=set)


def _load_feature_levels() -> dict | None:
    """ML 팀이 만든 단계 → 값 표(models/feature_levels.json). 없으면 None → 편집기가 대략값을 쓴다.

    실제 앱에서는 recommendation 의 Catalog 가 이 표를 feature_levels 로 넘긴다 (docs/FRONTEND.md 8-2).
    더미는 sklearn 등을 불러오지 않도록 JSON 만 직접 읽는다.
    """
    path = ROOT / "models" / "feature_levels.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class DummyCatalog:
    """화면이 읽는 카탈로그 속성만 흉내 낸다: .df, .cluster_names, .feature_levels"""
    def __init__(self):
        self.df = pd.DataFrame([_track_row(t) for t in DUMMY_TRACKS + DUMMY_SPARES])
        self.cluster_names = CLUSTER_NAMES
        self.feature_levels = _load_feature_levels()


def _track_row(t: tuple) -> dict:
    """튜플 한 개 → 곡 표 한 줄 (곡 카드·그래프가 읽는 열)."""
    track_id, name, artists, energy, valence, mood = t
    return {
        "track_id": track_id, "track_name": name, "artists": artists,
        "primary_artist": artists.split(";")[0], "energy": energy, "valence": valence,
        "mood_name": mood, "why": DUMMY_WHY, "pinned": False, "source": "dataset",
    }


def _targets(profile: DummyProfile, n: int) -> tuple[np.ndarray, np.ndarray]:
    """시작 → 끝을 부드러운 S 곡선으로 n칸에 나눈 목표 에너지·밝기 (그래프의 점선)."""
    t = np.linspace(0, 1, n)
    s = t * t * (3 - 2 * t)
    return (profile.start_energy + (profile.end_energy - profile.start_energy) * s,
            profile.start_valence + (profile.end_valence - profile.start_valence) * s)


def make_playlist(profile: DummyProfile, liked: set | frozenset = frozenset()) -> DummyPlaylist:
    """항상 같은 곡으로 플레이리스트를 만든다. 곡 수는 profile.length (최대 15)."""
    tracks = pd.DataFrame([_track_row(t) for t in DUMMY_TRACKS[: profile.length]])
    tracks.insert(0, "position", range(1, len(tracks) + 1))
    tracks["target_energy"], tracks["target_valence"] = _targets(profile, len(tracks))
    tracks["pinned"] = tracks["track_id"].isin(liked)
    return DummyPlaylist(tracks=tracks, profile=profile, n_candidates=len(catalog.df))


def replace_with_spare(playlist: DummyPlaylist, track_id: str, exclude: set) -> DummyPlaylist:
    """그 곡 자리만 예비곡으로 바꾼다 (자리·목표값은 그대로). 예비곡이 없으면 그 곡만 뺀다."""
    tracks = playlist.tracks
    hit = tracks.index[tracks["track_id"] == track_id]
    if not len(hit):
        return playlist
    used = set(tracks["track_id"]) | exclude
    spare = next((t for t in DUMMY_SPARES if t[0] not in used), None)
    tracks = tracks.copy()
    if spare is None:
        tracks = tracks.drop(index=hit[0]).reset_index(drop=True)
    else:
        for k, v in _track_row(spare).items():
            tracks.at[hit[0], k] = v
    return dc_replace(playlist, tracks=tracks)


catalog = DummyCatalog()


# ── 상태 ─────────────────────────────────────────
# st.session_state: 브라우저 탭(사용자)마다 따로 유지되는 딕셔너리.
# 버튼을 누를 때마다 이 파일이 처음부터 다시 실행되지만, 여기 넣은 값은 남는다. (새로고침하면 사라짐)
def init_state():
    defaults = {
        "messages": [],          # 채팅 기록. 각 항목 = {"role", "content", "tools"}
        "response_id": None,     # 대화 이어가기용 ID (더미에서는 쓰지 않음)
        "playlist": None,        # 현재 플레이리스트
        "profile": None,         # 현재 추천 조건
        "liked": set(),          # 👍 누른 track_id 들
        "disliked": set(),       # 👎 누른 track_id 들
        "pending": None,         # 상황 칩으로 들어온 입력 (다음 실행에서 채팅처럼 처리)
        "length": DEFAULT_PLAYLIST_LENGTH,  # 기본 곡 수 (사이드바 슬라이더)
    }
    # setdefault: 키가 없을 때만 넣는다 → 첫 실행에서만 초기화
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


init_state()
S = st.session_state   # 자주 쓰므로 짧은 이름으로
# Spotify 로그인을 마치고 돌아온 경우 맡겨 둔 대화·플레이리스트를 복원한다 (views/export.py)
export_ui.handle_oauth_callback()


# ── 동작 ─────────────────────────────────────────
# 아래 함수들은 화면을 그리지 않고 "상태(S)를 바꾸는" 일만 한다.

def run_engine(profile):
    """[다시 추천]: 플레이리스트를 다시 만들고, 목표 그래프를 새로 그린다."""
    S.profile = profile
    S.playlist = make_playlist(profile, S.liked)


def on_profile_edit(profile):
    """'AI가 이렇게 이해했어요' 폼에서 [다시 추천]을 눌렀을 때 호출된다."""
    run_engine(profile)


LIKE_TAG = "👍 좋아요 고정"


def set_pinned(track_id: str, pinned: bool):
    """현재 플레이리스트에서 그 곡의 '고정' 표시만 바꾼다. 다른 곡과 순서는 건드리지 않는다."""
    if S.playlist is None:
        return
    tracks = S.playlist.tracks.copy()   # 원본을 직접 고치지 않고 복사본을 고친다
    hit = tracks["track_id"] == track_id
    tracks.loc[hit, "pinned"] = pinned
    # 추천 이유 문장 앞에 "👍 좋아요 고정"을 붙이거나 뗀다
    why = tracks.loc[hit, "why"].fillna("").str.replace(f"{LIKE_TAG} · ", "", regex=False)
    tracks.loc[hit, "why"] = (f"{LIKE_TAG} · " + why) if pinned else why
    S.playlist = dc_replace(S.playlist, tracks=tracks,
                            profile=S.profile if S.profile is not None else S.playlist.profile)


def on_feedback(track_id: str, liked: bool):
    """👍 → 그 곡만 고정 / 👎 → 그 곡 하나만 예비곡으로 교체. 둘 다 나머지 곡과 순서는 그대로."""
    if not liked:
        if track_id in S.disliked:
            return
        S.disliked.add(track_id)
        S.liked.discard(track_id)
        if S.playlist is not None:
            S.playlist = replace_with_spare(S.playlist, track_id, S.disliked)
        return

    # 👍 를 다시 누르면 고정 해제 (토글)
    if track_id in S.liked:
        S.liked.discard(track_id)
        set_pinned(track_id, False)
        return

    S.liked.add(track_id)
    S.disliked.discard(track_id)
    set_pinned(track_id, True)


def run_agent(text: str) -> tuple[DummyTurn, DummyContext]:
    """플레이리스트를 돌려준다. 문장은 플레이리스트 제목으로 쓴다."""
    profile = DummyProfile(situation_text=text[:40], length=min(S.length, len(DUMMY_TRACKS)))
    playlist = make_playlist(profile)
    turn = DummyTurn(
        text=("🧪 **더미 모드**예요. 어떤 문장을 보내도 같은 곡이 나와요.\n\n"
              f"- 에너지·밝기 {profile.start_energy} → {profile.end_energy} 흐름으로 "
              f"{len(playlist.tracks)}곡을 골랐어요.\n\n"
              "오른쪽에서 👍/👎 와 'AI가 이렇게 이해했어요' 슬라이더를 눌러 보세요."),
        artifacts={"playlist": playlist},
        tool_calls=["dummy_playlist"],
    )
    return turn, DummyContext(profile=profile)


def apply_turn(turn, ctx):
    """답변 결과를 화면 상태에 반영한다."""
    S.response_id = turn.response_id
    if "playlist" in turn.artifacts:
        # 새 플레이리스트 → 오른쪽 패널에 표시되도록 상태 교체
        S.playlist = turn.artifacts["playlist"]
        S.profile, S.liked, S.disliked = ctx.profile, ctx.liked, ctx.disliked
    S.messages.append({"role": "assistant", "content": turn.text, "tools": turn.tool_calls})


def handle_user_message(text: str):
    """채팅(또는 상황 칩)으로 들어온 문장 하나: 기록 → 답변 만들기 → 결과 반영."""
    S.messages.append({"role": "user", "content": text})
    with st.spinner("AI가 기분을 해석하고 곡을 고르는 중..."):
        try:
            turn, ctx = run_agent(text)
        except Exception as e:  # 오류가 나도 화면은 살려둔다
            S.messages.append({"role": "assistant", "content": f"⚠️ 오류가 발생했어요: `{e}`"})
            return
    apply_turn(turn, ctx)


def queue_prompt(text: str):
    """상황 칩을 눌렀을 때: 바로 처리하지 않고 S.pending 에 넣어 두고, 아래 '입력 처리'에서 채팅처럼 처리한다."""
    S.pending = text


# ── 사이드바 ───────────────────────────────────────
with st.sidebar:
    st.header("🎧 Mind List")
    st.caption("기분·상황을 말하면 AI가 해석하고, 우리가 만든 ML 모델과 추천 엔진이 기분 흐름이 있는 플레이리스트를 만듭니다.")
    S.length = st.slider("기본 곡 수", 5, 40, S.length)
    st.divider()
    st.markdown("**연결 상태**")
    st.markdown(
        "- 🧪 더미 데이터 모드 (AI 에이전트·추천 엔진 대신 고정된 곡)\n"
        f"- {'🟢' if spotify.is_api_enabled() else '🟡'} Spotify: {'Web API' if spotify.is_api_enabled() else 'oEmbed (키 없음)'}\n"
        f"- {'🟢' if youtube.is_api_enabled() else '🟡'} YouTube: {'Data API' if youtube.is_api_enabled() else '검색 링크'}\n"
        f"- 카탈로그: 더미 {len(catalog.df)}곡 · 분위기 군집 {len(catalog.cluster_names)}개"
    )
    st.divider()
    if st.button("🗑 대화 초기화", width="stretch"):
        # 세션 상태를 지우고 즉시 다시 실행 → init_state() 가 기본값을 다시 채운다
        for k in ["messages", "response_id", "playlist", "profile", "liked", "disliked", "pending"]:
            del S[k]
        st.rerun()


# ── 입력 처리 (렌더링 전에) ─────────────────────────────
# 채팅 입력창은 코드 위치와 상관없이 화면 하단에 붙는다.
# 메시지를 먼저 처리해 S.messages 에 넣어 두면, 아래 대화 영역이 그 메시지까지 포함해 그려진다.
prompt = st.chat_input("지금 기분이나 상황을 말해 주세요. 예) 비 오는 퇴근길인데 지쳤어. 집 갈 때쯤엔 기운 났으면 좋겠어")
if S.pending:                              # 상황 칩으로 들어온 문장이 있으면 그걸 사용
    prompt, S.pending = S.pending, None    # 한 번 쓰고 비운다
if prompt:
    handle_user_message(prompt)


# ── 본문 ─────────────────────────────────────────
st.title("🎧 Mind List")
st.caption("AI 기반 맞춤형 플레이리스트 추천 서비스 · 지금 감정과 상황을 말해 주세요")
ui.render_chips(queue_prompt)   # 칩 콜백은 다음 실행 '전'에 돌므로 위의 입력 처리에서 소비된다

left, right = st.columns([2, 3], gap="large")   # 왼쪽 대화 : 오른쪽 플레이리스트 = 2 : 3

with left:
    st.subheader("💬 대화")
    # 대화 상자는 '최대' 높이만 제한 (짧으면 내용만큼, 길면 상자 안에서 스크롤)
    st.html("<style>.st-key-chat_box { max-height: min(640px, 65vh); overflow-y: auto; }</style>")
    box = st.container(key="chat_box", border=True)
    with box:
        if not S.messages:
            st.info("위의 상황 칩을 누르거나 아래에 기분을 적어 보세요.\n\n"
                    "- “비 오는 퇴근길인데 지쳤어. 집 갈 때쯤엔 기운 났으면”\n"
                    "- “운동할 때 좋은 노래 추천해줘”\n"
                    "- “아이유랑 비슷한 노래로 추천해줘”")
        # 매 실행마다 대화 기록 전체를 다시 그린다 (Streamlit 은 화면을 누적하지 않는다)
        for m in S.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("tools"):
                    st.caption("🛠 " + " → ".join(m["tools"]))
    # 새 메시지가 오면 대화 상자를 맨 아래로 스크롤 (메시지 수를 넣어 내용이 바뀔 때마다 다시 실행)
    if S.messages:
        st.html(f"""<script>/* messages: {len(S.messages)} */
            setTimeout(() => {{
                const box = window.parent.document.querySelector('.st-key-chat_box') || document.querySelector('.st-key-chat_box');
                if (box) box.scrollTop = box.scrollHeight;
            }}, 300);
            </script>""", unsafe_allow_javascript=True)

with right:
    st.subheader("🎶 플레이리스트")
    if S.playlist is None:
        st.caption("아직 추천된 플레이리스트가 없어요.")
    else:
        res = S.playlist
        prof = res.profile
        d = prof.describe(catalog)
        st.markdown(
            f"**{prof.situation_text or d['상황']}** · {len(res.tracks)}곡 · "
            f"후보 {res.n_candidates:,}곡에서 선택"
            + (f" · 👍 {len(S.liked)} 👎 {len(S.disliked)}" if S.liked or S.disliked else "")
        )
        if getattr(res, "n_replaced", 0):
            st.caption(f"🔄 Spotify 에서 재생할 수 없는 곡 {res.n_replaced}개를 비슷한 다른 곡으로 바꿨어요.")
        # 위에서 아래: 추천 조건 편집기 → 기분 흐름 그래프 → 전체 재생(Spotify/YouTube) → 곡 카드
        ui.render_profile_editor(prof, catalog, on_profile_edit)
        st.markdown("##### 📈 기분 흐름")
        ui.render_flow_chart(res.tracks)
        export_ui.render_playback(res.tracks, f"Mind List · {prof.situation_text or d['상황']}"[:100])
        st.markdown("##### 🎵 곡 목록")
        ui.render_track_cards(res.tracks, S.liked, S.disliked, on_feedback)
