"""결과 화면 컴포넌트.

곡 카드(앨범 사진) · 스포티파이 플레이어 · YouTube 재생 · 기분 흐름 그래프 ·
'AI가 이렇게 이해했어요' 슬라이더 · 좋아요/싫어요 피드백

[이 파일의 역할]
app.py 가 "무엇을 어디에 그릴지"를 정한다면, 이 파일은 "각 조각을 어떻게 그릴지"를 담는다.
모든 함수는 render_ 로 시작하고, 호출된 위치(컬럼, 컨테이너, 말풍선 안 등)에 화면 요소를 그린다.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Any, Callable

import altair as alt     # 그래프 라이브러리 (Streamlit 에 기본 포함)
import pandas as pd
import streamlit as st

from config import SITUATION_KO, SITUATIONS
from services import spotify, youtube
from views.export import SPOTIFY_GREEN, YOUTUBE_RED   # 전체 재생 탭과 같은 브랜드 색

# ── 추천 조건 편집기 표시용 값 ─────────────────────────────
# 단계 → 숫자 기준은 ML 팀의 models/feature_levels.json (machine_learning/features.py 의
# build_feature_levels: 카탈로그 분위수 0~10/10~35/35~65/65~90/90~100% 구간의 중앙값)이다.
# 화면은 이 파일을 직접 읽지 않고 catalog.feature_levels 로 받는다 (docs/FRONTEND.md 8-2).
LEVELS = ["very_low", "low", "mid", "high", "very_high"]   # features.LEVEL_BANDS 와 같은 순서
LEVEL_KO = {"very_low": "매우 낮음", "low": "낮음", "mid": "중간", "high": "높음", "very_high": "매우 높음"}
TEMPO_KO = {"very_low": "매우 느림", "low": "느림", "mid": "보통", "high": "빠름", "very_high": "매우 빠름"}
FEATURE_KO = {
    "energy": "에너지", "valence": "밝기", "danceability": "춤추기 좋음", "acousticness": "어쿠스틱",
    "instrumentalness": "연주곡", "speechiness": "랩 비중", "tempo": "템포(BPM)", "loudness": "음량(dB)",
}
# catalog.feature_levels 가 없을 때(더미 화면, 모델 파일 없음)만 쓰는 대략값. 실제 추천에는 쓰이지 않는다.
_FALLBACK_CENTER = {"very_low": 0.1, "low": 0.3, "mid": 0.5, "high": 0.7, "very_high": 0.9}
_FALLBACK_TEMPO = {"very_low": 78.0, "low": 97.0, "mid": 123.0, "high": 144.0, "very_high": 175.0}
# 이웃 단계의 목표값 차이가 (최고 - 최저)의 이 비율보다 작으면 같은 단계로 본다.
# 예) instrumentalness 는 보컬곡이 많아 very_low·low·mid 가 모두 0 근처 → 슬라이더에서 한 칸으로 합친다.
_SAME_LEVEL_RATIO = 0.01


def feature_level_values(feature: str, levels: dict | None) -> dict[str, float]:
    """그 특성의 {단계: 목표값}. levels(= catalog.feature_levels)가 없으면 대략값."""
    if levels and feature in levels:
        return {lv: float(levels[feature][lv]["value"]) for lv in LEVELS}
    return dict(_FALLBACK_TEMPO if feature == "tempo" else _FALLBACK_CENTER)


def level_options(feature: str, levels: dict | None) -> list[tuple[str, float, str]]:
    """슬라이더 칸 목록 [(단계 코드, 목표값, 한국어 이름)].

    목표값이 사실상 같은 이웃 단계는 한 칸으로 합친다. 합친 칸의 코드는 가장 높은 단계,
    이름은 "매우 낮음~중간"처럼 범위로 보여 준다.
    """
    values = feature_level_values(feature, levels)
    names = TEMPO_KO if feature == "tempo" else LEVEL_KO
    span = (max(values.values()) - min(values.values())) or 1.0
    groups: list[list[str]] = []
    for lv in LEVELS:
        if groups and abs(values[lv] - values[groups[-1][-1]]) < span * _SAME_LEVEL_RATIO:
            groups[-1].append(lv)
        else:
            groups.append([lv])
    return [
        (g[-1], values[g[-1]], names[g[0]] if len(g) == 1 else f"{names[g[0]]}~{names[g[-1]]}")
        for g in groups
    ]


def value_to_level(feature: str, value: float | None, levels: dict | None = None) -> str | None:
    """숫자 값(예: 0.70) → 목표값이 가장 가까운 슬라이더 칸의 단계 코드(예: "high"). 값이 없으면 None."""
    if value is None:
        return None
    return min(level_options(feature, levels), key=lambda o: abs(o[1] - value))[0]


# 앨범 사진이 없을 때 대신 보여 줄 회색 이미지 (가운데 ♪ 표시)
PLACEHOLDER_IMG = "https://placehold.co/300x300/1e1e1e/8a8a8a?text=%E2%99%AA"

# 상황 칩: {화면에 보이는 버튼 이름: 눌렀을 때 채팅으로 보낼 문장}
# 새 칩을 추가하려면 여기에 한 줄만 넣으면 된다.
CHIPS = {
    "🌂 비 오는 퇴근길": "비 오는 퇴근길인데 지쳤어. 집 갈 때쯤엔 기운 나는 음악 추천해 줘",
    "📚 집중 공부": "시험 공부할 때 집중하기 좋은 가사 없는 음악 추천해 줘",
    "🌙 잠들기 전": "잠들기 전에 마음을 천천히 가라앉혀 줄 음악 추천해 줘",
    "🎉 파티 시작": "친구들이랑 파티 시작! 점점 더 신나지는 음악 추천해 줘",
    "🍰 여유로운 오후": "주말 오후 카페에서 여유롭게 듣기 좋은 음악 추천해 줘",
    "🏃 운동": "운동할 때 듣기 좋은 템포 빠르고 힘 나는 음악 추천해 줘",
}


# ── 데이터 (캐시) ───────────────────────────────────
# 앨범 사진·Spotify 링크를 가져오는 것은 네트워크 호출이라 느리다.
# st.cache_data 로 24시간(ttl) 동안 같은 곡 목록의 결과를 재사용한다.
# 인자를 tuple 로 받는 이유: 캐시는 인자를 '해시'해서 찾는데, list 는 해시할 수 없기 때문.
@st.cache_data(ttl=60 * 60 * 24, show_spinner=False)
def track_meta(track_ids: tuple[str, ...]) -> dict[str, dict]:
    # TrackMeta 객체를 dict 로 바꿔 돌려준다 (cache_data 는 복사 가능한 값이 안전하다)
    return {k: v.__dict__ for k, v in spotify.fetch_many(list(track_ids)).items()}


# ── 상황 칩 ────────────────────────────────────────
def render_chips(on_pick: Callable[[str], None]) -> None:
    """상황 칩 버튼 줄을 그린다. 칩을 누르면 on_pick(문장) 이 불린다 (app.py 의 queue_prompt)."""
    def _cb():
        # st.pills 의 key="chip" 이므로, 선택된 칩 이름은 st.session_state.chip 에 들어 있다.
        label = st.session_state.get("chip")
        if label:
            on_pick(CHIPS[label])
            # 선택 상태를 바로 해제 → 같은 칩을 다시 눌러도 또 동작하도록.
            # (위젯 값은 보통 직접 바꿀 수 없지만, 그 위젯 자신의 콜백 안에서는 바꿀 수 있다)
            st.session_state.chip = None

    # st.pills: 알약 모양 버튼 묶음. label_visibility="collapsed" → "상황 칩" 제목 글자는 숨긴다.
    st.pills("상황 칩", list(CHIPS), key="chip", on_change=_cb, label_visibility="collapsed")


# ── 'AI가 이렇게 이해했어요' 편집기 ──────────────────────
# 편집기에 보여 줄 특성 순서 (agent/schemas.py 의 AudioFeatures 8개)
EDITOR_FEATURES = [
    "energy", "valence", "danceability", "tempo",
    "acousticness", "instrumentalness", "speechiness", "loudness",
]
# 플레이리스트 재생 흐름 (agent/schemas.py 의 PlaylistFlow)
FLOW_KO = {"keep": "유지 (점수순)", "up": "점점 고조", "down": "점점 차분", "arc": "올라갔다 내려옴"}


def _level_slider(feature: str, profile: Any):
    """특성 하나를 '상관없음 / 매우 낮음 … 매우 높음' 단계 슬라이더로 그린다.

    profile.levels 에 없는 특성은 AI 가 지정하지 않은 것이라 '상관없음'(any)에서 시작한다.
    key 를 주지 않아서, 새 추천으로 profile 이 바뀌면 슬라이더도 새 값으로 다시 그려진다.
    """
    names = TEMPO_KO if feature == "tempo" else LEVEL_KO
    options = ["any", *LEVELS]
    current = profile.levels.get(feature)
    return st.select_slider(
        FEATURE_KO[feature], options,
        value=current if current in options else "any",
        format_func=lambda c: "상관없음" if c == "any" else names[c],
    )


def render_profile_editor(profile: Any, on_apply: Callable[[Any], None]) -> None:
    """AI 가 해석한 추천 조건(agent.profile_builder.RecommendationProfile)을 사용자가 직접 고치는 편집기.

    [다시 추천]을 누르면 고친 값을 반영한 새 프로필을 on_apply 로 넘긴다
    → app.py 의 on_profile_edit → 추천 엔진만 다시 실행 (LLM 호출 없음).

    고칠 수 있는 필드: levels, flow, by, reference_situation, length, allow_explicit
    (추천 엔진이 실제로 쓰는 값들. 감정·장르·아티스트는 엔진에 전달되지 않아 읽기 전용으로만 보여 준다)
    """
    # expander: 기본은 접혀 있고, 눌러서 펼친다
    with st.expander("🎛 추천 조건 변경하기", expanded=False):
        # AI 가 이해한 감정·상황 요약 (읽기 전용)
        info = [
            ("현재 감정", profile.current_emotion),
            ("원하는 분위기", profile.target_mood),
            ("상황", profile.situation),
            ("선호 장르", ", ".join(profile.preferred_genres)),
            ("제외 장르", ", ".join(profile.excluded_genres)),
            ("선호 아티스트", ", ".join(profile.preferred_artists)),
        ]
        lines = [f"- **{k}**: {v}" for k, v in info if v]
        if lines:
            st.markdown("\n".join(lines))

        # form: 슬라이더를 여러 개 움직이는 동안에는 rerun 하지 않고, 제출 버튼을 눌렀을 때 한 번에 반영
        # (form 이 없으면 슬라이더를 움직일 때마다 화면 전체가 다시 실행된다)
        with st.form("profile_form", border=False):
            # 특성 8개를 2열로 번갈아 배치 (짝수 번째 → 왼쪽, 홀수 번째 → 오른쪽)
            st.caption("음악 특성")
            p1, p2 = st.columns(2)
            levels_raw = {}
            for i, f in enumerate(EDITOR_FEATURES):
                with (p1 if i % 2 == 0 else p2):
                    levels_raw[f] = _level_slider(f, profile)

            # 재생 흐름과 그 기준 특성
            f1, f2 = st.columns(2)
            with f1:
                flow_opts = list(FLOW_KO)
                flow = st.selectbox(
                    "재생 흐름", flow_opts,
                    index=flow_opts.index(profile.flow) if profile.flow in flow_opts else 0,
                    format_func=lambda c: FLOW_KO[c],
                )
            with f2:
                by = st.selectbox(
                    "흐름 기준", EDITOR_FEATURES,
                    index=EDITOR_FEATURES.index(profile.by) if profile.by in EDITOR_FEATURES else 0,
                    format_func=lambda c: FEATURE_KO[c],
                )

            # 상황별 기본 특성: 고른 상황의 기본값 위에 위 슬라이더 값이 우선 적용된다
            ref_opts = ["none", *SITUATIONS]
            ref = st.selectbox(
                "상황별 기본값", ref_opts,
                index=ref_opts.index(profile.reference_situation)
                if profile.reference_situation in ref_opts else 0,
                format_func=lambda s: "사용 안 함" if s == "none" else SITUATION_KO[s],
                help="고른 상황의 기본 특성이 깔리고, 위에서 지정한 특성이 우선 적용돼요.",
            )

            length = st.slider("곡 수", 5, 40, int(profile.length))
            allow_explicit = st.toggle("선정적 표현이 있는 곡 포함", value=bool(profile.allow_explicit))

            # form_submit_button 은 눌린 실행에서만 True 를 돌려준다
            if st.form_submit_button("🔁 이 조건으로 다시 추천", width="stretch", type="primary"):
                on_apply(dataclasses.replace(
                    profile,
                    # "any" 는 지정 안 함이라 뺀다
                    levels={f: lv for f, lv in levels_raw.items() if lv != "any"},
                    flow=flow,
                    by=by,
                    reference_situation=None if ref == "none" else ref,
                    length=length,
                    allow_explicit=allow_explicit,
                ))


# ── 기분 흐름 그래프 ──────────────────────────────────
def render_flow_chart(tracks: pd.DataFrame) -> None:
    """곡 순서(x)별 에너지·밝기(y)를 그린다. 점선 = 목표, 실선+점 = 실제 고른 곡의 값.

    목표선과 실제선이 가까울수록 추천 엔진이 의도한 기분 흐름을 잘 따른 것이다.
    """
    # 곡 하나당 4줄(목표 에너지, 실제 에너지, 목표 밝기, 실제 밝기)로 펼쳐서
    # "구분" 열로 색을, "종류" 열로 점선/실선을 나눈다.
    rows = []
    for _, r in tracks.iterrows():
        label = f"{r['position']}. {r['track_name']} — {r['primary_artist']}"   # 마우스를 올리면 보이는 곡 이름
        rows += [
            {"곡 순서": r["position"], "값": r["target_energy"], "구분": "목표 에너지", "곡": label, "종류": "목표"},
            {"곡 순서": r["position"], "값": r["energy"], "구분": "에너지", "곡": label, "종류": "실제"},
            {"곡 순서": r["position"], "값": r["target_valence"], "구분": "목표 밝기", "곡": label, "종류": "목표"},
            {"곡 순서": r["position"], "값": r["valence"], "구분": "밝기", "곡": label, "종류": "실제"},
        ]
    data = pd.DataFrame(rows)
    # 0~1 값을 0~100(%)으로 바꿔서 그린다. 툴팁용 글자(예: "73%")도 따로 만든다.
    data["값"] = data["값"].astype(float) * 100
    data["퍼센트"] = data["값"].map(lambda v: "-" if pd.isna(v) else f"{v:.0f}%")
    # 색: 에너지 계열 = 주황/노랑, 밝기 계열 = 파랑/연파랑. 범례는 그래프 아래에.
    color = alt.Color("구분:N", scale=alt.Scale(
        domain=["에너지", "목표 에너지", "밝기", "목표 밝기"],
        range=["#e4572e", "#f3a712", "#4c6ef5", "#91a7ff"],
    ), legend=alt.Legend(orient="bottom", title=None))
    # 공통 설정(축, 색, 툴팁)을 base 로 만들고, 목표/실제를 각각 필터해 다른 선 모양으로 그린다.
    # ":Q" = 숫자(quantitative), ":N" = 범주(nominal)
    base = alt.Chart(data).encode(
        x=alt.X("곡 순서:Q", axis=alt.Axis(tickMinStep=1)),
        # y 축은 항상 0~100 으로 고정하고, 눈금에 % 를 붙인다
        y=alt.Y("값:Q", title="값 (%)", scale=alt.Scale(domain=[0, 100]),
                axis=alt.Axis(labelExpr="datum.value + '%'")),
        color=color,
        tooltip=["곡", "구분", alt.Tooltip("퍼센트:N", title="값")],
    )
    target = base.transform_filter("datum.종류 == '목표'").mark_line(strokeDash=[5, 4], strokeWidth=2)
    actual = base.transform_filter("datum.종류 == '실제'").mark_line(point=True, strokeWidth=2.5)
    # target + actual: 두 그래프를 겹쳐 그린다 (layer)
    st.altair_chart((target + actual).properties(height=240), width="stretch")


# ── 재생 (Spotify 임베드 + YouTube) ──────────────────────
_LISTEN_KO = {"Spotify": "Spotify에서 듣기", "YouTube": "YouTube에서 듣기"}

# 고른 듣기 버튼만 브랜드 색으로 (기본은 앱 강조색). 버튼 key 가 play_… / analysis_play_… 라서
# (주의: Streamlit 화면 구조에 기대는 CSS 라서, Streamlit 버전을 올리면 다시 확인해야 한다)
# Streamlit 이 붙여 주는 .st-key-…play_… 클래스로 범위를 좁힌다. 1번째 = Spotify, 2번째 = YouTube.
_LISTEN_CSS = (
    "<style>"
    # 고른 버튼에는 data-selected 속성이 붙는다 (Streamlit 1.67 선택 버튼)
    "[class*='st-key-'][class*='play_'] button:nth-child(1)[data-selected]"
    f"{{background:rgba(30,215,96,0.15);border-color:{SPOTIFY_GREEN};color:#117A37;}}"
    "[class*='st-key-'][class*='play_'] button:nth-child(2)[data-selected]"
    f"{{background:rgba(255,0,0,0.08);border-color:{YOUTUBE_RED};color:#CC0000;}}"
    "</style>"
)

# 누른 👍/👎 버튼: 앱 강조색(진한 빨강) 대신 연한 색으로. 누르면 type="primary" 가 되는 버튼을 key(like_/dis_)로 찾는다.
_FEEDBACK_CSS = (
    "<style>"
    "[class*='st-key-like_'] button[data-testid='stBaseButton-primary']"
    "{background:#E8F8EE;border:1px solid #1ED760;color:inherit;}"
    "[class*='st-key-like_'] button[data-testid='stBaseButton-primary']:hover"
    "{background:#D3F3DF;border-color:#1AA34A;color:inherit;}"
    "[class*='st-key-dis_'] button[data-testid='stBaseButton-primary']"
    "{background:#FDECEC;border:1px solid #F28B82;color:inherit;}"
    "[class*='st-key-dis_'] button[data-testid='stBaseButton-primary']:hover"
    "{background:#FAD9D7;border-color:#E06055;color:inherit;}"
    "</style>"
)


def _listen_choice(key: str) -> str | None:
    """[Spotify에서 듣기] [YouTube에서 듣기] 선택 버튼. 고른 값("Spotify"/"YouTube") 또는 None(닫힘).

    - 기본은 아무것도 고르지 않은 상태. 고른 버튼을 다시 누르면 닫힌다.
    - key: 곡마다 다른 값이어야 선택 상태가 곡별로 기억된다.
    버튼은 호출한 자리(예: 곡 정보 칸)에 그리고, 플레이어는 _render_listen_player 로 넓은 곳에 따로 그린다.
    """
    return st.segmented_control("듣기", list(_LISTEN_KO), format_func=lambda v: _LISTEN_KO[v],
                                key=key, label_visibility="collapsed")


def _render_listen_player(choice: str | None, row: pd.Series, meta: dict) -> None:
    """고른 플레이어 하나만 연다. 고른 쪽 코드만 실행된다.
    (st.tabs 는 숨은 탭도 매번 실행해서 YouTube 검색 쿼터를 쓰므로 쓰지 않는다)"""
    if choice == "Spotify":
        # Spotify 가 제공하는 임베드 플레이어를 iframe(페이지 속 작은 웹페이지)으로 넣는다
        st.iframe(meta.get("embed_url") or spotify.embed_url(row["track_id"]), height=80)
    elif choice == "YouTube":
        _render_youtube(row)


def _render_youtube(row: pd.Series) -> None:
    """YouTube 영상 + YouTube / YouTube Music 링크."""
    # YouTube API 키가 있으면 실제 영상을 찾고(resolve=True), 없으면 검색 링크만 만든다.
    # 영상 검색은 쿼터를 쓰므로 YouTube 를 골랐을 때만 여기서 호출된다.
    links = youtube.playback_links(row["track_name"], row["artists"], resolve=youtube.is_api_enabled())
    if links["resolved"]:
        st.video(links["watch_url"])
        st.caption(f"YouTube: {links['video'].title} · {links['video'].channel}")
    elif youtube.quota_blocked():
        # 쿼터 초과로 영상을 못 찾음 → 플레이어가 조용히 사라지면 버그처럼 보이므로 이유를 알린다
        st.caption("YouTube 하루 사용량을 다 써서 영상 대신 검색 결과로 열려요. (매일 오후 4~5시 초기화)")
    c1, c2 = st.columns(2)
    c1.link_button("▶ YouTube", links["watch_url"], width="stretch")
    c2.link_button("🎵 YouTube Music", links["music_url"], width="stretch")


# ── 곡 카드 ─────────────────────────────────────────
def render_track_cards(tracks: pd.DataFrame, liked: set[str], disliked: set[str],
                       on_feedback: Callable[[str, bool], None]) -> None:
    """플레이리스트 곡 목록을 👍/👎 버튼이 있는 카드로 그린다.

    on_feedback(track_id, liked): 👍(True) / 👎(False) 를 눌렀을 때 불리는 콜백 (app.py 의 on_feedback)

    TODO(추천 엔진 팀 recommendation/ + ML 팀 machine_learning/): tracks 에 필요한 열
      필수: position, track_id, track_name, artists(';' 구분), primary_artist,
            mood_name(분위기 군집 이름), energy, valence
      선택: why(추천 이유 문장)
    """
    st.html(_LISTEN_CSS + _FEEDBACK_CSS)   # 듣기·👍👎 버튼 색 (카드마다가 아니라 한 번만)
    # 앨범 사진 등을 한 번에(병렬로) 가져온다. 캐시되어 두 번째부터는 즉시.
    metas = track_meta(tuple(tracks["track_id"]))
    for _, r in tracks.iterrows():
        tid = r["track_id"]
        # 정보를 못 가져온 경우를 대비한 기본값.
        meta = metas.get(tid) or {"image_url": None, "spotify_url": spotify.track_url(tid),
                                  "embed_url": spotify.embed_url(tid)}
        # border=True: 테두리 있는 상자 = 카드 한 장
        with st.container(border=True):
            # 카드 안을 [사진 | 정보 | 버튼] 세 칸으로. vertical_alignment="center" → 세로 가운데 정렬
            c_img, c_info, c_act = st.columns([1.1, 4, 1.3], vertical_alignment="center")
            c_img.image(meta.get("image_url") or PLACEHOLDER_IMG, width="stretch")
            with c_info:
                # 마크다운 줄 끝의 공백 두 칸("  ") + \n = 줄바꿈
                st.markdown(f"**{int(r['position'])}. {r['track_name']}**  \n{r['artists'].replace(';', ', ')}")
                # 태그: 분위기 군집(뱃지로 강조) · 에너지 · 밝기 (기분 흐름 그래프와 같은 % 단위)
                #       뱃지는 그 자체로 구분되므로 뒤에 · 없이 띄어쓰기만 둔다
                badge = f":blue-badge[{r['mood_name']}] " if r["mood_name"] else ""
                st.caption(badge + f"에너지 {r['energy'] * 100:.0f}% · 밝기 {r['valence'] * 100:.0f}%")
                # 추천 엔진이 만든 추천 이유 (예: "휴식 적합도 39% · 목표 분위기 일치 96%")
                if isinstance(r.get("why"), str) and r["why"].strip():
                    st.caption(f"💡 {r['why']}")
                # 듣기 버튼은 곡 정보 바로 아래 (선택 상태는 key 로 곡마다 기억된다)
                choice = _listen_choice(key=f"play_{tid}")
            with c_act:
                # 👍/👎 버튼: 눌리면 on_feedback(tid, True/False) 가 콜백으로 실행된다.
                # 이미 누른 상태면 type="primary"(강조 색)로 보여 준다.
                b1, b2 = st.columns(2)
                b1.button("👍", key=f"like_{tid}", help="다음 추천에도 남아요",
                          on_click=on_feedback, args=(tid, True),
                          type="primary" if tid in liked else "secondary", width="stretch")
                b2.button("👎", key=f"dis_{tid}", help="다음 추천에서 빠져요",
                          on_click=on_feedback, args=(tid, False),
                          type="primary" if tid in disliked else "secondary", width="stretch")
            # 플레이어는 칸 밖(카드 전체 폭)에 연다 → 좁은 칸에 갇히지 않는다
            _render_listen_player(choice, r, meta)


# ── 곡 분석 카드 ─────────────────────────────────────
def render_track_analysis(analysis: dict, key: str) -> None:
    """대화 말풍선 아래의 곡 분석 결과 카드 (recommendation.tools.analyze_track 결과).

    analysis 에서 읽는 값: found, message, track{track_id, track_name, artists, album_name, genres},
                          cluster_name, features{특성: {percentile, level}}, highlights
    key: 같은 곡을 여러 번 분석해도 재생 토글이 겹치지 않도록 말풍선마다 다른 값 (app.py 가 넘김)

    특성 막대는 원래 값이 아니라 '전체 곡 중 위치'(percentile)로 그린다.
    템포(BPM)·음량(dB)처럼 단위가 제각각이라, 위치로 그려야 8개를 같은 기준으로 비교할 수 있다.
    """
    if not analysis.get("found"):
        # 엔진 문장("'제목' 곡을 카탈로그에서 찾지 못했습니다")은 말투가 달라서, 제목만 꺼내 앱 말투로 다시 쓴다
        m = re.search(r"'(.+?)'", analysis.get("message") or "")
        target = f"'{m.group(1)}' 곡은" if m else "이 곡은"
        st.caption(f"{target} 아직 분석할 수 없어요. 제목이나 아티스트 이름을 다시 확인해 주세요.")
        return

    t = analysis["track"]
    tid = t["track_id"]
    meta = track_meta((tid,)).get(tid) or {"image_url": None, "spotify_url": spotify.track_url(tid),
                                           "embed_url": spotify.embed_url(tid)}

    with st.expander(f"🎧 {t['track_name']} 분석", expanded=True):
        # 위쪽: 곡 카드와 같은 모양 [사진 | 제목·아티스트·태그]
        c_img, c_info = st.columns([1, 3], vertical_alignment="center")
        c_img.image(meta.get("image_url") or PLACEHOLDER_IMG, width="stretch")
        with c_info:
            artists = t["artists"].replace(";", ", ")
            st.markdown(f"**{t['track_name']}**  \n{artists} · 앨범 {t['album_name']}")
            cluster = analysis.get("cluster_name", "")
            badge = f":blue-badge[{cluster}] " if cluster else ""   # 뱃지 뒤에는 · 없이 띄어쓰기만
            st.caption((badge + " · ".join(t.get("genres", []))).strip())

        # 두드러진 특징 (최대 4개)
        if analysis.get("highlights"):
            st.markdown("✨ " + " · ".join(analysis["highlights"]))

        # 특성 8개: [이름 | 막대 | 단계]. 막대 = 전체 곡 중 위치(백분위)
        features = analysis.get("features", {})
        for f in EDITOR_FEATURES:
            if f not in features:
                continue
            info = features[f]
            names = TEMPO_KO if f == "tempo" else LEVEL_KO
            c1, c2, c3 = st.columns([1.3, 3, 1.1], vertical_alignment="center")
            c1.caption(FEATURE_KO[f].split("(")[0])   # "템포(BPM)" → "템포" (막대는 단위가 아니라 위치라서)
            c2.progress(min(1.0, max(0.0, float(info.get("percentile", 0)))))
            c3.caption(names.get(info.get("level"), ""))

        # 곡 카드와 같은 듣기 ([Spotify] [YouTube] 중 하나)
        row = pd.Series({"track_id": tid, "track_name": t["track_name"], "artists": t["artists"]})
        st.html(_LISTEN_CSS)   # 듣기 버튼 색 (곡 카드가 없는 화면에서도 적용되게)
        _render_listen_player(_listen_choice(key=f"analysis_play_{key}_{tid}"), row, meta)
