"""결과 화면 컴포넌트.

곡 카드(앨범 사진) · 스포티파이 플레이어 · YouTube 재생 · 기분 흐름 그래프 ·
'AI가 이렇게 이해했어요' 슬라이더 · 좋아요/싫어요 피드백

[이 파일의 역할]
app.py 가 "무엇을 어디에 그릴지"를 정한다면, 이 파일은 "각 조각을 어떻게 그릴지"를 담는다.
모든 함수는 render_ 로 시작하고, 호출된 위치(컬럼, 컨테이너, 말풍선 안 등)에 화면 요소를 그린다.
"""
from __future__ import annotations

import copy
import dataclasses
from typing import Any, Callable

import altair as alt     # 그래프 라이브러리 (Streamlit 에 기본 포함)
import pandas as pd
import streamlit as st

from config import SITUATION_KO, SITUATIONS
from services import spotify, youtube

# ── 추천 조건 편집기 표시용 값 ─────────────────────────────
# 단계 → 숫자 기준은 ML 팀의 models/feature_levels.json (machine_learning/features.py 의
# build_feature_levels: 카탈로그 분위수 0~10/10~35/35~65/65~90/90~100% 구간의 중앙값)이다.
# 화면은 이 파일을 직접 읽지 않고 catalog.feature_levels 로 받는다 (docs/FRONTEND.md 8-2).
LEVELS = ["very_low", "low", "mid", "high", "very_high"]   # features.LEVEL_BANDS 와 같은 순서
LEVEL_KO = {"very_low": "매우 낮음", "low": "낮음", "mid": "중간", "high": "높음", "very_high": "매우 높음"}
TEMPO_KO = {"very_low": "매우 느림", "low": "느림", "mid": "보통", "high": "빠름", "very_high": "매우 빠름"}
FEATURE_KO = {
    "energy": "에너지", "valence": "밝기", "danceability": "춤추기 좋음", "acousticness": "어쿠스틱",
    "instrumentalness": "연주곡", "speechiness": "말/랩", "tempo": "템포(BPM)", "loudness": "음량(dB)",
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


def _with_changes(profile: Any, **changes) -> Any:
    """추천 조건에서 바뀐 '새' 추천 조건을 만든다 (원본은 그대로).

    추천 조건 클래스 이름을 몰라도 되도록, dataclass 면 dataclasses.replace,
    아니면 복사본에 값을 덮어쓴다. 편집기에 없는 필드(장르 등)는 원래 값이 그대로 남는다.
    """
    if dataclasses.is_dataclass(profile) and not isinstance(profile, type):
        return dataclasses.replace(profile, **changes)
    new = copy.copy(profile)
    for k, v in changes.items():
        setattr(new, k, v)
    return new

# 앨범 사진이 없을 때 대신 보여 줄 회색 이미지 (가운데 ♪ 표시)
PLACEHOLDER_IMG = "https://placehold.co/300x300/1e1e1e/8a8a8a?text=%E2%99%AA"

# 상황 칩: {화면에 보이는 버튼 이름: 눌렀을 때 채팅으로 보낼 문장}
# 새 칩을 추가하려면 여기에 한 줄만 넣으면 된다.
CHIPS = {
    "🌧 비 오는 퇴근길": "비 오는 퇴근길인데 지쳤어. 집 갈 때쯤엔 기운 났으면 좋겠어",
    "📚 집중 공부": "시험 공부해야 하는데 가사 없는 음악으로 집중하고 싶어",
    "🌙 잠들기 전": "잠들기 전에 마음을 천천히 가라앉히고 싶어",
    "🎉 파티 시작": "친구들이랑 파티 시작! 점점 더 신나게 달리고 싶어",
    "☕ 여유로운 오후": "주말 오후 카페에서 여유롭게 쉬고 있어",
    "🏃 운동": "러닝하러 나가. 템포 빠르고 힘 나는 곡으로",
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
def _pref_slider(label: str, feature: str, profile: Any, levels: dict | None, key: str):
    """선호 특성 하나를 '상관없음 / 매우 낮음 … 매우 높음' 단계 슬라이더로 그린다.

    내부 값은 "any", "low", "high" 같은 코드이고, format_func 로 한국어 이름을 보여 준다.
    현재 추천 조건의 숫자 값(예: 0.70)은 목표값이 가장 가까운 단계(high)로 바꿔 초기 위치로 쓴다.
    """
    opts = level_options(feature, levels)
    options = ["any", *(code for code, _, _ in opts)]
    names = {"any": "상관없음", **{code: name for code, _, name in opts}}
    current = value_to_level(feature, profile.prefs.get(feature), levels) or "any"
    return st.select_slider(label, options, value=current, format_func=names.get, key=key)


def render_profile_editor(profile: Any, catalog, on_apply: Callable[[Any], None]) -> None:
    """AI 가 해석한 추천 조건을 사용자가 직접 고치는 편집기.

    [다시 추천]을 누르면 고친 값을 반영한 새 추천 조건을 on_apply 로 넘긴다
    → app.py 의 on_profile_edit → 추천 엔진만 다시 실행 (LLM 호출 없음).

    profile 에서 읽는 필드: situation, start_energy, start_valence, end_energy, end_valence,
                           prefs{특성: 값}, mood_clusters[군집 번호], length
    catalog 에서 읽는 값: cluster_names({번호: 이름}), feature_levels(없으면 대략값)
    """
    levels = getattr(catalog, "feature_levels", None)   # models/feature_levels.json 내용
    # expander: 기본은 접혀 있고, 눌러서 펼친다
    with st.expander("🧠 AI가 이렇게 이해했어요 — 직접 수정", expanded=False):
        # form: 슬라이더를 여러 개 움직이는 동안에는 rerun 하지 않고, 제출 버튼을 눌렀을 때 한 번에 반영
        # (form 이 없으면 슬라이더를 움직일 때마다 화면 전체가 다시 실행된다)
        with st.form("profile_form", border=False):
            # 상황 선택: "none" 은 '지정 안 함'
            sit_opts = ["none", *SITUATIONS]
            situation = st.selectbox(
                "상황", sit_opts, index=sit_opts.index(profile.situation or "none"),
                format_func=lambda s: "지정 안 함" if s == "none" else SITUATION_KO[s],
            )
            # 시작 / 끝을 두 칸으로 나란히: 기분 흐름은 '시작 → 끝'으로 정의된다
            c1, c2 = st.columns(2)
            with c1:
                st.caption("▶ 시작")
                # st.slider(이름, 최소, 최대, 현재값, 간격)
                se = st.slider("시작 에너지", 0.0, 1.0, float(profile.start_energy), 0.05)
                sv = st.slider("시작 밝기", 0.0, 1.0, float(profile.start_valence), 0.05)
            with c2:
                st.caption("■ 끝")
                ee = st.slider("끝 에너지", 0.0, 1.0, float(profile.end_energy), 0.05)
                ev = st.slider("끝 밝기", 0.0, 1.0, float(profile.end_valence), 0.05)

            # 선호 특성 4개를 2열로 번갈아 배치 (짝수 번째 → 왼쪽, 홀수 번째 → 오른쪽)
            st.caption("선호 특성")
            p1, p2 = st.columns(2)
            prefs_raw = {}
            for i, f in enumerate(["acousticness", "instrumentalness", "danceability", "tempo"]):
                with (p1 if i % 2 == 0 else p2):
                    prefs_raw[f] = _pref_slider(FEATURE_KO[f], f, profile, levels, f"pref_{f}")

            # 분위기 군집: 군집 번호 대신 사람이 붙인 이름으로 고르게 한다
            mood_names = list(catalog.cluster_names.values())
            moods = st.multiselect(
                "선호 분위기 군집", mood_names,
                default=[catalog.cluster_names[c] for c in profile.mood_clusters],
            )
            length = st.slider("곡 수", 5, 40, int(profile.length))

            # form_submit_button 은 눌린 실행에서만 True 를 돌려준다
            if st.form_submit_button("🔁 이 설정으로 다시 추천", width="stretch", type="primary"):
                # 단계 값("high" 등) → 숫자 값으로 바꿔 prefs 를 만든다. "any" 는 선호 없음이라 뺀다.
                # 숫자는 AI 쪽 level_to_value() 와 같은 표(feature_levels)의 목표값을 쓴다.
                prefs = {}
                for f, lv in prefs_raw.items():
                    if lv == "any":
                        continue
                    # 레벨을 바꾸지 않았으면 피드백으로 미세조정된 숫자값을 유지
                    # 예) 👍로 0.706 → 0.74 가 됐는데 슬라이더는 여전히 '높음'이면 0.74 를 그대로 둔다
                    old = profile.prefs.get(f)
                    same = old is not None and value_to_level(f, old, levels) == lv
                    prefs[f] = old if same else feature_level_values(f, levels)[lv]
                # 군집 이름 → 번호 (cluster_names 를 뒤집어 만든다)
                name_to_id = {name: i for i, name in catalog.cluster_names.items()}
                on_apply(_with_changes(
                    profile,
                    situation=None if situation == "none" else situation,
                    start_energy=se, start_valence=sv, end_energy=ee, end_valence=ev,
                    prefs=prefs, mood_clusters=[name_to_id[m] for m in moods], length=length,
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
    # 색: 에너지 계열 = 주황/노랑, 밝기 계열 = 파랑/연파랑. 범례는 그래프 아래에.
    color = alt.Color("구분:N", scale=alt.Scale(
        domain=["에너지", "목표 에너지", "밝기", "목표 밝기"],
        range=["#e4572e", "#f3a712", "#4c6ef5", "#91a7ff"],
    ), legend=alt.Legend(orient="bottom", title=None))
    # 공통 설정(축, 색, 툴팁)을 base 로 만들고, 목표/실제를 각각 필터해 다른 선 모양으로 그린다.
    # ":Q" = 숫자(quantitative), ":N" = 범주(nominal)
    base = alt.Chart(data).encode(
        x=alt.X("곡 순서:Q", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("값:Q", scale=alt.Scale(domain=[0, 1])),     # y 축은 항상 0~1 로 고정
        color=color,
        tooltip=["곡", "구분", alt.Tooltip("값:Q", format=".2f")],
    )
    target = base.transform_filter("datum.종류 == '목표'").mark_line(strokeDash=[5, 4], strokeWidth=2)
    actual = base.transform_filter("datum.종류 == '실제'").mark_line(point=True, strokeWidth=2.5)
    # target + actual: 두 그래프를 겹쳐 그린다 (layer)
    st.altair_chart((target + actual).properties(height=240), width="stretch")


# ── 재생 (Spotify 임베드 + YouTube) ──────────────────────
def _render_player(row: pd.Series, meta: dict) -> None:
    """곡 카드의 [▶ 재생] 토글을 켰을 때 보이는 플레이어."""
    if meta.get("embed_url"):
        # Spotify 가 제공하는 임베드 플레이어를 iframe(페이지 속 작은 웹페이지)으로 넣는다
        st.iframe(meta["embed_url"], height=80)
    # YouTube API 키가 있으면 실제 영상을 찾고(resolve=True), 없으면 검색 링크만 만든다.
    # 영상 검색은 쿼터를 쓰므로 토글을 켰을 때만 여기서 호출된다.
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
            c_img, c_info, c_act = st.columns([1.1, 4, 1.6], vertical_alignment="center")
            c_img.image(meta.get("image_url") or PLACEHOLDER_IMG, width="stretch")
            with c_info:
                # 마크다운 줄 끝의 공백 두 칸("  ") + \n = 줄바꿈
                st.markdown(f"**{int(r['position'])}. {r['track_name']}**  \n{r['artists'].replace(';', ', ')}")
                # 작은 회색 글씨 태그들: 분위기 군집 · 에너지 · 밝기
                tags = [f"`{r['mood_name']}`", f"에너지 {r['energy']:.2f}", f"밝기 {r['valence']:.2f}"]
                st.caption(" · ".join(tags))
                # 추천 엔진이 만든 추천 이유 (예: "휴식 적합도 39% · 목표 분위기 일치 96%")
                if isinstance(r.get("why"), str):
                    st.caption(f"💡 {r['why']}")
            with c_act:
                # 👍/👎 버튼: 눌리면 on_feedback(tid, True/False) 가 콜백으로 실행된다.
                # 이미 누른 상태면 type="primary"(강조 색)로 보여 준다.
                b1, b2 = st.columns(2)
                b1.button("👍", key=f"like_{tid}", on_click=on_feedback, args=(tid, True),
                          type="primary" if tid in liked else "secondary", width="stretch")
                b2.button("👎", key=f"dis_{tid}", on_click=on_feedback, args=(tid, False),
                          type="primary" if tid in disliked else "secondary", width="stretch")
            # 토글은 켜고 끈 상태가 key 로 기억된다 → 켜 둔 곡은 rerun 후에도 플레이어가 열려 있다
            if st.toggle("▶ 이 곡 재생", key=f"play_{tid}"):
                _render_player(r, meta)
