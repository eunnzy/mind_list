"""
GPT가 반환하는 데이터의 구조, 자료형 및 허용값을 정의한다.
Literal을 사용하여 각 항목의 허용값을 제한하고,
Pydantic을 사용하여 데이터 구조 정의 및 유효성 검증을 수행한다.
"""

from typing import Literal
from pydantic import BaseModel


# 사용자 의도 유형
IntentType = Literal[
    "recommend_playlist",   # 플레이리스트 추천
    "reroll_playlist",      # 기존 조건으로 다시 추천
    "replace_track",        # 특정 곡 교체
    "find_similar_tracks",   # 유사곡 추천
    "request_track",        # 특정 곡 자체 요청
    "analyze_track",        # 곡 분석
    "search_info",          # 음악 정보 검색
    "clarify",              # 추가 질문 및 감정 기반 대화
    "service_help",         # 서비스 기능 및 사용 방법 안내
    "unknown"               # 지원하지 않는 요청
]


# 오디오 피처 단계
FeatureLevel = Literal[
    "very_low",
    "low",
    "mid",
    "high",
    "very_high"
]


# 상황 참고 프로필
ReferenceSituation = Literal[
    "sleep",
    "study",
    "party",
    "chill"
]


# 플레이리스트 재생 흐름
PlaylistFlow = Literal[
    "keep",
    "up",
    "down",
    "arc"
]


# 플레이리스트 흐름 기준 오디오 피처
FlowFeature = Literal[
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "tempo",
    "loudness"
]


# 오디오 피처별 목표 수준
class AudioFeatures(BaseModel):
    danceability: FeatureLevel | None
    energy: FeatureLevel | None
    valence: FeatureLevel | None
    acousticness: FeatureLevel | None
    instrumentalness: FeatureLevel | None
    speechiness: FeatureLevel | None
    tempo: FeatureLevel | None
    loudness: FeatureLevel | None

# 사용자 의도 분석 결과
class IntentAnalysis(BaseModel):

    # 사용자 의도 및 상황 정보
    intent: IntentType
    current_emotion: str | None
    situation: str | None
    reference_situation: ReferenceSituation | None
    target_mood: str | None

    # 오디오 피처
    audio_features: AudioFeatures

    # 추천 조건
    preferred_genres: list[str]
    excluded_genres: list[str]
    preferred_artists: list[str]
    track_count: int | None
    exclude_explicit: bool | None

    # 플레이리스트 재생 흐름
    flow: PlaylistFlow | None
    by: FlowFeature | None

    # 교체할 곡 번호 (1번부터 시작)
    replace_positions: list[int]

    # 특정 곡 요청 정보
    track_name: str | None = None
    artist: str | None = None