"""
    GPT가 반환하는 데이터의 구조, 자료형 및 허용값을 정의한다.
    Literal을 사용하여 각 항목의 허용값을 제한하고,
    Pydantic을 사용하여 데이터 구조 정의 및 유효성 검증을 수행한다.
"""
from typing import Literal
from pydantic import BaseModel

# 사용자 의도 유형
IntentType = Literal[
    "recommend_playlist",       # 추천
    "find_similar_tracks",  # 유사곡
    "analyze_track",       # 곡 분석
    "search_info",          # web search 
    "unknown"               # 미정의    
]

# 오디오 피처 단계
FeatureLevel = Literal[
    "very_low",         # 매우 낮음
    "low",              # 낮음
    "mid",              # 보통
    "high",             # 높음
    "very_high"         # 매우 높음
]

# 상황 참고 프로필
ReferenceSituation = Literal[
    "sleep",            # 수면, 취침
    "study",            # 공부, 집중
    "party",            # 파티, 모임
    "chill"             # 휴식, 여유
]

# 플레이리스트 재생 흐름
PlaylistFlow = Literal[
    "keep",     # 기존 추천 순서 유지
    "up",       # 점점 에너지 증가
    "down",     # 점점 에너지 감소
    "arc"       # 중간에 에너지가 높아지는 흐름
]

# 분위기 변화 기준 오디오 피처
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

# 오디오 피처별 목표 수준을 정의하는 데이터 모델 
class AudioFeatures(BaseModel):
    danceability: FeatureLevel | None
    energy: FeatureLevel | None
    valence: FeatureLevel | None
    acousticness: FeatureLevel | None
    instrumentalness: FeatureLevel | None
    speechiness: FeatureLevel | None
    tempo: FeatureLevel | None
    loudness: FeatureLevel | None


# 사용자 의도 분석 결과 및 목표 프로필 데이터
class IntentAnalysis(BaseModel):
    # 사용자 의도 상황 정보 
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