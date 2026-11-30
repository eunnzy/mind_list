from dataclasses import dataclass, field
from agent.schemas import IntentAnalysis, PlaylistFlow, FlowFeature


@dataclass
class RecommendationProfile:
    # 음악 특성 단계
    levels: dict[str, str]

    # 추천곡 수
    length: int

    # 감정 및 상황 정보
    current_emotion: str | None = None
    target_mood: str | None = None
    situation: str | None = None
    reference_situation: str | None = None

    # 사용자 음악 선호 조건
    preferred_genres: list[str] = field(default_factory=list)
    excluded_genres: list[str] = field(default_factory=list)
    preferred_artists: list[str] = field(default_factory=list)

    # 추천 옵션
    allow_explicit: bool = True
    flow: PlaylistFlow = "keep"
    by: FlowFeature = "energy"


def extract_audio_levels(
    analysis: IntentAnalysis
) -> dict[str, str]:
    """의도 분석 결과에서 지정된 음악 특성 단계만 추출한다."""

    return {
        feature: level
        for feature, level in analysis.audio_features.model_dump().items()
        if level is not None
    }


def build_profile(
    analysis: IntentAnalysis,
    default_length: int = 15
) -> RecommendationProfile:
    """의도 분석 결과를 추천 엔진 연동용 프로필로 변환한다."""

    levels = extract_audio_levels(analysis)

    # 추천곡 수 설정
    length = analysis.track_count

    if length is None:
        length = default_length

    length = max(5, min(40, length))

    return RecommendationProfile(
        levels=levels,
        length=length,
        current_emotion=analysis.current_emotion,
        target_mood=analysis.target_mood,
        situation=analysis.situation,
        reference_situation=analysis.reference_situation,
        preferred_genres=analysis.preferred_genres.copy(),
        excluded_genres=analysis.excluded_genres.copy(),
        preferred_artists=analysis.preferred_artists.copy(),
        allow_explicit=not analysis.exclude_explicit,
        flow=analysis.flow or "keep",
        by=analysis.by or "energy",
    )