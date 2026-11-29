import json
from dataclasses import dataclass, field

from agent.schemas import IntentAnalysis
from machine_learning.features import MODELS_DIR, level_to_value


@dataclass
class RecommendationProfile:
    situation: str | None
    situation_text: str

    # 플레이리스트의 분위기 변화
    start_energy: float
    end_energy: float
    start_valence: float
    end_valence: float

    # 추천곡 수
    length: int

    # 오디오 피처 및 음악 선호 조건
    prefs: dict[str, float] = field(default_factory=dict)
    mood_clusters: list[int] = field(default_factory=list)
    genres: list[str] = field(default_factory=list)
    excluded_genres: list[str] = field(default_factory=list)
    preferred_artists: list[str] = field(default_factory=list)
    exclude_explicit: bool | None = None


def convert_audio_features(analysis: IntentAnalysis) -> dict[str, float]:
    """오디오 피처 단계값을 실제 수치로 변환한다."""
    features = {}

    for feature, level in analysis.audio_features.model_dump().items():
        if level is not None:
            features[feature] = level_to_value(feature, level)

    return features


def load_situation_profile(situation: str | None) -> dict[str, float]:
    """상황별 오디오 피처 중앙값을 불러온다."""
    if situation is None:
        return {}

    path = MODELS_DIR / "situation_profiles.json"

    with path.open("r", encoding="utf-8") as f:
        profiles = json.load(f)

    return profiles[situation]["median"].copy()


def merge_audio_features(analysis: IntentAnalysis) -> dict[str, float]:
    """상황 참고 수치와 사용자 선호 수치를 결합한다."""
    features = load_situation_profile(analysis.reference_situation)
    user_features = convert_audio_features(analysis)

    # 사용자가 직접 요청한 음악 특성을 우선 적용
    features.update(user_features)

    return features


def build_profile(
    analysis: IntentAnalysis,
    default_length: int = 15
) -> RecommendationProfile:
    """사용자 의도 분석 결과를 추천 목표 프로필로 변환한다."""
    features = merge_audio_features(analysis)

    # 에너지와 밝기가 지정되지 않았다면 데이터 기반 중간값 사용
    energy = features.pop("energy", None)
    valence = features.pop("valence", None)

    if energy is None:
        energy = level_to_value("energy", "mid")

    if valence is None:
        valence = level_to_value("valence", "mid")

    # 추천곡 수 설정 및 범위 제한
    length = analysis.track_count

    if length is None:
        length = default_length

    length = max(5, min(40, length))

    return RecommendationProfile(
        situation=analysis.reference_situation,
        situation_text=analysis.situation or "",
        start_energy=energy,
        end_energy=energy,
        start_valence=valence,
        end_valence=valence,
        length=length,
        prefs=features,
        genres=analysis.preferred_genres.copy(),
        excluded_genres=analysis.excluded_genres.copy(),
        preferred_artists=analysis.preferred_artists.copy(),
        exclude_explicit=analysis.exclude_explicit,
    )
