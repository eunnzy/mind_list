"""목표 프로필 수치 변환: 단계(very_low ~ very_high) -> 8차원 목표 벡터."""
from functools import lru_cache

from machine_learning.data import load_catalog
from machine_learning.features import FEATURES, fill_target, level_to_value, level_range


@lru_cache(maxsize=1)
def _catalog_medians() -> dict:
    """단계가 안 주어진 피처에 쓸 기본값 (카탈로그 중앙값)."""
    cat = load_catalog()
    return {f: float(cat[f].median()) for f in FEATURES}


def build_target_profile(levels: dict) -> dict:
    """
    levels 예: {"energy": "low", "valence": "low", "tempo": "slow"}
    반환:
      target: 피처 8개 전부의 목표값 (scale()에 바로 넣을 수 있음)
      ranges: 단계가 주어진 피처의 (하한, 상한) - 후보곡 필터링용
    """
    # 단계가 없는 피처는 주어진 단계에 맞는 곡들의 중앙값으로 채움 (A파트 fill_target)
    # 예: energy=low만 오면 acousticness·loudness도 잔잔한 곡 쪽으로 (전체 중앙값이면 평범한 팝이 목표가 됨)
    unknown = [f for f in levels if f not in FEATURES]
    if unknown:
        raise ValueError(f"알 수 없는 피처: {unknown[0]}")
    target = fill_target(levels)
    ranges = {}

    for feature, level in levels.items():
        if feature not in FEATURES:
            raise ValueError(f"알 수 없는 피처: {feature}")
        target[feature] = level_to_value(feature, level)
        ranges[feature] = level_range(feature, level)

    return {"target": target, "ranges": ranges}


if __name__ == "__main__":
    result = build_target_profile({"energy": "low", "valence": "low", "tempo": "slow"})
    print(result)