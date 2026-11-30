"""후보곡 필터링: 목표 범위에 맞는 곡만 추린다."""
import pandas as pd

from machine_learning.data import load_catalog


def filter_candidates(
    ranges: dict,
    *,
    min_popularity: int = 0,
    allow_explicit: bool = True,
    min_candidates: int = 100,
    catalog: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    ranges: build_target_profile()가 돌려준 {"energy": (하한, 상한), ...}
    min_popularity: 이 값 미만의 인기도 곡은 제외
    allow_explicit: False면 욕설·선정적 표시가 붙은 곡 제외
    min_candidates: 조건을 다 만족하는 곡이 이보다 적으면 조건을 완화해서 채움
    catalog: 테스트용. 없으면 실제 카탈로그를 불러옴
    """
    cat = load_catalog() if catalog is None else catalog

    # 1) 기본 조건 (인기도, 욕설 표시)
    mask = cat["popularity"] >= min_popularity
    if not allow_explicit:
        mask &= ~cat["explicit"].astype(bool)
    base = cat[mask]

    if not ranges:
        return base

    # 2) 곡마다 "몇 개의 범위를 만족하는지" 센다
    hits = sum(
        base[feature].between(low, high).astype(int)
        for feature, (low, high) in ranges.items()
    )

    # 3) 전부 만족하는 곡이 충분하면 그대로 반환
    full = base[hits == len(ranges)]
    if len(full) >= min_candidates:
        return full

    # 4) 너무 적으면 "많이 만족하는 순, 인기 순"으로 채움 (조건 완화)
    return (
        base.assign(_hits=hits)
        .sort_values(["_hits", "popularity"], ascending=False)
        .head(min_candidates)
        .drop(columns="_hits")
    )


if __name__ == "__main__":
    from recommendation.profile import build_target_profile

    profile = build_target_profile({"energy": "low", "valence": "low", "tempo": "slow"})
    result = filter_candidates(profile["ranges"])
    print(f"후보곡 {len(result):,}곡")
    print(result[["track_name", "artists", "energy", "valence", "tempo"]].head(10))