"""추천 점수 계산: 후보곡이 목표 프로필과 얼마나 가까운지 점수를 매긴다."""
import numpy as np
import pandas as pd

from machine_learning.features import FEATURES, scale

# 목표와 같은 K-means 군집 곡에 더하는 점수 (근거: models/recommend_eval.json)
CLUSTER_BONUS = 0.05 # 0이면 기존과 같음


def _cluster_match(candidates: pd.DataFrame, profile: dict) -> np.ndarray | None:
    if "cluster_id" not in candidates.columns:
        return None
    affinity = profile.get("cluster_affinity")
    if affinity is None:
        from machine_learning.clusters import cluster_affinity
        affinity = cluster_affinity(profile["target"])
    affinity = np.asarray(affinity, dtype=float)
    ids = candidates["cluster_id"].to_numpy().astype(int)
    valid = (ids >= 0) & (ids < len(affinity))
    return np.where(valid, affinity[np.clip(ids, 0, len(affinity) - 1)], 0.0)


def score_candidates(
    candidates: pd.DataFrame,
    profile: dict,
    *,
    popularity_weight: float = 0.2,
    cluster_bonus: float | None = None,
) -> pd.DataFrame:
    """
    candidates: filter_candidates()가 돌려준 후보곡
    profile: build_target_profile()가 돌려준 {"target": ..., "ranges": ...}
    popularity_weight: 최종 점수에서 인기도가 차지하는 비율 (0~1)
    cluster_bonus: 목표 군집 곡 가산점 (기본 CLUSTER_BONUS, 0이면 미사용)

    반환: 후보곡 + 아래 컬럼을 붙이고 score 높은 순으로 정렬
      distance        표준화 공간에서 목표와의 거리 (작을수록 비슷)
      similarity      0~1 유사도
      condition_rate  목표 범위를 만족한 피처의 비율 (0~1)
      cluster_match   곡의 군집이 목표 군집과 맞는 정도 (0~1)
      score           최종 점수 (0~1)
    """
    if not 0 <= popularity_weight <= 1:
        raise ValueError("popularity_weight는 0~1 사이여야 합니다")
    cluster_bonus = CLUSTER_BONUS if cluster_bonus is None else cluster_bonus
    if not 0 <= cluster_bonus <= 1:
        raise ValueError("cluster_bonus는 0~1 사이여야 합니다")

    if candidates.empty:
        return candidates.assign(distance=[], similarity=[], condition_rate=[], score=[])

    # 1) 표준화한 뒤 목표와의 거리 계산
    X = np.asarray(scale(candidates))
    t = np.asarray(scale(profile["target"])).reshape(1, -1)
    distance = np.linalg.norm(X - t, axis=1)

    # 2) 거리 -> 0~1 유사도
    similarity = 1.0 / (1.0 + distance)

    # 3) 조건 충족률: 목표 범위를 만족한 피처의 비율
    ranges = profile.get("ranges") or {}
    if ranges:
        hits = sum(
            candidates[feature].between(low, high).astype(int).to_numpy()
            for feature, (low, high) in ranges.items()
        )
        condition_rate = hits / len(ranges)
    else:
        condition_rate = np.ones(len(candidates))

    # 4) 인기도(0~100)를 0~1로 바꿔 섞기
    popularity = candidates["popularity"].to_numpy() / 100.0
    score = (1 - popularity_weight) * similarity + popularity_weight * popularity

    # 5) K-means 군집 가산점 (유사도:인기도 비율은 유지, 0~1로 다시 맞춤)
    extra = {}
    match = _cluster_match(candidates, profile) if cluster_bonus > 0 else None
    if match is not None:
        score = (score + cluster_bonus * match) / (1 + cluster_bonus)
        extra["cluster_match"] = match

    result = candidates.assign(
        distance=distance,
        similarity=similarity,
        condition_rate=condition_rate,
        **extra,
        score=score,
    )
    return result.sort_values("score", ascending=False)

def score_external_tracks(tracks: list[dict], profile: dict) -> pd.DataFrame:
    """
    카탈로그 밖의 곡(웹 검색 + 실시간 분석값)을 목표 프로필과의 거리로 점수 매긴다.

    tracks: 곡마다 FEATURES 8개 값을 가진 dict 목록. 값이 하나라도 빠진 곡은 제외한다.
    인기도 정보가 없거나 비교 기준이 달라서 인기도는 점수에 넣지 않고 유사도만 쓴다.
    """
    rows = [t for t in tracks if all(t.get(f) is not None for f in FEATURES)]
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    if "popularity" not in df.columns:
        df["popularity"] = 0
    df["popularity"] = df["popularity"].fillna(0)
    return score_candidates(df, profile, popularity_weight=0.0)


if __name__ == "__main__":
    from recommendation.filtering import filter_candidates
    from recommendation.profile import build_target_profile

    profile = build_target_profile({"energy": "low", "valence": "low", "tempo": "slow"})
    candidates = filter_candidates(profile["ranges"])
    ranked = score_candidates(candidates, profile)
    print(ranked[["track_name", "artists", "popularity", "similarity", "score"]].head(10))