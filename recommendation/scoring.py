"""추천 점수 계산: 후보곡이 목표 프로필과 얼마나 가까운지 점수를 매긴다."""
import numpy as np
import pandas as pd

from machine_learning.features import FEATURES, scale

# 상황(sleep·study·party·chill) 요청에서 상황 분류기 확률이 점수에 차지하는 비율 (근거: docs/SITUATION_MODEL.md)
SITUATION_WEIGHT = 0.3


def score_candidates(
    candidates: pd.DataFrame,
    profile: dict,
    *,
    popularity_weight: float = 0.2,
    situation_weight: float | None = None,
) -> pd.DataFrame:
    """
    candidates: filter_candidates()가 돌려준 후보곡
    profile: build_target_profile()가 돌려준 {"target": ..., "ranges": ...}
             + 선택: "situation" (sleep/study/party/chill, 있으면 후보의 p_<상황> 확률을 섞음)
    popularity_weight: 최종 점수에서 인기도가 차지하는 비율 (0~1)
    situation_weight: 상황 확률이 차지하는 비율 (기본 SITUATION_WEIGHT, 0이면 미사용)

    반환: 후보곡 + 아래 컬럼을 붙이고 score 높은 순으로 정렬
      distance        표준화 공간에서 목표와의 거리 (작을수록 비슷)
      similarity      0~1 유사도
      condition_rate  목표 범위를 만족한 피처의 비율 (0~1)
      situation_prob  상황 분류기 확률 (0~1, 상황이 있을 때만)
      score           최종 점수 (0~1)
    """
    if not 0 <= popularity_weight <= 1:
        raise ValueError("popularity_weight는 0~1 사이여야 합니다")
    situation_weight = SITUATION_WEIGHT if situation_weight is None else situation_weight
    if not 0 <= situation_weight <= 1:
        raise ValueError("situation_weight는 0~1 사이여야 합니다")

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

    # 5) 상황 요청이면 상황 분류기 확률 섞기 (확률 칸이 없는 곡은 섞지 않음)
    extra = {}
    column = f"p_{profile.get('situation')}"
    if situation_weight > 0 and profile.get("situation") and column in candidates.columns:
        prob = pd.to_numeric(candidates[column], errors="coerce").to_numpy()
        known = ~np.isnan(prob)
        score = np.where(known, (1 - situation_weight) * score + situation_weight * np.nan_to_num(prob), score)
        extra["situation_prob"] = prob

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