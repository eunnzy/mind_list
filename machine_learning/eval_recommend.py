"""K-means 군집 가산점 전후 비교.

실행:  python -m machine_learning.eval_recommend  →  models/recommend_eval.json

상황 장르 곡을 반으로 나눠, 절반의 특성 중앙값으로 요청(levels)을 만들고
나머지 절반이 추천 엔진 상위 50곡에 들어오는 비율(적중률)을 잰다. 5회 평균.
  full    : 6개 특성 단계 (상황 버튼)
  partial : 평균과 가장 다른 특성 3개 (AI가 일부 특성만 정하는 요청)
"""
from __future__ import annotations

import json
import time
import unicodedata

import numpy as np
import pandas as pd

from machine_learning.clusters import cluster_affinity, cluster_names
from machine_learning.data import load_catalog
from machine_learning.features import FEATURES, LEVELS, MODELS_DIR, load_feature_levels
from recommendation.filtering import filter_candidates
from recommendation.playlist import diversify
from recommendation.profile import build_target_profile
from recommendation.scoring import CLUSTER_BONUS, score_candidates

EVAL_PATH = MODELS_DIR / "recommend_eval.json"
# happy·sad·romance 태그는 감정이 아니라 장르(해피 하드코어, 새드 랩, 러시아 로망스)라 제외
SITUATIONS = ["sleep", "study", "party", "chill"]
SEED = 42
REPS = 5
TOP_N = 50
POPULARITY_WEIGHT = 0.2
FULL_FEATURES = ["energy", "valence", "danceability", "acousticness", "instrumentalness", "tempo"]
PARTIAL_K = 3
BONUSES = (0.0, 0.03, 0.05, 0.1, 0.2)


def nearest_level(bands: dict, value: float) -> str:
    for level in LEVELS:
        if bands[level]["lo"] <= value <= bands[level]["hi"]:
            return level
    return min(LEVELS, key=lambda lv: abs(bands[lv]["value"] - value))


def make_levels(train: pd.DataFrame, cat: pd.DataFrame, table: dict, partial: bool) -> dict:
    """학습용 곡들의 중앙값을 단계로 바꿔 '사용자 요청'을 흉내 낸다."""
    med = train[FEATURES].median()
    feats = FULL_FEATURES
    if partial:  # 전체 곡 대비 가장 두드러진 특성만 (예: sleep → energy·instrumentalness·danceability)
        z = ((med - cat[FEATURES].median()) / cat[FEATURES].std())[FULL_FEATURES].abs()
        feats = list(z.sort_values(ascending=False).index[:PARTIAL_K])
    return {f: nearest_level(table[f], float(med[f])) for f in feats}


def evaluate() -> pd.DataFrame:
    cat = load_catalog()
    table = load_feature_levels()
    names = cluster_names()
    rng = np.random.default_rng(SEED)
    dataset = cat[cat["source"] == "dataset"]

    rows = []
    for s in SITUATIONS:
        idx = dataset.index[dataset["genres"].map(lambda gs: s in gs)].to_numpy()
        for rep in range(REPS):
            # 절반은 요청을 만드는 데, 나머지 절반은 정답으로 사용
            perm = rng.permutation(idx)
            train, test = cat.loc[perm[: len(perm) // 2]], set(perm[len(perm) // 2:])
            pool = cat.drop(index=train.index)  # 요청에 쓴 곡은 후보에서 제외 (자기 자신 맞히기 방지)
            for scenario in ("full", "partial"):
                profile = build_target_profile(make_levels(train, cat, table, scenario == "partial"))
                profile["cluster_affinity"] = cluster_affinity(profile["target"])
                target_cluster = int(np.argmax(profile["cluster_affinity"]))
                # 실제 추천 엔진과 같은 순서: 필터 → 점수 → 다양성
                candidates = filter_candidates(profile["ranges"], min_candidates=TOP_N * 10, catalog=pool)
                for bonus in BONUSES:
                    ranked = score_candidates(candidates, profile, popularity_weight=POPULARITY_WEIGHT,
                                              cluster_bonus=bonus)
                    picked = diversify(ranked, n=TOP_N, max_per_artist=2)
                    # hit: 추천 50곡 중 정답 곡 비율 / similarity: 요청 수치와 가까운 정도 (높을수록 요청에 충실)
                    rows.append({
                        "scenario": scenario, "situation": s, "rep": rep, "bonus": bonus,
                        "hit": float(np.mean([i in test for i in picked.index])),
                        "random": len(test) / len(pool),
                        "in_target_cluster": float((picked["cluster_id"] == target_cluster).mean()),
                        "similarity": float(picked["similarity"].mean()),
                        "target_cluster": names[target_cluster],
                    })
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    metrics = ["hit", "in_target_cluster", "similarity"]
    out = {"default_bonus": CLUSTER_BONUS, "reps": REPS, "top_n": TOP_N,
           "situations": SITUATIONS, "scenarios": {}}
    for scenario, d in df.groupby("scenario"):
        by = d.groupby(["bonus", "situation"])[metrics + ["random"]].mean().round(4)
        out["scenarios"][scenario] = {
            "overall": {str(b): v for b, v in d.groupby("bonus")[metrics].mean().round(4).to_dict("index").items()},
            "by_situation": {str(b): by.loc[b].to_dict("index") for b in BONUSES},
            "target_cluster": d.groupby("situation")["target_cluster"].agg(lambda x: x.mode()[0]).to_dict(),
        }
    return out


def _width(text: str) -> int:
    """터미널 표시 폭 (한글은 2칸)."""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _cell(text: str, width: int, left: bool = False) -> str:
    pad = " " * max(0, width - _width(text))
    return text + pad if left else pad + text


def _row(first: str, cells: list[str]) -> str:
    return "  " + _cell(first, 10, left=True) + "".join(_cell(c, 10) for c in cells)


def print_report(res: dict) -> None:
    for scenario in ("full", "partial"):
        sc = res["scenarios"][scenario]
        print(f"\n[{scenario}] 상위 {TOP_N}곡 적중률")
        print(_row("가산점", SITUATIONS + ["평균", "군집일치", "유사도"]))
        for b in map(str, BONUSES):
            bs, ov = sc["by_situation"][b], sc["overall"][b]
            mark = " *" if float(b) == CLUSTER_BONUS else ""
            print(_row(b + mark, [f"{bs[s]['hit']:.1%}" for s in SITUATIONS]
                       + [f"{ov['hit']:.1%}", f"{ov['in_target_cluster']:.0%}", f"{ov['similarity']:.3f}"]))
        rnd = sc["by_situation"]["0.0"]
        print(_row("무작위", [f"{rnd[s]['random']:.1%}" for s in SITUATIONS]))
    print("  (* = 앱 기본값)")


def main() -> None:
    t0 = time.time()
    res = summarize(evaluate())
    EVAL_PATH.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(res)
    print(f"\n저장: {EVAL_PATH.relative_to(MODELS_DIR.parent)}  ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
