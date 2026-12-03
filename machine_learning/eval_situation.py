"""상황 분류 모델 평가.

실행:  python -m machine_learning.eval_situation  →  models/situation_eval.json  (약 2분)

상황 태그 곡을 반으로 나눠, 정답 절반은 학습에서 빼고(모델이 본 적 없는 곡) 나머지로 학습한 뒤
정답 절반이 상위 50곡에 몇 곡 들어오는지(적중률)를 잰다. 3회 평균.
  [모델]   카탈로그 전체 순위: 중앙값 거리(기존 방식) / 로지스틱 회귀 / Gradient Boosting(채택)
  [추천]   실제 추천 경로(필터 → 점수 → 다양성)에서 상황 확률 비율별 적중률
           full = 6개 특성 단계(상황 버튼), partial = 두드러진 3개 특성(AI가 일부만 정한 요청)
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from machine_learning.data import load_catalog
from machine_learning.features import FEATURES, LEVELS, MODELS_DIR, load_feature_levels, scale
from machine_learning.situation_model import (
    PROB_COLUMNS, SITUATIONS, new_model, situation_labels,
)
from recommendation.filtering import filter_candidates
from recommendation.playlist import diversify
from recommendation.profile import build_target_profile
from recommendation.scoring import SITUATION_WEIGHT, score_candidates

EVAL_PATH = MODELS_DIR / "situation_eval.json"
SEED = 42
REPS = 3
TOP_N = 50
WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.5)
FULL_FEATURES = ["energy", "valence", "danceability", "acousticness", "instrumentalness", "tempo"]
PARTIAL_K = 3


def nearest_level(bands: dict, value: float) -> str:
    for level in LEVELS:
        if bands[level]["lo"] <= value <= bands[level]["hi"]:
            return level
    return min(LEVELS, key=lambda lv: abs(bands[lv]["value"] - value))


def make_levels(train: pd.DataFrame, cat: pd.DataFrame, table: dict, partial: bool) -> dict:
    """학습 절반의 특성 중앙값을 단계로 바꿔 '사용자 요청'을 흉내 낸다."""
    med = train[FEATURES].median()
    feats = FULL_FEATURES
    if partial:
        z = ((med - cat[FEATURES].median()) / cat[FEATURES].std())[FULL_FEATURES].abs()
        feats = list(z.sort_values(ascending=False).index[:PARTIAL_K])
    return {f: nearest_level(table[f], float(med[f])) for f in feats}


def hit(order, test: set) -> float:
    return float(np.mean([i in test for i in order[:TOP_N]]))


def evaluate() -> tuple[pd.DataFrame, pd.DataFrame]:
    cat = load_catalog()
    table = load_feature_levels()
    dataset = cat[cat["source"] == "dataset"]
    labels = situation_labels(dataset)
    X = pd.DataFrame(np.asarray(scale(cat)), index=cat.index)
    rng = np.random.default_rng(SEED)

    model_rows, rec_rows = [], []
    for s in SITUATIONS:
        pos = labels.index[labels[s]].to_numpy()
        for rep in range(REPS):
            perm = rng.permutation(pos)
            train_pos, test = perm[: len(perm) // 2], set(perm[len(perm) // 2:])
            fit_idx = dataset.index.difference(list(test))          # 정답 절반은 학습에서 아예 뺌
            y = labels.loc[fit_idx, s].to_numpy()
            rank_idx = cat.index.difference(train_pos)              # 학습에 쓴 태그 곡은 순위에서 제외

            gb = new_model().fit(X.loc[fit_idx], y)
            lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X.loc[fit_idx], y)
            med = X.loc[train_pos].median()
            scores = {
                "중앙값 거리": -np.linalg.norm(X.loc[rank_idx] - med, axis=1),
                "로지스틱 회귀": lr.predict_proba(X.loc[rank_idx])[:, 1],
                "Gradient Boosting": gb.predict_proba(X.loc[rank_idx])[:, 1],
            }
            for name, sc in scores.items():
                order = rank_idx[np.argsort(-sc, kind="stable")]
                model_rows.append({"situation": s, "rep": rep, "method": name, "hit": hit(order, test),
                                   "random": len(test) / len(rank_idx)})

            # 실제 추천 경로: 이 분할에서 학습한 모델의 확률을 후보에 붙여 점수에 섞는다
            pool = cat.loc[rank_idx].assign(**{PROB_COLUMNS[s]: gb.predict_proba(X.loc[rank_idx])[:, 1]})
            train = cat.loc[train_pos]
            for scenario in ("full", "partial"):
                profile = {**build_target_profile(make_levels(train, cat, table, scenario == "partial")),
                           "situation": s}
                candidates = filter_candidates(profile["ranges"], min_candidates=TOP_N * 10, catalog=pool)
                for w in WEIGHTS:
                    ranked = score_candidates(candidates, profile, situation_weight=w)
                    picked = diversify(ranked, n=TOP_N, max_per_artist=2)
                    rec_rows.append({"scenario": scenario, "situation": s, "rep": rep, "weight": w,
                                     "hit": hit(list(picked.index), test),
                                     "similarity": float(picked["similarity"].mean()),
                                     "popularity": float(picked["popularity"].mean())})
    return pd.DataFrame(model_rows), pd.DataFrame(rec_rows)


def summarize(models: pd.DataFrame, rec: pd.DataFrame) -> dict:
    out = {"default_weight": SITUATION_WEIGHT, "reps": REPS, "top_n": TOP_N}
    m = models.pivot_table(index="method", columns="situation", values="hit")
    m["평균"] = m[list(SITUATIONS)].mean(axis=1)
    out["model"] = m.round(4).to_dict("index")
    out["random"] = models.groupby("situation")["random"].mean().round(4).to_dict()
    out["recommend"] = {}
    for scenario, d in rec.groupby("scenario"):
        by = d.pivot_table(index="weight", columns="situation", values="hit")
        by["평균"] = by[list(SITUATIONS)].mean(axis=1)
        ov = d.groupby("weight")[["similarity", "popularity"]].mean()
        out["recommend"][scenario] = {str(w): {**by.loc[w].round(4).to_dict(), **ov.loc[w].round(4).to_dict()}
                                      for w in WEIGHTS}
    return out


def print_report(res: dict) -> None:
    cols = list(SITUATIONS) + ["평균"]
    print(f"\n[모델] 카탈로그 전체에서 상위 {TOP_N}곡 적중률")
    print(f"  {'방식':<20}" + "".join(f"{c:>8}" for c in cols))
    for name, row in res["model"].items():
        print(f"  {name:<20}" + "".join(f"{row[c]:>8.1%}" for c in cols))
    print(f"  {'무작위':<20}" + "".join(f"{res['random'][c]:>8.1%}" for c in SITUATIONS))
    for scenario, sc in res["recommend"].items():
        print(f"\n[추천 · {scenario}] 상황 확률 비율별 상위 {TOP_N}곡 적중률")
        print(f"  {'비율':<8}" + "".join(f"{c:>8}" for c in cols) + f"{'유사도':>8}{'인기도':>8}")
        for w, row in sc.items():
            mark = " *" if float(w) == res["default_weight"] else ""
            print(f"  {w + mark:<8}" + "".join(f"{row[c]:>8.1%}" for c in cols)
                  + f"{row['similarity']:>8.3f}{row['popularity']:>8.1f}")
    print("  (* = 앱 기본값, 0.0 = 지금 앱)")


def main() -> None:
    t0 = time.time()
    res = summarize(*evaluate())
    EVAL_PATH.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(res)
    print(f"\n저장: {EVAL_PATH.relative_to(MODELS_DIR.parent)}  ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
