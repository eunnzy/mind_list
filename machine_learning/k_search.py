"""K-means k 탐색 (4~10) → models/k_search.json.

실행:  python -m machine_learning.k_search      (1~2분)

k마다 기록하는 지표
- inertia: 엘보우 그래프용 (군집 안 거리 제곱합, 작을수록 촘촘)
- silhouette: -1~1, 클수록 군집이 잘 나뉨 (2만 곡 표본으로 계산)
- davies_bouldin: 작을수록 좋음
- stability_ari: 시드를 바꿔 다시 학습해도 같은 군집이 나오는지 (1이면 완전히 같음)
- situation_nmi: 상황 장르(sleep·study·party·chill)와 군집이 얼마나 겹치는지.
  장르는 학습에 안 쓰고 사후 검증에만 쓴다.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score, davies_bouldin_score, normalized_mutual_info_score, silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from machine_learning.data import load_clean
from machine_learning.features import MODELS_DIR, to_feature_frame

K_RANGE = range(4, 11)
SEED = 42
STABILITY_SEEDS = (1, 2)
SILHOUETTE_SAMPLE = 20_000
SITUATIONS = ["sleep", "study", "party", "chill"]
K_SEARCH_PATH = MODELS_DIR / "k_search.json"


def situation_labels(genres: pd.Series) -> pd.Series:
    """상황 장르가 정확히 하나인 곡만 라벨, 나머지는 None (겹치면 애매하므로 제외)."""
    def pick(gs):
        hit = [s for s in SITUATIONS if s in gs]
        return hit[0] if len(hit) == 1 else None
    return genres.map(pick)


def fit_kmeans(X: np.ndarray, k: int, seed: int = SEED) -> KMeans:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)


def evaluate(X: np.ndarray, labels: np.ndarray, sit: pd.Series) -> dict:
    mask = sit.notna().to_numpy()
    return {
        "silhouette": round(float(silhouette_score(X, labels, sample_size=SILHOUETTE_SAMPLE, random_state=SEED)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4),
        "situation_nmi": round(float(normalized_mutual_info_score(sit[mask], labels[mask])), 4),
    }


def main() -> None:
    df = load_clean()
    # 실험 전용 scaler (저장 안 함). 저장용은 train.py에서 1번만 fit
    X = StandardScaler().fit_transform(to_feature_frame(df))
    sit = situation_labels(df["genres"])

    rows = []
    for k in K_RANGE:
        t = time.time()
        km = fit_kmeans(X, k)
        row = {"k": k, "inertia": round(float(km.inertia_), 1), **evaluate(X, km.labels_, sit)}
        row["stability_ari"] = round(float(np.mean([
            adjusted_rand_score(km.labels_, fit_kmeans(X, k, s).labels_) for s in STABILITY_SEEDS
        ])), 4)
        rows.append(row)
        print(f"k={k:>2}  sil={row['silhouette']:.3f}  DB={row['davies_bouldin']:.3f}  "
              f"ARI={row['stability_ari']:.3f}  NMI={row['situation_nmi']:.3f}  ({time.time() - t:.0f}s)")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    K_SEARCH_PATH.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    best = max(rows, key=lambda r: r["silhouette"])
    print(f"\n실루엣 최고: k={best['k']}  →  저장: {K_SEARCH_PATH.name}")


if __name__ == "__main__":
    main()
