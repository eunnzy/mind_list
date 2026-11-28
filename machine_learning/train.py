"""모델 생성: scaler → K-means → 최근접 이웃 → 상황 프로필 → catalog.csv.

실행:  python -m machine_learning.train      (약 30초)

산출 (models/는 git 제외 → 각자 이 명령으로 생성)
- models/scaler.pkl            StandardScaler (clean.csv로 1회 fit)
- models/feature_levels.json   단계(very_low~very_high) → 특성값 표
- models/kmeans.pkl            K-means (k=6). 새 곡: kmeans.predict(scale(df))
- models/nn_index.pkl          NearestNeighbors. 결과 인덱스 = catalog.csv의 행 번호
- models/cluster_names.json    군집 번호·이름·설명·평균 특성
- models/situation_profiles.json  상황 장르별 특성 중앙값
- models/model_report.json     최종 모델 평가 (리포트 페이지용)
- datasets/processed/catalog.csv   clean + cluster_id, cluster_name, source
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from machine_learning.data import CATALOG_PATH, load_clean, write_tracks
from machine_learning.features import (
    FEATURES, MODELS_DIR, build_feature_levels, fit_scaler, save_feature_levels, to_feature_frame,
)
from machine_learning.k_search import (
    SEED, SILHOUETTE_SAMPLE, SITUATIONS, STABILITY_SEEDS, fit_kmeans, situation_labels,
)

# k 탐색 결과(k_search.json): k=6이 실루엣 0.211·DB 1.387·ARI 0.998·상황 NMI 0.396으로
# 4개 지표 모두 최고. k=7은 '강렬한 곡'을 템포(108 vs 162 BPM)로만 둘로 나눠 해석 이점이 없음.
K = 6

KMEANS_PATH = MODELS_DIR / "kmeans.pkl"
NN_PATH = MODELS_DIR / "nn_index.pkl"
CLUSTER_NAMES_PATH = MODELS_DIR / "cluster_names.json"
PROFILES_PATH = MODELS_DIR / "situation_profiles.json"
REPORT_PATH = MODELS_DIR / "model_report.json"

# 군집 번호 = 이 목록의 순서 (실행할 때마다 K-means 번호가 바뀌어도 이름·번호가 고정되게)
CLUSTERS = [
    ("고요한 연주곡", "에너지가 아주 낮고 어쿠스틱·연주곡 비중이 높음 (피아노, 앰비언트, 클래식)"),
    ("잔잔한 어쿠스틱", "보컬이 있는 차분한 어쿠스틱 (발라드, 탱고, 어쿠스틱)"),
    ("밝고 신나는 댄스", "밝고 춤추기 좋음 (살사, 삼바, 파티)"),
    ("리듬·랩 섞인 댄스", "말하는 비중(speechiness)이 높은 댄스 (댄스홀, 펑크, 힙합 계열)"),
    ("비트 있는 연주곡", "에너지가 있는 연주곡 (테크노, 하우스, 공부용 비트)"),
    ("강렬하고 어두운", "에너지·음량이 높고 밝기는 낮음 (메탈, 하드스타일, 덥스텝)"),
]
CLUSTER_NAMES = [name for name, _ in CLUSTERS]


def assign_names(centers: pd.DataFrame) -> dict[int, int]:
    """군집 평균(원래 단위)을 보고 K-means 번호 → CLUSTERS 순서 번호를 정한다.

    특징이 뚜렷한 군집부터 하나씩 확정 (이미 이름 붙은 군집은 후보에서 뺌).
    """
    left = set(centers.index)
    mapping: dict[int, int] = {}

    def take(name: str, series: pd.Series, largest: bool = True) -> None:
        s = series[list(left)]
        old = int(s.idxmax() if largest else s.idxmin())
        mapping[old] = CLUSTER_NAMES.index(name)
        left.remove(old)

    c = centers
    take("고요한 연주곡", c["energy"], largest=False)
    take("비트 있는 연주곡", c["instrumentalness"])
    take("리듬·랩 섞인 댄스", c["speechiness"])
    take("밝고 신나는 댄스", c["valence"])
    take("잔잔한 어쿠스틱", c["acousticness"])
    take("강렬하고 어두운", c["energy"])
    assert not left and len(mapping) == len(CLUSTERS)
    return mapping


def reorder_kmeans(km: KMeans, mapping: dict[int, int]) -> KMeans:
    """K-means 번호를 CLUSTERS 순서로 바꾼다. predict 결과도 새 번호로 나온다."""
    perm = [old for old, _ in sorted(mapping.items(), key=lambda kv: kv[1])]
    km.cluster_centers_ = km.cluster_centers_[perm]
    km.labels_ = np.array([mapping[int(l)] for l in km.labels_])
    return km


def situation_profiles(df: pd.DataFrame, labels: np.ndarray) -> dict:
    """상황 장르가 붙은 곡들의 특성 중앙값 (모델 아님, 통계). 목표 벡터 출발점으로 사용."""
    F = to_feature_frame(df)
    out = {}
    for s in SITUATIONS:
        mask = df["genres"].map(lambda gs: s in gs).to_numpy()
        share = pd.Series(labels[mask]).value_counts(normalize=True)
        out[s] = {
            "n": int(mask.sum()),
            "median": {f: round(float(F.loc[mask, f].median()), 4) for f in FEATURES},
            "top_cluster": CLUSTER_NAMES[int(share.idxmax())],
            "top_cluster_share": round(float(share.max()), 3),
        }
    return out


def build_report(X: np.ndarray, km: KMeans, df: pd.DataFrame) -> dict:
    labels = km.labels_
    sit = situation_labels(df["genres"])
    mask = sit.notna().to_numpy()
    ct = pd.crosstab(sit[mask], pd.Series(labels[mask], index=sit[mask].index).map(CLUSTER_NAMES.__getitem__),
                     normalize="index").round(3)
    return {
        "k": K,
        "n_tracks": int(len(df)),
        "features": FEATURES,
        "silhouette": round(float(silhouette_score(X, labels, sample_size=SILHOUETTE_SAMPLE, random_state=SEED)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4),
        "stability_ari": round(float(np.mean([
            adjusted_rand_score(labels, fit_kmeans(X, K, s).labels_) for s in STABILITY_SEEDS
        ])), 4),
        # 상황 장르(학습에 안 씀)가 어느 군집으로 갔는지 = 외부 검증
        "situation_to_cluster": {s: ct.loc[s].to_dict() for s in ct.index},
    }


def main() -> None:
    df = load_clean()
    F = to_feature_frame(df)

    scaler = fit_scaler(df)                      # 유일한 fit 지점
    X = scaler.transform(F)
    save_feature_levels(build_feature_levels(df))

    km = fit_kmeans(X, K)
    centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=FEATURES)
    km = reorder_kmeans(km, assign_names(centers))
    assert (km.predict(X) == km.labels_).all()
    joblib.dump(km, KMEANS_PATH)
    labels = km.labels_

    nn = NearestNeighbors(metric="euclidean").fit(X)   # 8차원 전체에서 검색 (군집 내부로 제한 X)
    joblib.dump(nn, NN_PATH)

    means = F.groupby(labels).mean()
    sizes = pd.Series(labels).value_counts()
    names = [
        {"id": i, "name": name, "description": desc, "size": int(sizes[i]),
         "mean": {f: round(float(means.loc[i, f]), 4) for f in FEATURES}}
        for i, (name, desc) in enumerate(CLUSTERS)
    ]
    CLUSTER_NAMES_PATH.write_text(json.dumps(names, ensure_ascii=False, indent=2), encoding="utf-8")

    profiles = situation_profiles(df, labels)
    PROFILES_PATH.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")

    report = build_report(X, km, df)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    catalog = df.assign(
        cluster_id=labels,
        cluster_name=[CLUSTER_NAMES[l] for l in labels],
        source="dataset",
    )
    write_tracks(catalog, CATALOG_PATH)

    print(f"k={K}  실루엣 {report['silhouette']}  DB {report['davies_bouldin']}  ARI {report['stability_ari']}")
    for n in names:
        m = n["mean"]
        print(f"  {n['id']} {n['name']:<10} {n['size']:>6,}곡  energy {m['energy']:.2f}  valence {m['valence']:.2f}  "
              f"acoustic {m['acousticness']:.2f}  instr {m['instrumentalness']:.2f}  speech {m['speechiness']:.2f}")
    for s, p in profiles.items():
        print(f"  {s:<5} {p['n']:>5}곡 → {p['top_cluster']} {p['top_cluster_share']:.0%}")
    print(f"저장: models/ 7개 파일, {CATALOG_PATH.name}")


if __name__ == "__main__":
    main()
