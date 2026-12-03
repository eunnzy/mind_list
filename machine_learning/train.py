"""모델 생성: scaler → K-means → 상황 분류기 → 최근접 이웃 → 상황 프로필 → catalog.csv.

실행:  python -m machine_learning.train      (약 20초)

산출 (models/는 git 제외 → 각자 이 명령으로 생성)
- models/scaler.pkl            StandardScaler (clean.csv로 1회 fit)
- models/feature_levels.json   단계(very_low~very_high) → 특성값 표
- models/kmeans.pkl            K-means (k=6). 새 곡: kmeans.predict(scale(df))
- models/nn_index.pkl          NearestNeighbors. 결과 인덱스 = catalog.csv의 행 번호
- models/cluster_names.json    군집 번호·이름·설명·평균 특성
- models/situation_profiles.json  상황 장르별 특성 중앙값
- models/situation_model.pkl   상황 분류기 4개 (sleep·study·party·chill 확률, docs/SITUATION_MODEL.md)
- models/model_report.json     최종 모델 평가 (리포트 페이지용)
- datasets/processed/catalog.csv   clean + 추가곡(extra_kpop.csv) + cluster_id, cluster_name, source, release_date,
                                     p_sleep·p_study·p_party·p_chill (상황 확률)

원본 데이터셋의 잘못된 k-pop 태그(인도 영화음악 등)는 genre_fix.fix_kpop_tags로 정리한 뒤 사용 (clean.csv는 그대로).
추가곡(ReccoBeats)은 scaler·K-means 학습에 쓰지 않음. 저장된 모델로 군집만 판정하고 NN 인덱스에만 넣는다.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from machine_learning.add_kpop import load_extra
from machine_learning.data import CATALOG_PATH, load_clean, write_tracks
from machine_learning.features import (
    FEATURES, MODELS_DIR, build_feature_levels, fit_scaler, save_feature_levels, to_feature_frame,
)
from machine_learning.genre_fix import fix_kpop_tags
from machine_learning.situation_model import fit_situation_models, predict_situations, save_situation_models
from machine_learning.k_search import (
    SEED, SILHOUETTE_SAMPLE, SITUATIONS, STABILITY_SEEDS, fit_kmeans, situation_labels,
)

# k 탐색 결과(k_search.json): k=6이 실루엣 0.211·DB 1.387·ARI 0.998로 세 지표 최고.
# 상황 NMI(0.396)는 k=9(0.423)가 조금 높지만 k=9는 실루엣이 0.181로 낮음.
# k=7은 '강렬한 곡'을 템포(108 vs 162 BPM)로만 둘로 나눠 해석 이점이 없음.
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


# 상황 하나를 대표점 몇 개로 나눌지. 실험(holdout 5회, 상위 50곡 적중률):
#   중앙값 1개 → 대표점 3개: sleep 29→50%, study 36→45%, party 12→16%, chill 1→2%
# 같은 상황 안에도 결이 다른 곡들이 섞여 있어서(sleep = 피아노 + 자장가 + 앰비언트) 점 하나로는 못 담는다.
N_PROTOTYPES = 3
RETRIEVAL_TOP = 50


def situation_mask(df: pd.DataFrame, s: str) -> np.ndarray:
    return df["genres"].map(lambda gs: s in gs).to_numpy()


def fit_prototypes(Xs: np.ndarray, m: int = N_PROTOTYPES) -> tuple[np.ndarray, np.ndarray]:
    """상황 곡들(표준화 공간)을 m개 소군집으로 나눠 (소군집별 중앙값, 곡 비율)을 돌려준다."""
    km = KMeans(n_clusters=m, n_init=10, random_state=SEED).fit(Xs)
    protos = np.array([np.median(Xs[km.labels_ == j], axis=0) for j in range(m)])
    share = np.bincount(km.labels_, minlength=m) / len(Xs)
    order = np.argsort(-share)  # 큰 소군집부터
    return protos[order], share[order]


def retrieve(X: np.ndarray, pool: np.ndarray, protos: np.ndarray, share: np.ndarray, n: int) -> np.ndarray:
    """대표점마다 곡 비율만큼 가장 가까운 곡을 뽑는다 (pool = 후보 행 번호)."""
    picked = []
    for p, w in zip(protos, share):
        k = max(1, int(round(n * w)))
        d = ((X[pool] - p) ** 2).sum(axis=1)
        picked.append(pool[np.argpartition(d, k)[:k]])
    return np.unique(np.concatenate(picked))


def situation_profiles(df: pd.DataFrame, X: np.ndarray, labels: np.ndarray, scaler) -> dict:
    """상황 장르 곡들의 특성 통계 (모델 아님). 목표 벡터 출발점으로 사용.

    - median: 전체 중앙값 (단순하게 쓸 때)
    - prototypes: 대표점 3개와 비율 (추천 엔진에서 비율만큼 나눠 뽑으면 적중률이 더 높음)
    """
    F = to_feature_frame(df)
    out = {}
    for s in SITUATIONS:
        mask = situation_mask(df, s)
        share = pd.Series(labels[mask]).value_counts(normalize=True)
        protos, pshare = fit_prototypes(X[mask])
        raw = scaler.inverse_transform(protos)
        out[s] = {
            "n": int(mask.sum()),
            "median": {f: round(float(F.loc[mask, f].median()), 4) for f in FEATURES},
            "prototypes": [
                {"share": round(float(w), 3), "values": {f: round(float(v), 4) for f, v in zip(FEATURES, row)}}
                for w, row in zip(pshare, raw)
            ],
            "top_cluster": CLUSTER_NAMES[int(share.idxmax())],
            "top_cluster_share": round(float(share.max()), 3),
        }
    return out


def situation_retrieval(df: pd.DataFrame, X: np.ndarray, reps: int = 5) -> dict:
    """상황 프로필로 찾은 상위 50곡 중 실제 그 상황 장르 곡 비율.

    상황 곡을 반으로 나눠 절반으로 프로필을 만들고, 나머지 절반을 맞히는지 본다
    (프로필 만든 곡은 후보에서 뺌 → 자기 자신 맞히기 방지). 5번 반복 평균.
    """
    rng = np.random.default_rng(SEED)
    allrows = np.arange(len(df))
    by = {}
    for s in SITUATIONS:
        idx = np.flatnonzero(situation_mask(df, s))
        acc = {"random": [], "single": [], "prototypes": []}
        for _ in range(reps):
            perm = rng.permutation(idx)
            tr, te = perm[: len(perm) // 2], perm[len(perm) // 2:]
            pool = np.setdiff1d(allrows, tr)
            hit = np.zeros(len(df), bool)
            hit[te] = True
            Xs = X[tr]
            acc["random"].append(hit[pool].mean())
            acc["single"].append(hit[retrieve(X, pool, np.median(Xs, 0)[None], np.ones(1), RETRIEVAL_TOP)].mean())
            protos, share = fit_prototypes(Xs)
            acc["prototypes"].append(hit[retrieve(X, pool, protos, share, RETRIEVAL_TOP)].mean())
        by[s] = {k: round(float(np.mean(v)), 3) for k, v in acc.items()}
    return {
        "top_n": RETRIEVAL_TOP,
        "by_situation": by,
        "note": (f"상위 {RETRIEVAL_TOP}곡 중 실제 그 상황 장르 곡 비율 (상황 곡 절반으로 프로필, 나머지 절반으로 채점, 5회 평균). "
                 "chill은 R&B·팝 위주라 오디오 특성만으로는 일반 팝과 구별이 어려움 → 대화형 피드백·장르 필터로 보완."),
    }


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
        "situation_retrieval": situation_retrieval(df, X),
    }


def main() -> None:
    extra = load_extra()
    df, kpop_removed = fix_kpop_tags(load_clean(), extra)   # 원본 k-pop 태그의 인도 영화음악 등 정리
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


    means = F.groupby(labels).mean()
    sizes = pd.Series(labels).value_counts()
    names = [
        {"id": i, "name": name, "description": desc, "size": int(sizes[i]),
         "mean": {f: round(float(means.loc[i, f]), 4) for f in FEATURES}}
        for i, (name, desc) in enumerate(CLUSTERS)
    ]
    CLUSTER_NAMES_PATH.write_text(json.dumps(names, ensure_ascii=False, indent=2), encoding="utf-8")

    profiles = situation_profiles(df, X, labels, scaler)
    PROFILES_PATH.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")

    report = build_report(X, km, df)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    situation_models = fit_situation_models(df)
    save_situation_models(situation_models)

    catalog = df.assign(
        cluster_id=labels,
        cluster_name=[CLUSTER_NAMES[l] for l in labels],
        source="dataset",
        release_date=None,
    )
    catalog = catalog.join(predict_situations(situation_models, df))
    X_all = X
    if extra is not None and len(extra):
        X_extra = scaler.transform(to_feature_frame(extra))   # transform만 (재학습 X)
        extra_labels = km.predict(X_extra)
        extra = extra.assign(cluster_id=extra_labels, cluster_name=[CLUSTER_NAMES[l] for l in extra_labels])
        extra = extra.join(predict_situations(situation_models, extra))
        catalog = pd.concat([catalog, extra[catalog.columns]], ignore_index=True)
        X_all = np.vstack([X, X_extra])
    write_tracks(catalog, CATALOG_PATH)

    nn = NearestNeighbors(metric="euclidean").fit(X_all)   # 8차원 전체에서 검색 (군집 내부로 제한 X)
    joblib.dump(nn, NN_PATH)

    print(f"k={K}  실루엣 {report['silhouette']}  DB {report['davies_bouldin']}  ARI {report['stability_ari']}")
    for n in names:
        m = n["mean"]
        print(f"  {n['id']} {n['name']:<10} {n['size']:>6,}곡  energy {m['energy']:.2f}  valence {m['valence']:.2f}  "
              f"acoustic {m['acousticness']:.2f}  instr {m['instrumentalness']:.2f}  speech {m['speechiness']:.2f}")
    for s, p in profiles.items():
        r = report["situation_retrieval"]["by_situation"][s]
        print(f"  {s:<5} {p['n']:>5}곡 → {p['top_cluster']} {p['top_cluster_share']:.0%}   "
              f"상위50 적중 {r['single']:.0%} → 대표점3개 {r['prototypes']:.0%} (무작위 {r['random']:.1%})")
    n_extra = int((catalog["source"] != "dataset").sum())
    print(f"원본 k-pop 태그 정리: {len(kpop_removed)}곡에서 k-pop 태그 제거 (docs/KPOP_TAG_FIX.md)")
    print(f"저장: models/ 8개 파일, {CATALOG_PATH.name} ({len(catalog):,}곡 = 데이터셋 {len(df):,} + 추가 {n_extra:,})")


if __name__ == "__main__":
    main()
