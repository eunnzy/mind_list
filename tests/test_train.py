import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans

from machine_learning.data import CATALOG_PATH, load_catalog
from machine_learning.features import FEATURES, scale
from machine_learning.train import (
    CLUSTER_NAMES, CLUSTER_NAMES_PATH, K, KMEANS_PATH, N_PROTOTYPES, NN_PATH, PROFILES_PATH,
    assign_names, reorder_kmeans, retrieve,
)


def centers_in_shuffled_order():
    """CLUSTERS 순서의 전형적인 평균값을 일부러 섞은 순서로 만든다."""
    typical = {
        "고요한 연주곡":     dict(energy=0.16, valence=0.19, acousticness=0.88, instrumentalness=0.78, speechiness=0.05),
        "잔잔한 어쿠스틱":   dict(energy=0.38, valence=0.39, acousticness=0.68, instrumentalness=0.03, speechiness=0.05),
        "밝고 신나는 댄스":  dict(energy=0.73, valence=0.71, acousticness=0.23, instrumentalness=0.02, speechiness=0.06),
        "리듬·랩 섞인 댄스": dict(energy=0.68, valence=0.55, acousticness=0.27, instrumentalness=0.04, speechiness=0.31),
        "비트 있는 연주곡":  dict(energy=0.74, valence=0.35, acousticness=0.11, instrumentalness=0.79, speechiness=0.07),
        "강렬하고 어두운":   dict(energy=0.82, valence=0.36, acousticness=0.07, instrumentalness=0.04, speechiness=0.07),
    }
    order = [5, 2, 0, 4, 1, 3]  # K-means가 붙인 번호라고 가정
    rows = [typical[CLUSTER_NAMES[i]] for i in order]
    return pd.DataFrame(rows), order


def test_assign_names_finds_each_cluster_regardless_of_kmeans_numbering():
    centers, order = centers_in_shuffled_order()
    mapping = assign_names(centers)
    assert mapping == {old: true for old, true in enumerate(order)}


def test_reorder_kmeans_keeps_predict_consistent_with_labels():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(c, 0.1, size=(30, 2)) for c in (0, 5, 10)])
    km = KMeans(n_clusters=3, n_init=3, random_state=0).fit(X)
    mapping = {0: 2, 1: 0, 2: 1}
    before = km.labels_.copy()
    km = reorder_kmeans(km, mapping)
    assert (km.labels_ == np.vectorize(mapping.get)(before)).all()
    assert (km.predict(X) == km.labels_).all()


def test_retrieve_splits_picks_by_share():
    X = np.array([[0.0], [0.1], [0.2], [10.0], [10.1], [50.0]])
    pool = np.arange(len(X))
    out = retrieve(X, pool, np.array([[0.0], [10.0]]), np.array([0.6, 0.4]), n=5)
    assert set(out) == {0, 1, 2, 3, 4}  # 0 근처 3곡 + 10 근처 2곡, 50은 안 뽑힘


built = pytest.mark.skipif(
    not (CATALOG_PATH.exists() and KMEANS_PATH.exists() and NN_PATH.exists()),
    reason="python -m machine_learning.train 먼저 실행",
)


@built
def test_saved_models_agree_with_catalog():
    cat = load_catalog()
    assert {"cluster_id", "cluster_name", "source"} <= set(cat.columns)
    assert set(cat["cluster_id"]) == set(range(K))
    assert (cat["cluster_name"] == cat["cluster_id"].map(CLUSTER_NAMES.__getitem__)).all()

    sample = cat.sample(500, random_state=0)
    km = joblib.load(KMEANS_PATH)
    assert (km.predict(scale(sample)) == sample["cluster_id"].to_numpy()).all()

    nn = joblib.load(NN_PATH)
    assert nn.n_samples_fit_ == len(cat)
    _, idx = nn.kneighbors(scale(sample.head(5)), n_neighbors=1)
    assert (idx[:, 0] == sample.head(5).index.to_numpy()).all()  # 자기 자신이 가장 가까움
    assert CLUSTER_NAMES_PATH.exists()


@built
def test_situation_profiles_have_prototypes():
    import json
    profiles = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    for p in profiles.values():
        assert len(p["prototypes"]) == N_PROTOTYPES
        assert abs(sum(q["share"] for q in p["prototypes"]) - 1) < 0.01
        assert set(p["prototypes"][0]["values"]) == set(FEATURES)
