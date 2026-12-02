import numpy as np
import pandas as pd
import pytest

from machine_learning.data import CATALOG_PATH
from machine_learning.train import KMEANS_PATH

pytestmark = pytest.mark.skipif(
    not (CATALOG_PATH.exists() and KMEANS_PATH.exists()),
    reason="catalog.csv / kmeans.pkl 없음 (python -m machine_learning.train)",
)

from machine_learning.clusters import cluster_affinity, load_kmeans, predict_cluster  # noqa: E402
from machine_learning.data import load_catalog  # noqa: E402
from machine_learning.features import FEATURES, scale  # noqa: E402
from recommendation.profile import build_target_profile  # noqa: E402
from recommendation.scoring import score_candidates  # noqa: E402


def test_predict_cluster_matches_saved_labels():
    cat = load_catalog().sample(300, random_state=0)
    got = [predict_cluster(r)["id"] for r in cat[FEATURES].to_dict("records")]
    assert got == cat["cluster_id"].tolist()
    assert (load_kmeans().predict(scale(cat)) == cat["cluster_id"].to_numpy()).all()


def test_affinity_is_one_for_predicted_cluster():
    target = build_target_profile({"energy": "very_low", "instrumentalness": "high"})["target"]
    aff = cluster_affinity(target)
    assert aff.max() == pytest.approx(1.0)
    assert int(aff.argmax()) == predict_cluster(target)["id"]
    assert ((aff > 0) & (aff <= 1)).all()


def _two_equal_tracks(profile, good_cluster):
    row = dict(profile["target"])
    df = pd.DataFrame([row, row], index=[1, 2])
    df["track_name"] = ["other", "same"]
    df["popularity"] = [50, 50]
    df["cluster_id"] = [(good_cluster + 1) % 6, good_cluster]
    return df


def test_bonus_prefers_target_cluster():
    profile = build_target_profile({"energy": "low", "valence": "low"})
    cid = predict_cluster(profile["target"])["id"]
    ranked = score_candidates(_two_equal_tracks(profile, cid), profile, cluster_bonus=0.05)
    assert ranked.iloc[0]["track_name"] == "same"
    assert ranked.loc[2, "cluster_match"] == pytest.approx(1.0)


def test_bonus_zero_matches_old_formula():
    profile = build_target_profile({"energy": "low"})
    cands = load_catalog().sample(200, random_state=1)
    ranked = score_candidates(cands, profile, cluster_bonus=0.0, popularity_weight=0.2)
    expected = 0.8 * ranked["similarity"] + 0.2 * ranked["popularity"] / 100
    assert np.allclose(ranked["score"], expected)
    assert "cluster_match" not in ranked.columns


def test_bonus_keeps_order_within_same_cluster():
    profile = build_target_profile({"energy": "low"})
    cid = predict_cluster(profile["target"])["id"]
    cands = load_catalog()
    cands = cands[cands["cluster_id"] == cid].sample(200, random_state=2)
    a = score_candidates(cands, profile, cluster_bonus=0.0)
    b = score_candidates(cands, profile, cluster_bonus=0.05)
    assert list(a.index) == list(b.index)
    assert b["score"].between(0, 1).all()
