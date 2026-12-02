"""학습된 K-means(models/kmeans.pkl)로 추천 목표값의 분위기 군집을 판정한다."""
from __future__ import annotations

from functools import lru_cache
from typing import Mapping

import joblib
import numpy as np

from machine_learning.features import FEATURES, MODELS_DIR, scale

KMEANS_PATH = MODELS_DIR / "kmeans.pkl"
# 친화도 = exp(-(중심 거리 - 최소 거리) / TEMPERATURE). 작을수록 판정 군집만 높게 받음
TEMPERATURE = 0.25


@lru_cache(maxsize=1)
def load_kmeans():
    if not KMEANS_PATH.exists():
        raise FileNotFoundError(f"{KMEANS_PATH} 없음 → python -m machine_learning.train 먼저 실행")
    return joblib.load(KMEANS_PATH)


@lru_cache(maxsize=1)
def cluster_names() -> list[str]:
    from machine_learning.train import CLUSTER_NAMES
    return list(CLUSTER_NAMES)


def centroid_distances(target: Mapping[str, float]) -> np.ndarray:
    missing = [f for f in FEATURES if f not in target]
    if missing:
        raise KeyError(f"목표값에 없는 피처: {missing}")
    x = np.asarray(scale({f: float(target[f]) for f in FEATURES}))
    return np.linalg.norm(load_kmeans().cluster_centers_ - x, axis=1)


def cluster_affinity(target: Mapping[str, float], temperature: float = TEMPERATURE) -> np.ndarray:
    """군집별 0~1 점수. 판정 군집 = 1."""
    if temperature <= 0:
        raise ValueError("temperature는 0보다 커야 합니다")
    d = centroid_distances(target)
    return np.exp(-(d - d.min()) / temperature)


def predict_cluster(target: Mapping[str, float]) -> dict:
    """kmeans.predict와 같은 판정 + 군집 이름."""
    d = centroid_distances(target)
    cid = int(d.argmin())
    return {"id": cid, "name": cluster_names()[cid], "distance": round(float(d[cid]), 4)}
