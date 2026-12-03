"""상황 분류 모델: 곡의 8개 특성으로 sleep·study·party·chill 플레이리스트에 어울릴 확률을 예측한다.

정답 라벨 = 데이터셋의 상황 태그 (그 Spotify 플레이리스트에 실렸는지). 상황마다 이진 분류기 1개.
train.py가 학습·저장하고, 카탈로그에 p_sleep·p_study·p_party·p_chill 칸을 붙인다.
"""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from machine_learning.features import FEATURES, MODELS_DIR, scale

SITUATIONS = ("sleep", "study", "party", "chill")
PROB_COLUMNS = {s: f"p_{s}" for s in SITUATIONS}
SITUATION_MODEL_PATH = MODELS_DIR / "situation_model.pkl"
RANDOM_STATE = 42
# 곡 분석에서 "~에 잘 어울린다"고 말하는 기준 확률
FIT_THRESHOLD = 0.5
SITUATION_NAMES = {"sleep": "수면", "study": "공부·집중", "party": "파티", "chill": "휴식"}
SITUATION_PHRASES = {"sleep": "잠들기 전에", "study": "공부·집중할 때", "party": "파티에서", "chill": "쉴 때"}


def situation_labels(df: pd.DataFrame) -> pd.DataFrame:
    """상황별 정답 (genres에 그 상황 태그가 있으면 True)."""
    return pd.DataFrame({s: df["genres"].map(lambda gs, s=s: s in gs) for s in SITUATIONS}, index=df.index)


def new_model() -> HistGradientBoostingClassifier:
    # 태그 곡이 전체의 0.4~1.1%뿐이라 balanced로 적은 쪽(태그 곡) 오답을 더 크게 본다
    return HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=RANDOM_STATE)


def fit_situation_models(df: pd.DataFrame, labels: pd.DataFrame | None = None) -> dict:
    """상황마다 분류기를 학습한다. labels를 주면 그 정답을 쓴다 (평가에서 일부를 숨길 때)."""
    labels = situation_labels(df) if labels is None else labels
    X = np.asarray(scale(df))
    return {s: new_model().fit(X, labels[s].to_numpy()) for s in SITUATIONS}


def predict_situations(models: dict, df) -> pd.DataFrame:
    """상황별 확률 (p_sleep …). df는 FEATURES 칸이 있는 DataFrame 또는 곡 dict 1개."""
    frame = pd.DataFrame([df]) if isinstance(df, dict) else df
    X = np.asarray(scale(frame[FEATURES]))
    return pd.DataFrame({PROB_COLUMNS[s]: m.predict_proba(X)[:, 1] for s, m in models.items()}, index=frame.index)


def save_situation_models(models: dict) -> None:
    joblib.dump(models, SITUATION_MODEL_PATH)
    load_situation_models.cache_clear()


@lru_cache(maxsize=1)
def load_situation_models() -> dict:
    if not SITUATION_MODEL_PATH.exists():
        raise FileNotFoundError(f"{SITUATION_MODEL_PATH} 없음 → python -m machine_learning.train 먼저 실행")
    return joblib.load(SITUATION_MODEL_PATH)


def situation_probs(track) -> dict:
    """곡 1개(카탈로그 행 또는 ReccoBeats 곡 dict)의 상황별 확률 {"sleep": 0.03, …}."""
    row = predict_situations(load_situation_models(), {f: float(track[f]) for f in FEATURES}).iloc[0]
    return {s: round(float(row[PROB_COLUMNS[s]]), 4) for s in SITUATIONS}


def track_situations(track) -> dict:
    """곡 분석용 상황 적합도. 카탈로그의 p_* 칸을 쓰고, 없으면 모델로 예측. 모델이 없으면 빈 결과.

    반환: {"probs": {"sleep": 0.03, …}, "best": "study" 또는 None, "name": "공부·집중" 또는 None,
           "phrase": "공부·집중할 때" 또는 None}
    best는 가장 높은 확률이 FIT_THRESHOLD 이상일 때만."""
    try:
        probs = {s: round(float(track[PROB_COLUMNS[s]]), 4) for s in SITUATIONS}
        if any(np.isnan(v) for v in probs.values()):
            raise KeyError
    except (KeyError, TypeError, ValueError):
        try:
            probs = situation_probs(track)
        except FileNotFoundError:
            return {"probs": {}, "best": None, "name": None, "phrase": None}
    best = max(probs, key=probs.get)
    if probs[best] < FIT_THRESHOLD:
        best = None
    return {"probs": probs, "best": best, "name": SITUATION_NAMES.get(best), "phrase": SITUATION_PHRASES.get(best)}
