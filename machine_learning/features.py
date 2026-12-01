"""모델 입력 피처와 표준화 (docs/데이터정제_모델계획.md 2-1).

- 모든 입력(데이터셋 곡, 목표 벡터, ReccoBeats 곡)은 `to_feature_frame()`을 거친다.
- StandardScaler는 정제된 카탈로그로 **1번만 fit** (`fit_scaler`, train.py에서 호출).
  이후에는 `load_scaler().transform(...)`만 쓴다. 다시 fit하면 기준 공간이 바뀐다.
- `level_to_value()`: OpenAI가 고른 단계(very_low~very_high)를 실제 특성값으로 바꾼다.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from machine_learning.data import AUDIO_FEATURES, ROOT

FEATURES: list[str] = list(AUDIO_FEATURES)

MODELS_DIR = ROOT / "models"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
LEVELS_PATH = MODELS_DIR / "feature_levels.json"

# 단계 → 카탈로그 분위수 구간(%). 목표값은 구간의 중앙 분위수(= 구간 안 곡들의 중앙값)
LEVEL_BANDS: dict[str, tuple[float, float]] = {
    "very_low": (0, 10),
    "low": (10, 35),
    "mid": (35, 65),
    "high": (65, 90),
    "very_high": (90, 100),
}
LEVELS = list(LEVEL_BANDS)

# 값이 0 근처에 몰린 피처: 곡의 67%가 instrumentalness < 0.01이라 분위수로 자르면
# very_low·low·mid가 전부 0이 된다. 그래서 very_low = '거의 0인 곡'(보컬곡)으로 따로 두고,
# 나머지 4단계는 기준값 이상인 곡들만 4등분한다.
ZERO_HEAVY: dict[str, float] = {"instrumentalness": 0.01}
NONZERO_BANDS: dict[str, tuple[float, float]] = {
    "low": (0, 25),
    "mid": (25, 50),
    "high": (50, 75),
    "very_high": (75, 100),
}
# 스키마의 tempo 단계(slow|mid|fast)도 받는다
LEVEL_ALIASES = {"slow": "low", "fast": "high"}


def to_feature_frame(data: pd.DataFrame | Mapping[str, float]) -> pd.DataFrame:
    """피처 8개만, 정해진 순서, float로. 하나라도 없거나 비어 있으면 에러."""
    df = pd.DataFrame([data]) if isinstance(data, Mapping) else data
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise KeyError(f"피처 누락: {missing}")
    out = df[FEATURES].astype(float)
    if out.isna().any().any():
        bad = out.columns[out.isna().any()].tolist()
        raise ValueError(f"피처에 빈 값: {bad}")
    return out.reset_index(drop=True)


# ── scaler ───────────────────────────────────────────────────────
def fit_scaler(catalog: pd.DataFrame, path: Path = SCALER_PATH) -> StandardScaler:
    """카탈로그 전체로 1회 fit 후 저장. train.py 말고 다른 곳에서 부르지 말 것."""
    scaler = StandardScaler().fit(to_feature_frame(catalog))
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)
    load_scaler.cache_clear()  # 새로 만들었으니 예전 캐시 버림
    return scaler


@lru_cache(maxsize=4)
def load_scaler(path: Path = SCALER_PATH) -> StandardScaler:
    """한 번 읽으면 메모리에 둔다 (추천할 때마다 파일을 다시 읽지 않게)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} 없음 → python -m machine_learning.train 먼저 실행")
    return joblib.load(path)


def scale(data, scaler: StandardScaler | None = None) -> np.ndarray:
    """to_feature_frame → transform. 결과는 표준화된 8차원 배열."""
    scaler = scaler or load_scaler()
    return scaler.transform(to_feature_frame(data))


# ── 단계 → 값 ────────────────────────────────────────────────────
def build_feature_levels(catalog: pd.DataFrame) -> dict:
    """피처별 단계의 목표값(value)과 구간(lo~hi)을 카탈로그 분위수로 계산."""
    X = to_feature_frame(catalog)

    def bands(col: pd.Series, spec: dict[str, tuple[float, float]]) -> dict:
        return {
            level: {
                "value": round(float(col.quantile((lo + hi) / 200)), 4),
                "lo": round(float(col.quantile(lo / 100)), 4),
                "hi": round(float(col.quantile(hi / 100)), 4),
            }
            for level, (lo, hi) in spec.items()
        }

    table = {}
    for f in FEATURES:
        col = X[f]
        if f in ZERO_HEAVY:
            thr = ZERO_HEAVY[f]
            zero, rest = col[col < thr], col[col >= thr]
            table[f] = {
                "very_low": {"value": round(float(zero.median()), 4), "lo": round(float(col.min()), 4), "hi": thr},
                **bands(rest, NONZERO_BANDS),
            }
            table[f]["low"]["lo"] = thr
        else:
            table[f] = bands(col, LEVEL_BANDS)
    return table


def save_feature_levels(table: dict, path: Path = LEVELS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")


@lru_cache(maxsize=4)
def load_feature_levels(path: Path = LEVELS_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} 없음 → python -m machine_learning.train 먼저 실행")
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_level(level: str) -> str:
    level = LEVEL_ALIASES.get(level, level)
    if level not in LEVEL_BANDS:
        raise ValueError(f"알 수 없는 단계 '{level}' (가능: {LEVELS + list(LEVEL_ALIASES)})")
    return level


def level_to_value(feature: str, level: str, table: dict | None = None) -> float:
    """예: level_to_value('energy', 'low') → 카탈로그 energy 10~35% 구간의 중앙값."""
    if feature not in FEATURES:
        raise KeyError(f"모르는 피처: {feature}")
    table = table or load_feature_levels()
    return table[feature][normalize_level(level)]["value"]


def level_range(feature: str, level: str, table: dict | None = None) -> tuple[float, float]:
    """단계의 값 구간(lo, hi). '조건 충족률'(목표 범위를 만족하는 곡 비율) 계산용."""
    table = table or load_feature_levels()
    band = table[feature][normalize_level(level)]
    return band["lo"], band["hi"]


# ── 단계가 없는 피처 채우기 (조건부 중앙값) ─────────────────────────
# AI는 사용자가 말한 피처만 단계를 고른다 (예: "잔잔한" → energy=low 하나).
# 나머지를 전체 곡 중앙값으로 채우면 "에너지만 낮은 평범한 팝"이 목표가 되므로,
# 주어진 단계에 맞는 곡들의 중앙값으로 채운다 (잔잔한 곡은 acousticness↑, loudness↓ …).
MIN_MATCHED = 300   # 조건에 맞는 곡이 이보다 적으면, 주어진 피처 기준으로 가장 가까운 곡 이만큼을 사용


@lru_cache(maxsize=2)
def _reference_tracks() -> pd.DataFrame:
    """조건부 중앙값을 계산할 기준 곡: 정제된 데이터셋(clean.csv) — scaler·단계값과 같은 기준."""
    from machine_learning.data import load_clean
    return to_feature_frame(load_clean())


def fill_target(levels: Mapping[str, str], table: dict | None = None,
                min_matched: int = MIN_MATCHED) -> dict[str, float]:
    """단계 dict → 피처 8개 목표값 전부.

    - 단계가 주어진 피처: `level_to_value()` 값 그대로
    - 나머지: 주어진 단계 구간에 모두 들어가는 곡들의 중앙값
      (그런 곡이 `min_matched`보다 적으면, 주어진 피처만으로 잰 거리가 가장 가까운 `min_matched`곡의 중앙값)
    - 아무 단계도 없으면 전체 곡 중앙값

        fill_target({"energy": "low"})
        → energy 0.43, acousticness 0.57, loudness -9.7 … (전체 중앙값이면 acousticness 0.18, loudness -7.0)
    """
    table = table or load_feature_levels()
    given = {f: normalize_level(lv) for f, lv in levels.items() if lv is not None}
    unknown = [f for f in given if f not in FEATURES]
    if unknown:
        raise KeyError(f"모르는 피처: {unknown}")

    ref = _reference_tracks()
    if not given:
        return {f: float(ref[f].median()) for f in FEATURES}

    mask = np.ones(len(ref), dtype=bool)
    for f, lv in given.items():
        lo, hi = table[f][lv]["lo"], table[f][lv]["hi"]
        mask &= (ref[f] >= lo).to_numpy() & (ref[f] <= hi).to_numpy()
    matched = ref[mask]

    if len(matched) < min_matched:
        # 조건을 동시에 만족하는 곡이 적음 (예: energy very_high + acousticness very_high)
        # → 주어진 피처만 표준화해서 목표값과 가까운 곡들로 대신
        cols = list(given)
        z = (ref[cols] - ref[cols].mean()) / ref[cols].std()
        goal = (pd.Series({f: table[f][lv]["value"] for f, lv in given.items()}) - ref[cols].mean()) / ref[cols].std()
        dist = ((z - goal) ** 2).sum(axis=1)
        matched = ref.loc[dist.nsmallest(min_matched).index]

    target = {f: float(matched[f].median()) for f in FEATURES}
    target.update({f: float(table[f][lv]["value"]) for f, lv in given.items()})
    return target
