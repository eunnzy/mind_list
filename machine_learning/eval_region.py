"""유사곡에 '같은 음악권' 가산점을 줄 때의 전후 비교.

실행:  python -m machine_learning.eval_region   →  models/region_eval.json

recommendation.tools.find_similar_tracks와 같은 순서로 유사곡 10곡을 고른다.
  NN 이웃 200곡 → 같은 곡 제외 → 점수 정렬 → 아티스트당 2곡 (diversify)
점수 = 유사도(1/(1+거리)) + 가산점 x [후보 곡의 음악권 == 기준 곡의 음악권]

기준 곡 1,000곡을 두 방식으로 본다.
  catalog     : 카탈로그 곡 그대로 (음악권은 곡의 장르로)
  reccobeats  : 장르를 지운 곡 = ReccoBeats로 찾은 곡처럼 (음악권은 같은 가수의 '다른' 카탈로그 곡으로)
지표: 음악권 일치율(유사곡 중 기준 곡과 같은 음악권 비율), 분위기 차이(energy·valence·dance·acoustic 평균 차),
      평균 유사도(특성값이 얼마나 가까운지, 높을수록 좋음)
"""
from __future__ import annotations

import json
import time
from collections import Counter

import joblib
import numpy as np
import pandas as pd

from machine_learning.data import load_catalog
from machine_learning.features import MODELS_DIR, scale
from machine_learning.music_region import (
    REGION_NAMES, _norm, artist_region_counts, region_from_counts, regions_of, track_region,
)
from machine_learning.train import NN_PATH
from recommendation.playlist import _primary_artist, _title_key, diversify

EVAL_PATH = MODELS_DIR / "region_eval.json"
SEED = 0
N_SEEDS = 1000
TOP_N = 10
K = 200
BONUSES = (0.0, 0.02, 0.05, 0.1, 0.2)
MOOD = ["energy", "valence", "danceability", "acousticness"]


def similar_ids(cat, regions, nn, seed_idx, seed_region, bonus):
    """기준 곡 하나의 유사곡 행 번호 TOP_N개 (find_similar_tracks와 같은 순서)."""
    dist, idx = nn.kneighbors(np.asarray(scale(cat.iloc[[seed_idx]])), n_neighbors=K)
    nb = cat.iloc[idx[0]].assign(similarity=1.0 / (1.0 + dist[0]), region=regions.iloc[idx[0]].to_numpy())
    seed_key = (_title_key(cat.at[seed_idx, "track_name"]), _primary_artist(cat.at[seed_idx, "artists"]))
    same = [(_title_key(t), _primary_artist(a)) == seed_key for t, a in zip(nb["track_name"], nb["artists"])]
    nb = nb[~np.array(same)]
    if seed_region is not None and bonus:
        nb = nb.assign(score=nb["similarity"] + bonus * (nb["region"] == seed_region))
        nb = nb.sort_values("score", ascending=False, kind="stable")
    return diversify(nb, n=TOP_N, max_per_artist=2)


def leave_one_out_region(counts, seed_artists, seed_track_region):
    """기준 곡 자신을 뺀 같은 가수 곡들로 음악권을 정한다 (ReccoBeats 곡 흉내)."""
    found = []
    for name in str(seed_artists).split(";"):
        c = Counter(counts.get(_norm(name), Counter()))
        if seed_track_region is not None:
            c[seed_track_region] -= 1
            c = +c                                   # 0 이하 제거
        r = region_from_counts(c)
        if r:
            found.append(r)
    local = [r for r in found if r != "global"]
    return (local[0] if local else "global") if found else None


def evaluate():
    cat = load_catalog()
    nn = joblib.load(NN_PATH)
    regions = regions_of(cat)
    counts = artist_region_counts(cat)
    seeds = np.random.default_rng(SEED).choice(len(cat), N_SEEDS, replace=False)
    mood = cat[MOOD].to_numpy()

    rows = []
    for mode in ("catalog", "reccobeats"):
        for s in seeds:
            true_region = regions.iat[s]
            seed_reg = true_region if mode == "catalog" else leave_one_out_region(counts, cat.at[s, "artists"], true_region)
            for bonus in BONUSES:
                picked = similar_ids(cat, regions, nn, s, seed_reg, bonus)
                rows.append({
                    "mode": mode, "bonus": bonus, "seed_region": true_region, "resolved": seed_reg is not None,
                    "region_match": float((picked["region"] == true_region).mean()),   # 실제 음악권 기준으로 채점
                    "mood_gap": float(np.abs(mood[cat.index.get_indexer(picked.index)] - mood[s]).mean()),
                    "similarity": float(picked["similarity"].mean()),
                })
    return pd.DataFrame(rows)


def summarize(df):
    out = {"n_seeds": N_SEEDS, "top_n": TOP_N, "bonuses": list(BONUSES), "modes": {}}
    for mode, d in df.groupby("mode"):
        overall = d.groupby("bonus")[["region_match", "mood_gap", "similarity"]].mean().round(4)
        by_region = d.groupby(["bonus", "seed_region"])["region_match"].mean().round(3).unstack()
        out["modes"][mode] = {
            "resolved_share": round(float(d[d.bonus == 0]["resolved"].mean()), 3),
            "overall": {str(b): v for b, v in overall.to_dict("index").items()},
            "region_match_by_seed_region": {str(b): v for b, v in by_region.to_dict("index").items()},
        }
    return out


def print_report(res):
    for mode, m in res["modes"].items():
        title = "카탈로그 곡 기준" if mode == "catalog" else "ReccoBeats 곡처럼 (장르 없음 → 가수로 음악권 추정)"
        print(f"\n[{title}]  음악권을 정할 수 있었던 기준 곡 {m['resolved_share']:.0%}")
        print("  가산점   음악권 일치   분위기 차이   평균 유사도")
        for b, v in m["overall"].items():
            print(f"  {b:<7}  {v['region_match']:>9.1%}   {v['mood_gap']:>10.3f}   {v['similarity']:>10.3f}")
        base, best = m["region_match_by_seed_region"]["0.0"], m["region_match_by_seed_region"]["0.05"]
        print("  음악권별 일치 (가산점 0 → 0.05):",
              ", ".join(f"{REGION_NAMES[r]} {base[r]:.0%}→{best[r]:.0%}" for r in base))


def main():
    t0 = time.time()
    res = summarize(evaluate())
    EVAL_PATH.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(res)
    print(f"\n저장: {EVAL_PATH.name}  ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
