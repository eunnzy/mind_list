"""ReccoBeats 추천 API가 유사곡 후보로 쓸 만한지 확인하는 스크립트 (앱에는 연결되지 않음).

실행:  python -m machine_learning.check_recco_recommend "Die With A Smile" "Lady Gaga"
       python -m machine_learning.check_recco_recommend "Blueming" "IU" --size 30

출력: ReccoBeats 추천곡마다 우리 기준(8개 특성 표준화 거리) 유사도, K-means 군집, 음악권, 카탈로그 포함 여부,
      그리고 지금 앱의 카탈로그 유사곡 10곡과 평균 유사도 비교.
저장: models/check_recco_recommend.json (원본 응답 포함, 결과 공유용)
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np

from machine_learning import reccobeats as rb
from machine_learning.data import load_catalog
from machine_learning.features import FEATURES, MODELS_DIR, scale
from machine_learning.music_region import REGION_NAMES, artist_region
from machine_learning.track_lookup import lookup_track
from machine_learning.train import CLUSTER_NAMES

OUT_PATH = MODELS_DIR / "check_recco_recommend.json"


def similarity(a: dict, b: dict) -> float:
    """앱의 유사곡과 같은 기준: 표준화 공간 거리 → 1 / (1 + 거리)."""
    d = float(np.linalg.norm(np.asarray(scale({f: a[f] for f in FEATURES}))
                             - np.asarray(scale({f: float(b[f]) for f in FEATURES}))))
    return 1.0 / (1.0 + d)


def recommend(seed_id: str, size: int) -> tuple[list[dict], object]:
    raw = rb.get("track/recommendation", seeds=seed_id, size=size)
    items = raw.get("content", []) if isinstance(raw, dict) else (raw or [])
    return items, raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("title")
    ap.add_argument("artist", nargs="?")
    ap.add_argument("--size", type=int, default=20)
    args = ap.parse_args()

    res = lookup_track(args.title, args.artist)
    if res["status"] not in ("catalog", "reccobeats"):
        print(f"기준 곡을 찾지 못함: {res['status']} / {res['message']}")
        return
    seed = res["track"]
    print(f"[기준 곡] {seed['track_name']} - {seed['artists']}  (출처 {seed['source']}, 군집 {seed['cluster_name']}, "
          f"Spotify ID {seed['track_id']})")
    print("  " + ", ".join(f"{f} {float(seed[f]):.2f}" for f in FEATURES))

    items, raw = recommend(seed["track_id"], args.size)
    if not items:
        print(f"\nReccoBeats 추천 결과 없음. 원본 응답: {str(raw)[:300]}")
        OUT_PATH.write_text(json.dumps({"seed": seed, "raw": raw}, ensure_ascii=False, indent=2, default=str),
                            encoding="utf-8")
        return

    ids = [rb.spotify_id(t) for t in items]
    feats = rb.audio_features(ids)
    cat = load_catalog()
    in_catalog = set(cat["track_id"])
    km = joblib.load(MODELS_DIR / "kmeans.pkl")

    rows = []
    for t, sid in zip(items, ids):
        f = feats.get(sid)
        artists = ";".join(a["name"] for a in t.get("artists", []))
        row = {"track_name": t.get("trackTitle"), "artists": artists, "spotify_id": sid,
               "popularity": t.get("popularity"), "in_catalog": sid in in_catalog, "has_features": f is not None}
        if f is not None:
            values = {k: float(f[k]) for k in FEATURES}
            row.update(values)
            row["similarity"] = round(similarity(values, seed), 3)
            row["cluster"] = CLUSTER_NAMES[int(km.predict(scale(values))[0])]
            region = artist_region(artists.split(";")[0])
            row["region"] = REGION_NAMES.get(region, "알 수 없음") if region else "알 수 없음"
        rows.append(row)

    print(f"\n[ReccoBeats 추천 {len(rows)}곡]  유사도 = 앱과 같은 기준 (높을수록 비슷)")
    print(f"  {'#':>2} {'유사도':>6} {'카탈로그':>6}  {'군집':<12} {'음악권':<8} 곡")
    for i, r in enumerate(sorted(rows, key=lambda r: -r.get("similarity", -1)), 1):
        sim = f"{r['similarity']:.3f}" if r["has_features"] else "  -  "
        print(f"  {i:>2} {sim:>6} {'O' if r['in_catalog'] else 'X':>6}  {r.get('cluster', '특성값 없음'):<12} "
              f"{r.get('region', '-'):<8} {r['track_name']} - {r['artists']}")

    scored = [r["similarity"] for r in rows if r["has_features"]]
    from recommendation.tools import find_similar_tracks
    ours = find_similar_tracks(args.title, args.artist, n=10)
    our_sims = [t["similarity"] for t in ours.get("tracks", [])]
    print("\n[요약]")
    print(f"  특성값 있는 곡 {len(scored)}/{len(rows)}, 카탈로그에 없는 곡 {sum(not r['in_catalog'] for r in rows)}곡")
    if scored:
        print(f"  ReccoBeats 추천 평균 유사도 {np.mean(scored):.3f} (상위 10곡 {np.mean(sorted(scored)[-10:]):.3f})")
    if our_sims:
        print(f"  지금 앱(카탈로그 KNN) 10곡 평균 유사도 {np.mean(our_sims):.3f}")

    OUT_PATH.write_text(json.dumps({"seed": seed, "recommendations": rows, "our_top10": our_sims, "raw": raw},
                                   ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n저장: {OUT_PATH.relative_to(MODELS_DIR.parent)}")


if __name__ == "__main__":
    main()
