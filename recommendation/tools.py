"""Custom Tool: 유사곡 검색, 곡 분석."""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from machine_learning.data import load_catalog
from machine_learning.features import FEATURES, scale
from machine_learning.train import NN_PATH
from recommendation.playlist import _primary_artist, _title_key, diversify

SIMILAR_COLUMNS = [
    "track_id", "track_name", "artists", "album_name", "genres",
    "popularity", "explicit", "cluster_name",
    "danceability", "energy", "valence", "acousticness",
    "instrumentalness", "speechiness", "tempo", "loudness",
    "distance", "similarity",
]


@lru_cache(maxsize=1)
def _load_resources():
    """카탈로그와 NN 모델은 한 번만 불러와서 재사용한다."""
    return load_catalog(), joblib.load(NN_PATH)


def find_track(query: str, artist: str | None = None, *, catalog: pd.DataFrame | None = None):
    """
    곡 이름으로 카탈로그에서 곡을 찾아 행 번호(인덱스)를 돌려준다. 없으면 None.
    1) 이름이 정확히 같은 곡을 먼저 찾고, 없으면 이름에 포함된 곡을 찾는다.
    2) artist를 주면 그 아티스트가 들어간 곡만 본다.
    3) 여러 곡이 걸리면 인기도가 가장 높은 곡을 고른다.
    """
    cat = _load_resources()[0] if catalog is None else catalog
    q = str(query).strip().lower()
    if not q:
        return None

    names = cat["track_name"].str.lower()
    artists = cat["artists"].str.lower()

    for mask in (names == q, names.str.contains(q, regex=False)):
        matched = cat[mask]
        if artist:
            from machine_learning.track_lookup import artist_matches
            ok = artists[matched.index].map(lambda s: artist_matches(str(s).split(";"), artist))
            matched = matched[ok.to_numpy(dtype=bool)]
        if not matched.empty:
            return matched["popularity"].idxmax()
    return None


def find_similar_tracks(
    track_name: str,
    artist: str | None = None,
    n: int = 10,
    *,
    min_popularity: int = 0,
    max_per_artist: int = 2,
) -> dict:
    """
    분위기가 비슷한 곡을 찾는다.

    반환 (JSON으로 바꿀 수 있는 dict):
      found   곡을 찾았는지
      query   기준이 된 곡 정보
      count   결과 곡 수
      tracks  비슷한 곡 목록 (가까운 순)
    """
    if n <= 0:
        raise ValueError("n은 1 이상이어야 합니다")

    cat, nn = _load_resources()

    seed = find_track(track_name, artist)
    if seed is not None:
        seed_row = cat.loc[seed]
        vector = np.asarray(scale(cat.loc[[seed]]))
        source = str(seed_row.get("source", "dataset"))
    else:
        # 카탈로그에 없으면 A파트 lookup_track: 표기 차이 보정 → ReccoBeats 실시간 검색·특성값 → 없으면 안내 문구
        from machine_learning.track_lookup import lookup_track

        res = lookup_track(track_name, artist)
        if res["status"] not in ("catalog", "reccobeats"):
            return {
                "found": False,
                "status": res["status"],          # ambiguous / not_found / error
                "message": res["message"],        # 화면에 그대로 보여 줄 안내 문구
                "candidates": [
                    {"track_name": c["track_name"], "artists": c["artists"]} for c in res["candidates"]
                ],
                "count": 0,
                "tracks": [],
            }
        seed_row = res["track"]
        vector = np.asarray(scale({f: seed_row[f] for f in FEATURES}))
        source = seed_row["source"]

    # 1) NN 검색 (넉넉히 가져온 뒤 걸러낸다)
    k = min(len(cat), max(n * 20, 100))
    dist, idx = nn.kneighbors(vector, n_neighbors=k)

    neighbors = cat.iloc[idx[0]].assign(distance=dist[0])
    neighbors["similarity"] = 1.0 / (1.0 + neighbors["distance"])

    # 2) 기준 곡 자신과 같은 곡의 다른 버전 제외
    seed_key = (_title_key(seed_row["track_name"]), _primary_artist(seed_row["artists"]))
    is_same_song = np.array(
        [
            (_title_key(t), _primary_artist(a)) == seed_key
            for t, a in zip(neighbors["track_name"], neighbors["artists"])
        ]
    )
    neighbors = neighbors[~is_same_song]
    neighbors = neighbors[neighbors["popularity"] >= min_popularity]

    # 3) 아티스트 반복 줄이기 (가까운 순서는 유지)
    picked = diversify(neighbors, n=n, max_per_artist=max_per_artist)

    columns = [c for c in SIMILAR_COLUMNS if c in picked.columns]
    tracks = json.loads(picked[columns].to_json(orient="records", force_ascii=False))

    return {
        "found": True,
        "query": {
            "track_id": str(seed_row["track_id"]),
            "track_name": str(seed_row["track_name"]),
            "artists": str(seed_row["artists"]),
            "cluster_name": str(seed_row.get("cluster_name", "")),
            "source": source,   # dataset / reccobeats (reccobeats = 데이터셋에 없어서 실시간으로 분석값을 받아온 곡)
        },
        "count": len(tracks),
        "tracks": tracks,
    }


# 피처별 (낮을 때 설명, 높을 때 설명). None이면 그쪽은 설명하지 않는다.
FEATURE_PHRASES = {
    "danceability": ("리듬이 느슨함", "춤추기 좋은 리듬"),
    "energy": ("조용하고 잔잔한 느낌", "강렬하고 에너지 넘치는 느낌"),
    "valence": ("어둡고 쓸쓸한 분위기", "밝고 행복한 분위기"),
    "acousticness": ("전자음 중심의 사운드", "어쿠스틱 악기 중심의 사운드"),
    "instrumentalness": (None, "보컬이 거의 없는 연주곡에 가까움"),
    "speechiness": (None, "말하듯 부르는 랩 요소가 많음"),
    "tempo": ("느린 템포", "빠른 템포"),
    "loudness": ("작은 음량", "큰 음량"),
}

# 카탈로그 분위수 기준 단계 (HANDOFF의 단계 구간과 같은 경계)
LEVELS = ("very_low", "low", "mid", "high", "very_high")
LEVEL_BOUNDS = (0.10, 0.35, 0.65, 0.90)


def _level_of(percentile: float) -> str:
    for level, bound in zip(LEVELS, LEVEL_BOUNDS):
        if percentile < bound:
            return level
    return LEVELS[-1]


def analyze_track(
    track_name: str,
    artist: str | None = None,
    *,
    catalog: pd.DataFrame | None = None,
) -> dict:
    """
    곡 하나의 분위기를 분석한다.

    반환 (JSON으로 바꿀 수 있는 dict):
      found         곡을 찾았는지
      track         곡 기본 정보
      cluster_name  분위기 군집 이름
      features      피처별 {value, percentile, level}
      highlights    두드러지는 특징 (최대 4개)
      summary       한 줄 설명
    """
    cat = _load_resources()[0] if catalog is None else catalog

    seed = find_track(track_name, artist, catalog=cat)
    if seed is None:
        return {
            "found": False,
            "message": f"'{track_name}' 곡을 카탈로그에서 찾지 못했습니다",
        }

    row = cat.loc[seed]
    cluster = str(row.get("cluster_name", ""))

    features = {}
    scored_phrases = []  # (중간에서 얼마나 먼지, 설명)
    for f in FEATURES:
        value = float(row[f])
        percentile = float((cat[f] < value).mean())  # 이 곡보다 낮은 곡의 비율
        level = _level_of(percentile)
        features[f] = {
            "value": round(value, 3),
            "percentile": round(percentile, 3),
            "level": level,
        }

        low_phrase, high_phrase = FEATURE_PHRASES[f]
        phrase = None
        if level in ("very_low", "low"):
            phrase = low_phrase
        elif level in ("high", "very_high"):
            phrase = high_phrase
        if phrase:
            scored_phrases.append((abs(percentile - 0.5), phrase))

    # 두드러지는 정도로만 정렬. 동점이면 피처 순서 그대로 (파이썬 정렬은 동점 순서를 유지함)
    scored_phrases.sort(key=lambda item: item[0], reverse=True)
    highlights = [phrase for _, phrase in scored_phrases[:4]]

    name = str(row["track_name"])
    if highlights:
        summary = f"'{name}'은(는) '{cluster}' 분위기의 곡입니다. 특징: {', '.join(highlights)}"
    else:
        summary = f"'{name}'은(는) '{cluster}' 분위기의 곡으로, 뚜렷하게 튀는 특징 없이 중간 수준입니다."

    genres = row["genres"]
    genres = genres.split(";") if isinstance(genres, str) else [str(g) for g in genres]

    return {
        "found": True,
        "track": {
            "track_id": str(row["track_id"]),
            "track_name": name,
            "artists": str(row["artists"]),
            "album_name": str(row["album_name"]),
            "genres": genres,
            "popularity": int(row["popularity"]),
            "explicit": bool(row["explicit"]),
        },
        "cluster_name": cluster,
        "features": features,
        "highlights": highlights,
        "summary": summary,
    }


if __name__ == "__main__":
    similar = find_similar_tracks("Perfect", "Ed Sheeran", n=5)
    if similar["found"]:
        q = similar["query"]
        print(f"[유사곡] 기준 곡: {q['track_name']} - {q['artists']} ({q['cluster_name']})")
        for i, t in enumerate(similar["tracks"], 1):
            print(f"{i:2d}. {t['track_name']} - {t['artists']}  (유사도 {t['similarity']:.3f})")

    print()
    analysis = analyze_track("Perfect", "Ed Sheeran")
    if analysis["found"]:
        print("[곡 분석]", analysis["summary"])
        for f, info in analysis["features"].items():
            print(f"  {f:17s} {info['value']:>8}  {info['level']}")