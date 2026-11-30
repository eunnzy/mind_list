"""Custom Tool: 유사곡 검색, 곡 분석."""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from machine_learning.data import load_catalog
from machine_learning.features import scale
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
            a = str(artist).strip().lower()
            matched = matched[artists[matched.index].str.contains(a, regex=False)]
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
    if seed is None:
        return {
            "found": False,
            "message": f"'{track_name}' 곡을 카탈로그에서 찾지 못했습니다",
            "count": 0,
            "tracks": [],
        }
    seed_row = cat.loc[seed]

    # 1) NN 검색 (넉넉히 가져온 뒤 걸러낸다)
    vector = np.asarray(scale(cat.loc[[seed]]))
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
        },
        "count": len(tracks),
        "tracks": tracks,
    }


if __name__ == "__main__":
    result = find_similar_tracks("Perfect", "Ed Sheeran", n=10)
    if not result["found"]:
        print(result["message"])
    else:
        q = result["query"]
        print(f"기준 곡: {q['track_name']} - {q['artists']} ({q['cluster_name']})")
        for i, t in enumerate(result["tracks"], 1):
            print(
                f"{i:2d}. {t['track_name']} - {t['artists']}  "
                f"(유사도 {t['similarity']:.3f})"
            )