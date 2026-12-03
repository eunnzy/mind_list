"""Custom Tool: 유사곡 검색, 곡 분석."""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from machine_learning.data import load_catalog
from machine_learning.features import FEATURES, scale
from machine_learning.music_region import REGION_NAMES, regions_of, seed_region
from machine_learning.situation_model import track_situations
from machine_learning.train import NN_PATH
from recommendation.playlist import _primary_artist, _title_key, diversify
from recommendation.profile import build_target_profile
from recommendation.scoring import score_external_tracks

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
            from machine_learning.track_lookup import keep_best_artist_matches
            keep = keep_best_artist_matches(list(matched.index), lambda i: str(artists[i]).split(";"), artist)
            matched = matched.loc[keep]
        if not matched.empty:
            return matched["popularity"].idxmax()
    return None


# 기준 곡과 같은 음악권(한국·일본·라틴 …) 후보에 더하는 점수. 0이면 사용 안 함 (근거: docs/MUSIC_REGION.md)
REGION_BONUS = 0.05


def find_similar_tracks(
    track_name: str,
    artist: str | None = None,
    n: int = 10,
    *,
    min_popularity: int = 0,
    max_per_artist: int = 2,
    region_bonus: float | None = None,
) -> dict:
    """
    분위기가 비슷한 곡을 찾는다.

    반환 (JSON으로 바꿀 수 있는 dict):
      found   곡을 찾았는지
      query   기준이 된 곡 정보 (region: 기준 곡의 음악권, 정할 수 없으면 None)
      count   결과 곡 수
      tracks  비슷한 곡 목록 (가까운 순, 같은 음악권 곡에 region_bonus 가산점)
    region_bonus: 같은 음악권 가산점 (기본 REGION_BONUS, 0이면 가까운 순 그대로)
    """
    if n <= 0:
        raise ValueError("n은 1 이상이어야 합니다")
    region_bonus = REGION_BONUS if region_bonus is None else region_bonus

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

    # 같은 음악권 후보를 앞으로 (similarity 값은 그대로, 순서만 바뀜)
    seed_reg, _ = seed_region(seed_row)
    if seed_reg is not None and region_bonus:
        bonus = region_bonus * (regions_of(neighbors) == seed_reg)
        neighbors = (neighbors.assign(_score=neighbors["similarity"] + bonus)
                     .sort_values("_score", ascending=False, kind="stable"))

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
            "region": seed_reg,                                     # korean / japanese / … / global / None
            "region_name": REGION_NAMES.get(seed_reg, "알 수 없음"),  # 한국 / 일본 / … (화면·추천 이유용)
            **_situation_fields(seed_row),                            # 상황 분류 모델 (새 곡은 그 자리에서 예측)
        },
        "count": len(tracks),
        "tracks": tracks,
    }


ARTIST_COLUMNS = [c for c in SIMILAR_COLUMNS if c not in ("distance", "similarity")]

# 한글 표기 → 카탈로그의 영문 표기 (소문자). 키는 띄어쓰기 없이 적는다.
ARTIST_ALIASES = {
    "아이유": "iu",
    "방탄소년단": "bts", "비티에스": "bts",
    "블랙핑크": "blackpink",
    "트와이스": "twice",
    "에스파": "aespa",
    "세븐틴": "seventeen",
    "스트레이키즈": "stray kids",
    "투모로우바이투게더": "tomorrow x together", "투바투": "tomorrow x together", "txt": "tomorrow x together",
    "엔하이픈": "enhypen",
    "있지": "itzy",
    "레드벨벳": "red velvet",
    "엑소": "exo",
    "(여자)아이들": "(g)i-dle",
    "아이브": "ive",
    "르세라핌": "le sserafim",
    "제이홉": "j-hope",
    "정국": "jung kook",
    "슈가": "suga",
    "태연": "taeyeon",
    "싸이": "psy",
    "지드래곤": "g-dragon",
    "지코": "zico",
    "크러쉬": "crush",
}


def _normalize_artist(name: str) -> str:
    """한글 별칭이면 영문 표기로 바꾸고, 아니면 소문자로만 바꾼다."""
    q = str(name).strip().lower()
    return ARTIST_ALIASES.get(q.replace(" ", ""), q)


def _has_artist(artists, query: str) -> bool:
    """'A;B;C' 형태의 문자열에 query(정확히 같은 이름)가 있는지."""
    return query in [a.strip().lower() for a in str(artists).split(";")]


def find_artist_tracks(
    artist: str,
    n: int = 10,
    *,
    min_popularity: int = 0,
    catalog: pd.DataFrame | None = None,
) -> dict:
    """
    특정 가수의 곡을 인기순으로 찾는다. 협업곡(A;B)도 포함하고, 같은 곡의 다른 버전은 하나만 남긴다.

    반환 (JSON으로 바꿀 수 있는 dict):
      found             카탈로그에 그 가수의 곡이 있는지
      status            ok(요청한 수를 채움) / partial(카탈로그 곡이 모자람) / not_in_catalog(없음)
      next_step         "web_search"면 에이전트가 웹 검색으로 이어서 찾아야 한다. 아니면 None
      requested, count  요청한 곡 수, 실제로 돌려준 곡 수
      tracks            곡 목록 (인기순)
      suggestions       (못 찾았을 때) 비슷한 가수 이름 후보
    """
    if n <= 0:
        raise ValueError("n은 1 이상이어야 합니다")

    cat = _load_resources()[0] if catalog is None else catalog
    query = _normalize_artist(artist)
    matched = cat[cat["artists"].map(lambda s: _has_artist(s, query))] if query else cat.iloc[0:0]

    if matched.empty:
        # 못 찾았을 때: 이름에 query가 들어간 가수 후보를 알려 준다
        names = pd.Series([a.strip() for s in cat["artists"] for a in str(s).split(";")])
        close = names[names.str.lower().str.contains(query, regex=False)] if query else names.iloc[0:0]
        return {
            "found": False,
            "status": "not_in_catalog",
            "next_step": "web_search",
            "message": f"'{artist}' 가수의 곡을 카탈로그에서 찾지 못했습니다",
            "suggestions": close.value_counts().head(5).index.tolist(),
            "requested": n,
            "count": 0,
            "tracks": [],
        }

    total = len(matched)
    ranked = matched[matched["popularity"] >= min_popularity].sort_values(
        "popularity", ascending=False
    )
    picked = diversify(ranked, n=n, max_per_artist=n)  # 버전 중복만 제거하고 가수 제한은 끔

    columns = [c for c in ARTIST_COLUMNS if c in picked.columns]
    tracks = json.loads(picked[columns].to_json(orient="records", force_ascii=False))
    status = "ok" if len(tracks) >= n else "partial"
    return {
        "found": True,
        "status": status,
        "next_step": None if status == "ok" else "web_search",
        "artist": artist,
        "total_in_catalog": total,
        "requested": n,
        "count": len(tracks),
        "tracks": tracks,
    }

EXTERNAL_COLUMNS = (
    ["track_id", "track_name", "artists", "album_name", "source", "popularity"]
    + list(FEATURES)
    + ["similarity", "condition_rate", "score"]
)


def rank_external_tracks(
    items: list[dict],
    levels: dict | None = None,
    profile: dict | None = None,
    *,
    n: int = 10,
    lookup=None,
) -> dict:
    """
    웹 검색 등으로 찾은 곡 제목 목록을 분석값으로 바꾼 뒤, 목표 분위기에 가까운 순으로 정렬한다.

    items:   [{"track_name": "Hype Boy", "artist": "NewJeans"}, ...]
    levels:  목표 단계 {"energy": "low", ...}  (profile이 없을 때 사용)
    profile: build_target_profile()의 결과 (levels 대신 직접 줄 때)
    lookup:  곡 조회 함수. 기본은 A파트 lookup_track. 테스트에서는 가짜 함수를 넣는다.

    반환:
      found       분석값이 확인된 곡이 하나라도 있는지
      requested   받은 곡 수, count 돌려준 곡 수
      tracks      목표에 가까운 순서의 곡 (source로 출처 구분: dataset / reccobeats)
      unresolved  분석값을 못 구한 곡 {track_name, artist, status, message}
    """
    if n <= 0:
        raise ValueError("n은 1 이상이어야 합니다")
    if profile is None:
        if not levels:
            raise ValueError("levels 또는 profile 중 하나는 필요합니다")
        profile = build_target_profile(levels)
    if lookup is None:
        from machine_learning.track_lookup import lookup_track as lookup

    resolved, unresolved, seen = [], [], set()
    for item in items:
        name, artist = item.get("track_name"), item.get("artist")
        if not name:
            continue
        try:
            res = lookup(name, artist)
        except Exception as exc:  # 네트워크 등 외부 호출 실패는 곡 단위로 처리한다
            res = {"status": "error", "message": str(exc)}

        if res.get("status") not in ("catalog", "reccobeats"):
            unresolved.append(
                {
                    "track_name": name,
                    "artist": artist,
                    "status": res.get("status"),
                    "message": res.get("message", ""),
                }
            )
            continue

        track = dict(res["track"])
        key = (_title_key(track["track_name"]), _primary_artist(track["artists"]))
        if key in seen:  # 같은 곡의 다른 버전은 한 번만
            continue
        seen.add(key)
        resolved.append(track)

    ranked = score_external_tracks(resolved, profile)
    columns = [c for c in EXTERNAL_COLUMNS if c in ranked.columns]
    tracks = json.loads(ranked[columns].head(n).to_json(orient="records", force_ascii=False))

    return {
        "found": len(tracks) > 0,
        "requested": len(items),
        "count": len(tracks),
        "tracks": tracks,
        "unresolved": unresolved,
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


def _situation_fields(track) -> dict:
    """곡이 가장 어울리는 상황 (확률은 답변에 쓰지 않도록 넣지 않는다)."""
    fit = track_situations(track)
    return {"best_situation": fit["best"], "best_situation_name": fit["name"]}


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
      source        dataset / reccobeats (카탈로그에 없어 ReccoBeats 특성값으로 그 자리에서 예측한 곡)
      track         곡 기본 정보
      cluster_name  분위기 군집 이름 (K-means)
      features      피처별 {value, percentile, level}
      highlights    두드러지는 특징 (최대 4개)
      best_situation       가장 어울리는 상황 sleep/study/party/chill (A팀 상황 분류 모델, 뚜렷하지 않으면 None)
      best_situation_name  그 상황의 한글 이름 (수면 / 공부·집중 / 파티 / 휴식, 없으면 None)
      summary       한 줄 설명
    """
    cat = _load_resources()[0] if catalog is None else catalog

    seed = find_track(track_name, artist, catalog=cat)
    if seed is not None:
        row = cat.loc[seed]
    elif catalog is None:
        # 카탈로그에 없으면 A파트 lookup_track: ReccoBeats 특성값 + K-means 군집 예측 (상황 확률은 아래에서 예측)
        from machine_learning.track_lookup import lookup_track

        res = lookup_track(track_name, artist)
        if res["status"] not in ("catalog", "reccobeats"):
            return {
                "found": False,
                "status": res["status"],          # ambiguous / not_found / error
                "message": res["message"],
                "candidates": [{"track_name": c["track_name"], "artists": c["artists"]} for c in res["candidates"]],
            }
        row = pd.Series(res["track"])
    else:
        return {
            "found": False,
            "message": f"'{track_name}' 곡을 카탈로그에서 찾지 못했습니다",
        }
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
    fit = track_situations(row)
    if fit["best"]:
        summary = f"{summary.rstrip('.')}. {fit['phrase']} 듣기 좋은 곡입니다."

    genres = row.get("genres", [])
    genres = genres.split(";") if isinstance(genres, str) else [str(g) for g in genres]

    return {
        "found": True,
        "source": str(row.get("source", "dataset")),
        "track": {
            "track_id": str(row["track_id"]),
            "track_name": name,
            "artists": str(row["artists"]),
            "album_name": str(row.get("album_name", "")),
            "genres": genres,
            "popularity": int(row.get("popularity") or 0),
            "explicit": bool(row.get("explicit", False)),
        },
        "cluster_name": cluster,
        **_situation_fields(row),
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