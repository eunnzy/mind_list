"""예시 곡 찾기 + 비슷한 곡 추천 (추천 엔진·커스텀 툴에서 사용).

    from machine_learning.track_lookup import lookup_track, similar_to_example

    res = lookup_track("Super Shy", "NewJeans")
    res["status"]   # "catalog" | "reccobeats" | "ambiguous" | "not_found" | "error"
    res["message"]  # 화면에 그대로 보여 줄 안내 문구
    res["track"]    # 찾은 곡 (특성값 8개, cluster_id, cluster_name, source) — 못 찾으면 None
    res["candidates"]  # 후보 목록 (아티스트를 안 줬는데 여러 명이면 "이 곡 맞나요?"에 사용)

    out = similar_to_example("Super Shy", "NewJeans", n=10)
    out["lookup"]   # 위 lookup_track 결과
    out["tracks"]   # 비슷한 곡 DataFrame (distance 오름차순, 예시 곡 자신은 제외) — 못 찾으면 빈 표

순서: ① 카탈로그(데이터셋 + 추가 K-pop) → ② ReccoBeats 실시간 검색 → ③ 없으면 not_found 안내.
ReccoBeats에서 받은 곡은 catalog에 저장하지 않음 (NN 인덱스를 다시 만들어야 해서). 응답은 캐시돼서 두 번째부터 즉시.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import joblib
import pandas as pd

from machine_learning import reccobeats as rb
from machine_learning.data import load_catalog
from machine_learning.features import FEATURES, scale
from machine_learning.train import CLUSTER_NAMES, KMEANS_PATH, NN_PATH

MAX_CANDIDATES = 5
LIVE_MAX_ARTISTS = 5   # 동명이인 아티스트 비교 인원 (실시간 응답 속도용)
OUT_COLUMNS = ["track_id", "track_name", "artists", "genres", "popularity", "cluster_id", "cluster_name",
               "source", *FEATURES]

MESSAGES = {
    "catalog": "'{title}'을(를) 찾았어요.",
    "reccobeats": "'{title}'은(는) 기본 데이터에 없어서 ReccoBeats에서 새로 분석한 값을 사용했어요.",
    "ambiguous": "'{title}' 곡이 여러 개 있어요. 어떤 곡인지 골라 주세요.",
    "not_found": "'{title}' 곡을 찾을 수 없어요. 곡 제목과 가수 이름을 확인하거나, 어떤 느낌의 곡인지 알려 주세요.",
    "error": "지금은 곡 정보를 불러올 수 없어요. 잠시 후 다시 시도하거나, 어떤 느낌의 곡인지 알려 주세요.",
}


def norm(s) -> str:
    """비교용: 대소문자·공백·기호 무시."""
    return re.sub(r"[\W_]+", "", str(s).casefold())


def base_title(title: str) -> str:
    """'Seven (feat. Latto)' → 'Seven'. 괄호 안 부가 정보 제거."""
    title = str(title or "")
    return re.sub(r"\s*[\(\[].*?[\)\]]", "", title).strip() or title


@lru_cache(maxsize=1)
def _catalog() -> pd.DataFrame:
    cat = load_catalog()
    cat = cat.assign(track_name=cat["track_name"].fillna(""), artists=cat["artists"].fillna(""))
    return cat.assign(_title=cat["track_name"].map(lambda t: norm(base_title(t))),
                      _artists=cat["artists"].str.split(";").map(lambda a: {artist_key(x) for x in a}))


@lru_cache(maxsize=1)
def _models():
    return joblib.load(KMEANS_PATH), joblib.load(NN_PATH)


def artist_key(name) -> str:
    """아티스트 비교용 키: 악센트(é→e)·앞의 The·기호·대소문자·띄어쓰기 무시."""
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"^\s*the\s+", "", s, flags=re.IGNORECASE)
    return norm(s)


def artist_match_level(names, artist: str | None) -> int:
    """곡의 아티스트 목록(names)과 찾는 아티스트가 얼마나 같은지.

    2: 표기가 같음 (대소문자·띄어쓰기·기호만 무시)       ROSÉ = Rosé, HEIZE = Heize
    1: 악센트·앞의 The까지 무시하면 같음                  Beatles = The Beatles, Beyonce = Beyoncé
    0: 다름 (부분 일치는 쓰지 않음: I.N≠Minos, cold≠Coldplay)
    아티스트를 안 주면 2. 같은 제목 후보가 여러 개면 keep_best_artist_matches로 2를 우선한다
    (ROSÉ로 찾을 때 The Rose 제외).
    """
    if not artist or not artist_key(artist):
        return 2
    names = list(names)
    if any(norm(x) == norm(artist) for x in names):
        return 2
    if any(artist_key(x) == artist_key(artist) for x in names):
        return 1
    return 0


def artist_matches(names, artist: str | None) -> bool:
    return artist_match_level(names, artist) > 0


def keep_best_artist_matches(items: list, names_of, artist: str | None) -> list:
    """items 중 아티스트가 가장 잘 맞는 단계(2 > 1)의 항목만 남긴다. 하나도 안 맞으면 빈 목록."""
    levels = [artist_match_level(names_of(item), artist) for item in items]
    best = max(levels, default=0)
    return [item for item, level in zip(items, levels) if best and level == best]


def _result(status: str, title: str, track: dict | None = None, candidates: list[dict] | None = None) -> dict:
    return {"status": status, "message": MESSAGES[status].format(title=title),
            "track": track, "candidates": candidates or []}


def _from_catalog(title: str, artist: str | None) -> pd.DataFrame:
    cat = _catalog()
    hit = cat[cat["_title"] == norm(base_title(title))]
    keep = keep_best_artist_matches(list(hit.index), lambda i: hit.at[i, "artists"].split(";"), artist)
    return hit.loc[keep].sort_values("popularity", ascending=False)


def _from_reccobeats(title: str, artist: str | None) -> list[dict]:
    """ReccoBeats 검색 결과 중 제목·아티스트가 맞는 곡 (인기도 순)."""
    data = rb.get("track/search", searchText=base_title(title), size=50) or {}
    want = norm(base_title(title))
    hits = []
    for t in data.get("content", []):
        names = [a["name"] for a in t["artists"]]
        if norm(base_title(t["trackTitle"])) != want:
            continue
        hits.append({"track_id": rb.spotify_id(t), "track_name": t["trackTitle"], "artists": ";".join(names),
                     "popularity": t.get("popularity") or 0})
    hits = keep_best_artist_matches(hits, lambda h: h["artists"].split(";"), artist)
    if not hits and artist and len(artist.strip()) >= 3:
        # 'Golden'처럼 흔한 제목은 검색 50건 안에 없을 수 있음 → 아티스트 곡 목록에서 다시 찾기
        found = rb.find_artist(artist.strip(), max_candidates=LIVE_MAX_ARTISTS)
        for t in rb.paged(f"artist/{found['id']}/track", max_pages=4) if found else []:
            if norm(base_title(t["trackTitle"])) == want:
                hits.append({"track_id": rb.spotify_id(t), "track_name": t["trackTitle"],
                             "artists": ";".join(a["name"] for a in t["artists"]), "popularity": t.get("popularity") or 0})
    return sorted(hits, key=lambda h: -h["popularity"])


def _ambiguous(rows: list[dict]) -> bool:
    """아티스트가 서로 다른 후보가 2개 이상이면 되묻는다."""
    return len({norm(r["artists"]) for r in rows}) > 1


def lookup_track(title: str, artist: str | None = None) -> dict:
    """예시 곡의 특성값 찾기: 카탈로그 → ReccoBeats → 없음."""
    title = (title or "").strip()
    if not title:
        return _result("not_found", title)

    # ① 카탈로그
    hit = _from_catalog(title, artist)
    if len(hit):
        cands = hit[OUT_COLUMNS].head(MAX_CANDIDATES).to_dict("records")
        if not artist and _ambiguous(cands):
            return _result("ambiguous", title, cands[0], cands)
        return _result("catalog", title, cands[0], cands)

    # ② ReccoBeats
    try:
        hits = _from_reccobeats(title, artist)
        if not hits:
            return _result("not_found", title)
        feats = rb.audio_features([h["track_id"] for h in hits[:MAX_CANDIDATES]])
    except Exception:   # 네트워크 오류·429 재시도 실패 등 → 추천은 멈추지 않고 안내만
        return _result("error", title)
    cands = []
    for h in hits[:MAX_CANDIDATES]:
        f = feats.get(h["track_id"])
        if f is None:
            continue
        values = {k: float(f[k]) for k in FEATURES}
        cid = int(_models()[0].predict(scale(values))[0])
        cands.append({**h, "genres": [], "cluster_id": cid, "cluster_name": CLUSTER_NAMES[cid],
                      "source": "reccobeats", **values})
    if not cands:
        return _result("not_found", title)
    if not artist and _ambiguous(cands):
        return _result("ambiguous", title, cands[0], cands)
    return _result("reccobeats", title, cands[0], cands)


def similar_tracks(track: dict, n: int = 10) -> pd.DataFrame:
    """곡(특성값 8개 포함 dict)과 가까운 카탈로그 곡 n개. 같은 곡(다른 버전 포함)은 제외."""
    _, nn = _models()
    cat = _catalog()
    dist, idx = nn.kneighbors(scale({f: track[f] for f in FEATURES}), n_neighbors=n + 10)
    out = cat.iloc[idx[0]].assign(distance=dist[0].round(4))
    same = (out["track_id"] == track.get("track_id")) | (
        (out["_title"] == norm(base_title(track.get("track_name", "")))) &
        out["_artists"].map(lambda a: bool(a & {artist_key(x) for x in str(track.get("artists", "")).split(";")}))
    )
    return out[~same].head(n)[OUT_COLUMNS + ["distance"]].reset_index(drop=True)


def similar_to_example(title: str, artist: str | None = None, n: int = 10) -> dict:
    """예시 곡을 찾아 비슷한 곡 n개. 못 찾으면 tracks는 빈 표 + 안내 문구."""
    res = lookup_track(title, artist)
    if res["status"] in ("catalog", "reccobeats"):
        return {"lookup": res, "tracks": similar_tracks(res["track"], n)}
    return {"lookup": res, "tracks": pd.DataFrame(columns=OUT_COLUMNS + ["distance"])}
