"""피드백 기반 재추천: 제외(👎) / 고정(👍) / 한 곡 교체.

- 엔진은 상태를 기억하지 못하므로, 화면(또는 에이전트)이 곡 목록을 넘겨준다.
    exclude_ids : 다시 나오면 안 되는 곡 (👎 곡, 이미 보여 준 곡)
    liked_ids   : 반드시 남길 곡 (👍 곡)
- 기존 filtering / scoring / playlist 의 함수를 그대로 가져다 쓰고, 그 파일은 수정하지 않는다.
  (피드백 없이 부르면 playlist.recommend_playlist 와 같은 곡·같은 순서가 나온다)
"""
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from machine_learning.data import load_catalog
from machine_learning.features import FEATURES
from recommendation.filtering import filter_candidates
from recommendation.playlist import (
    FLOWS, TRACK_COLUMNS, _primary_artist, _title_key, arrange_flow,
)
from recommendation.preferences import apply_genre_filters, find_artist_tracks
from recommendation.profile import build_target_profile
from recommendation.scoring import score_candidates
from recommendation.tools import ARTIST_ALIASES

REPLACE_POOL = 200      # 한 곡 교체: 목표와 가까운 상위 몇 곡 안에서 고른다
VARIETY_POOL_FACTOR = 20  # 약한 무작위: 상위 n*20 곡 안에서만 흔든다


class NoCandidatesError(LookupError):
    '''조건에 맞는 곡이 없을 때 발생시키는 예외'''
    pass


class TrackNotFoundError(LookupError):
    '''카탈로그나 현재 플레이리스트에 없는 곡일 때 발생시키는 예외'''
    pass


@lru_cache(maxsize=1)
def get_catalog() -> pd.DataFrame:
    '''카탈로그를 한 번만 읽어서 재사용합니다. (다시 추천을 누를 때마다 8만 곡을 다시 읽지 않도록)'''
    return load_catalog()


def _target_cluster(target: dict) -> str | None:
    '''목표가 속한 K-means 군집 이름. 모델 파일이 없으면 None.'''
    try:
        from machine_learning.clusters import predict_cluster
        return predict_cluster(target)["name"]
    except FileNotFoundError:
        return None


def _to_records(df: pd.DataFrame) -> list:
    '''곡 표를 TRACK_COLUMNS 만 골라 JSON 으로 바꿀 수 있는 dict 리스트로 반환합니다.'''
    cols = [c for c in TRACK_COLUMNS if c in df.columns]
    return json.loads(df[cols].to_json(orient="records", force_ascii=False))


def _pick(ranked: pd.DataFrame, k: int, seen: set, artist_count: dict, max_per_artist: int) -> pd.DataFrame:
    '''
    점수 높은 순 목록에서 k곡을 고릅니다. (playlist.diversify 와 같은 규칙)
    이미 고른 곡(seen, artist_count)을 알고 있어서, 고정한 곡의 아티스트도 제한에 포함됩니다.
    '''
    if k <= 0:
        return ranked.iloc[0:0]
    picked, overflow = [], []
    for idx, title, artists in zip(ranked.index, ranked["track_name"], ranked["artists"]):
        if len(picked) == k:
            break
        artist = _primary_artist(artists)
        key = (_title_key(title), artist)
        if key in seen:                      # 같은 곡의 다른 버전
            continue
        seen.add(key)
        if artist_count.get(artist, 0) >= max_per_artist:
            overflow.append(idx)             # 아티스트 제한에 걸린 곡은 모자랄 때만 사용
            continue
        artist_count[artist] = artist_count.get(artist, 0) + 1
        picked.append(idx)
    if len(picked) < k:
        picked += overflow[: k - len(picked)]
    return ranked.loc[picked]


def _shake(ranked: pd.DataFrame, n: int, variety: float, seed) -> pd.DataFrame:
    '''점수 상위 곡들 안에서만 점수에 약간의 흔들림을 줘서 순위를 바꿉니다. (variety 0 이면 그대로)'''
    if variety <= 0 or len(ranked) < 2:
        return ranked
    pool = ranked.head(max(n * VARIETY_POOL_FACTOR, 100))
    spread = float(pool["score"].std()) or 1e-9
    noise = np.random.default_rng(seed).normal(0.0, variety * spread, len(pool))
    return pool.assign(_s=pool["score"].to_numpy() + noise).sort_values("_s", ascending=False).drop(columns="_s")


def _artist_key(name) -> str:
    '''한글 별칭(아이브 등)이면 카탈로그의 영문 표기로 바꿉니다. 아니면 그대로 둡니다.'''
    raw = str(name).strip()
    return ARTIST_ALIASES.get(raw.lower().replace(" ", ""), raw)


def _rank_artist_rows(rows: pd.DataFrame, profile: dict, levels: dict, n: int,
                      popularity_weight: float, variety: float, seed) -> pd.DataFrame:
    '''선호 아티스트 한 명의 곡을 추천 순서로 정렬합니다. 분위기 조건이 있으면 점수순, 없으면 인기순입니다.'''
    ranked = score_candidates(rows, profile, popularity_weight=popularity_weight)
    if not levels:
        return ranked.sort_values(["popularity", "score"], ascending=False, kind="stable")
    return _shake(ranked, n, variety, seed)


def _pick_preferred(artist_lists: list, k: int, seen: set, artist_count: dict) -> list:
    '''
    선호 아티스트별 순위 목록에서 한 명씩 번갈아 한 곡씩 k곡을 고릅니다. (행 번호 리스트 반환)
    아티스트당 최대 곡 수 제한은 적용하지 않고, 같은 곡의 다른 버전만 하나로 줄입니다.
    한 아티스트의 곡이 모자라면 나머지 아티스트가 그 자리를 이어서 채웁니다.
    '''
    picked = []
    cursors = [zip(df.index, df["track_name"], df["artists"]) for df in artist_lists]
    active = list(range(len(cursors)))
    while active and len(picked) < k:
        for i in list(active):
            if len(picked) == k:
                break
            for idx, title, artists in cursors[i]:
                artist = _primary_artist(artists)
                key = (_title_key(title), artist)
                if key in seen:                  # 같은 곡의 다른 버전
                    continue
                seen.add(key)
                artist_count[artist] = artist_count.get(artist, 0) + 1
                picked.append(idx)
                break
            else:                                # 이 아티스트는 더 고를 곡이 없음
                active.remove(i)
    return picked


###################################################################
# 1) 다시 추천 (제외 / 고정 / 약한 무작위)
def recommend_with_feedback(
    levels: dict,
    n: int = 10,
    *,
    flow: str = "keep",
    by: str = "energy",
    min_popularity: int = 0,
    allow_explicit: bool = True,
    max_per_artist: int = 2,
    popularity_weight: float = 0.2,
    liked_ids=(),
    exclude_ids=(),
    variety: float = 0.0,
    seed=None,
    preferred_genres=(),
    excluded_genres=(),
    preferred_artists=(),
) -> dict:
    """
    playlist.recommend_playlist 와 같은 입력 + 피드백.

    liked_ids   : 결과에 반드시 넣는 곡 (👍). 카탈로그에 없으면 무시하고 경고
    exclude_ids : 결과에서 빼는 곡 (👎, 이미 보여 준 곡). liked_ids 와 겹치면 제외가 우선
    variety     : 0 이면 매번 같은 결과, 0.2~0.5 정도면 상위 곡들 안에서 조금씩 다른 결과 (0~1)
    seed        : variety 가 있을 때 결과를 고정하고 싶으면 정수 (시연/테스트용)
    preferred_genres / excluded_genres : 선호/제외 장르 (영어·한글 이름. 곡의 장르가 하나라도 맞으면 통과)
    preferred_artists : 선호 아티스트. 그 가수 곡을 (아티스트당 최대 곡 수 제한 없이) 먼저 최대한 채우고,
                        모자란 자리만 분위기가 맞는 다른 가수 곡으로 채움 (다른 가수에는 제한 유지).
                        여러 명이면 번갈아 고름. 분위기 조건이 없으면 인기순, 있으면 분위기 점수순.

    반환: playlist.recommend_playlist 와 같은 dict + liked_ids(실제로 남긴 곡), preferences(적용된 장르/아티스트), warnings
    """
    if flow not in FLOWS:
        raise ValueError(f"flow는 {FLOWS} 중 하나여야 합니다")
    if n <= 0:
        raise ValueError("n은 1 이상이어야 합니다")

    cat = get_catalog()
    warnings = []
    exclude = {str(x) for x in exclude_ids}
    liked = [str(x) for x in dict.fromkeys(liked_ids)]

    # [1단계] 고정할 곡 정리 (제외와 겹치면 제외 우선, 카탈로그에 없으면 무시, n 을 넘으면 앞에서부터)
    conflict = [t for t in liked if t in exclude]
    if conflict:
        warnings.append(f"고정과 제외에 모두 들어 있는 곡 {len(conflict)}개는 제외했습니다")
    liked = [t for t in liked if t not in exclude]
    known = set(cat.loc[cat["track_id"].isin(liked), "track_id"])
    if len(known) < len(liked):
        warnings.append(f"카탈로그에 없는 고정 곡 {len(liked) - len(known)}개는 무시했습니다")
    liked = [t for t in liked if t in known]
    if len(liked) > n:
        warnings.append(f"고정 곡이 {len(liked)}곡이라 앞의 {n}곡만 남겼습니다")
        liked = liked[:n]

    # [2단계] 선호/제외 장르로 카탈로그를 먼저 좁힌 뒤, 단계 조건으로 후보를 뽑는다
    #         (제외할 곡이 많아도 후보가 모자라지 않게 넉넉히 확보)
    profile = build_target_profile(levels)
    pool_cat, applied, pref_warnings = apply_genre_filters(cat, preferred_genres, excluded_genres)
    warnings += pref_warnings
    if pool_cat.empty:
        raise NoCandidatesError("선호/제외 장르에 맞는 곡이 없습니다")
    candidates = filter_candidates(
        profile["ranges"],
        min_popularity=min_popularity,
        allow_explicit=allow_explicit,
        min_candidates=max(100, n * 10) + len(exclude) + len(liked),
        catalog=pool_cat,
    )

    # 선호 아티스트 곡은 일반 후보와 따로 모은다 (장르 제한은 받지 않되 제외 장르·선정성·인기도·제외/고정 곡은 지킨다)
    artist_lists, found_artists, missing_artists = [], [], []
    for name in preferred_artists or ():
        rows, found, _ = find_artist_tracks(cat, [_artist_key(name)])
        if not found:
            missing_artists.append(str(name))
            continue
        found_artists.append(str(name))
        rows, _, _ = apply_genre_filters(rows, [], excluded_genres)
        rows = rows[rows["popularity"] >= min_popularity]
        if not allow_explicit:
            rows = rows[~rows["explicit"].astype(bool)]
        rows = rows[~rows["track_id"].isin(exclude | set(liked))]
        if not rows.empty:
            artist_lists.append(_rank_artist_rows(rows, profile, levels, n, popularity_weight, variety, seed))
    if missing_artists:
        warnings.append(f"카탈로그에서 찾지 못한 선호 아티스트는 무시했습니다: {missing_artists}")
    artist_pool = pd.concat(artist_lists) if artist_lists else candidates.iloc[0:0]
    artist_pool = artist_pool[~artist_pool.index.duplicated()]      # 협업곡이 두 아티스트 목록에 겹칠 때

    # 일반 후보에서는 선호 아티스트 곡을 뺀다 (그 곡들은 위에서 이미 따로 처리)
    candidates = candidates[~candidates["track_id"].isin(exclude | set(liked) | set(artist_pool["track_id"]))]

    # [3단계] 고정한 곡 -> 선호 아티스트 곡(제한 없음) -> 남은 자리만 다양성 규칙으로 다른 가수 곡 채움
    seen, artist_count = set(), {}
    liked_df = score_candidates(cat[cat["track_id"].isin(liked)], profile, popularity_weight=popularity_weight)
    for title, artists in zip(liked_df["track_name"], liked_df["artists"]):
        artist = _primary_artist(artists)
        seen.add((_title_key(title), artist))
        artist_count[artist] = artist_count.get(artist, 0) + 1
    slots = n - len(liked_df)
    artist_df = artist_pool.loc[_pick_preferred(artist_lists, slots, seen, artist_count)]

    # 다른 가수 곡으로 채울 때의 목표: 분위기 조건이 없으면 고른 가수 곡들의 평균 분위기(그 가수와 비슷한 곡),
    # 있으면 그 조건 그대로
    fill_profile = profile
    if not levels and len(artist_df):
        fill_profile = {"target": {f: float(artist_df[f].mean()) for f in FEATURES}, "ranges": {}}
    ranked = score_candidates(candidates, fill_profile, popularity_weight=popularity_weight)
    ranked = _shake(ranked, n, variety, seed)
    rest = _pick(ranked, slots - len(artist_df), seen, artist_count, max_per_artist)
    if found_artists and len(artist_df) < slots and len(rest):
        warnings.append(
            f"선호 아티스트({', '.join(found_artists)})의 추천 가능한 곡이 {len(artist_df)}곡뿐이라 "
            f"나머지 {len(rest)}곡은 비슷한 분위기의 다른 가수 곡으로 채웠습니다")

    final = pd.concat([liked_df, artist_df, rest])
    if len(liked_df):        # 고정 곡이 맨 앞에 몰리지 않도록 점수순으로 다시 놓고 흐름 배치
        final = final.sort_values("score", ascending=False, kind="stable")
    final = arrange_flow(final, flow, by=by)
    if len(final) < n:
        warnings.append(f"후보가 부족해 {len(final)}곡만 추천합니다")

    return {
        "levels": levels,
        "target": {k: float(v) for k, v in profile["target"].items()},
        "target_cluster": _target_cluster(profile["target"]),
        "count": len(final),
        "tracks": _to_records(final),
        "liked_ids": liked,
        "preferences": {**applied, "artists": found_artists, "missing_artists": missing_artists,
                        "artist_track_count": len(artist_df)},
        "warnings": warnings,
    }


###################################################################
# 2) 한 곡만 교체 (👎)
def replace_track(
    levels: dict,
    current_ids,
    replace_id: str,
    *,
    exclude_ids=(),
    min_popularity: int = 0,
    allow_explicit: bool = True,
    max_per_artist: int = 2,
    popularity_weight: float = 0.2,
    preferred_genres=(),
    excluded_genres=(),
) -> dict:
    """
    현재 플레이리스트에서 곡 하나만 다른 곡으로 바꿉니다. 나머지 곡과 순서는 그대로입니다.

    current_ids : 현재 플레이리스트의 track_id 목록 (재생 순서대로)
    replace_id  : 바꿀 곡의 track_id (current_ids 안에 있어야 함)
    exclude_ids : 새 곡으로 나오면 안 되는 곡 (이전에 👎 한 곡 등)
    preferred_genres / excluded_genres : 원래 플레이리스트의 장르 조건 (새 곡도 같은 조건을 지킴)

    새 곡은 목표(levels)와 가까운 상위 곡들 중에서, 빠지는 곡과 에너지·밝기가 가장 비슷한 곡입니다.
    (현재 곡들, 제외 곡, 같은 곡의 다른 버전, 아티스트 제한에 걸리는 곡은 후보에서 뺌)

    반환: levels, target, replaced, track(새 곡), count, tracks(교체된 전체 목록, 같은 순서), warnings
    """
    cat = get_catalog()
    ids = list(dict.fromkeys(str(x) for x in current_ids))
    replace_id = str(replace_id)
    if replace_id not in ids:
        raise TrackNotFoundError(f"현재 플레이리스트에 없는 곡입니다: {replace_id}")

    rows = cat[cat["track_id"].isin(ids)]
    pos = dict(zip(rows["track_id"], rows.index))      # track_id -> 카탈로그 행 번호
    missing = [t for t in ids if t not in pos]
    if missing:
        raise TrackNotFoundError(f"카탈로그에 없는 곡이 있습니다: {missing}")

    old = cat.loc[pos[replace_id]]
    kept = [cat.loc[pos[t]] for t in ids if t != replace_id]

    # 후보에서 뺄 것: 현재 곡, 제외 곡, 남는 곡/빠지는 곡의 다른 버전, 아티스트 제한에 걸리는 곡
    blocked = set(ids) | {str(x) for x in exclude_ids}
    bad_keys = {(_title_key(r["track_name"]), _primary_artist(r["artists"])) for r in kept}
    bad_keys.add((_title_key(old["track_name"]), _primary_artist(old["artists"])))
    artist_count = {}
    for r in kept:
        a = _primary_artist(r["artists"])
        artist_count[a] = artist_count.get(a, 0) + 1

    profile = build_target_profile(levels)
    pool_cat, _, _ = apply_genre_filters(cat, preferred_genres, excluded_genres)
    if pool_cat.empty:
        raise NoCandidatesError("선호/제외 장르에 맞는 곡이 없습니다")
    candidates = filter_candidates(
        profile["ranges"],
        min_popularity=min_popularity,
        allow_explicit=allow_explicit,
        min_candidates=max(300, REPLACE_POOL + len(blocked)),
        catalog=pool_cat,
    )
    candidates = candidates[~candidates["track_id"].isin(blocked)]
    ok = [
        (_title_key(t), _primary_artist(a)) not in bad_keys
        and artist_count.get(_primary_artist(a), 0) < max_per_artist
        for t, a in zip(candidates["track_name"], candidates["artists"])
    ]
    candidates = candidates[np.array(ok, dtype=bool)]
    if candidates.empty:
        raise NoCandidatesError("교체할 수 있는 곡이 없습니다")

    # 목표와 가까운 상위 곡들 중에서, 빠지는 곡과 에너지·밝기가 가장 비슷한 곡
    pool = score_candidates(candidates, profile, popularity_weight=popularity_weight).head(REPLACE_POOL)
    gap = (pool["energy"] - float(old["energy"])).abs() + (pool["valence"] - float(old["valence"])).abs()
    new_idx = gap.idxmin()

    order = [new_idx if t == replace_id else pos[t] for t in ids]       # 같은 자리에 새 곡
    scored = score_candidates(cat.loc[order], profile, popularity_weight=popularity_weight).loc[order]
    records = _to_records(scored)
    slot = ids.index(replace_id)

    return {
        "levels": levels,
        "target": {k: float(v) for k, v in profile["target"].items()},
        "replaced": replace_id,
        "track": records[slot],
        "count": len(records),
        "tracks": records,
        "warnings": [],
    }