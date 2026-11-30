"""다양성 조절, 기분 흐름 배치, 플레이리스트 추천."""
import json
import re

import pandas as pd

from recommendation.filtering import filter_candidates
from recommendation.profile import build_target_profile
from recommendation.scoring import score_candidates

FLOWS = ("keep", "up", "down", "arc")


def _title_key(title: str) -> str:
    """같은 곡의 다른 버전을 하나로 보기 위한 비교용 제목."""
    t = str(title).lower()
    t = re.split(r"\s+-\s+", t)[0]            # " - 2018 Remaster" 같은 꼬리 제거
    t = re.sub(r"[\(\[].*?[\)\]]", "", t)     # (feat. ...), [Remix] 제거
    key = re.sub(r"[^\w]+", "", t)            # 공백·기호 제거
    return key or str(title).lower()


def _primary_artist(artists: str) -> str:
    """대표 아티스트 (여러 명이면 첫 번째)."""
    return str(artists).split(";")[0].strip().lower()


def diversify(
    ranked: pd.DataFrame,
    n: int = 10,
    *,
    max_per_artist: int = 2,
) -> pd.DataFrame:
    """
    ranked: score_candidates()가 돌려준, 점수 높은 순으로 정렬된 곡 목록
    n: 최종 곡 수
    max_per_artist: 한 아티스트당 최대 곡 수

    같은 곡의 다른 버전은 점수가 높은 하나만 남긴다.
    아티스트 제한 때문에 n곡을 못 채우면 제한을 넘는 곡으로 채운다.
    """
    if n <= 0:
        raise ValueError("n은 1 이상이어야 합니다")
    if max_per_artist < 1:
        raise ValueError("max_per_artist는 1 이상이어야 합니다")

    seen = set()
    artist_count = {}
    picked, overflow = [], []

    for idx, title, artists in zip(
        ranked.index, ranked["track_name"], ranked["artists"]
    ):
        artist = _primary_artist(artists)
        key = (_title_key(title), artist)
        if key in seen:
            continue
        seen.add(key)

        if artist_count.get(artist, 0) >= max_per_artist:
            overflow.append(idx)
            continue

        artist_count[artist] = artist_count.get(artist, 0) + 1
        picked.append(idx)
        if len(picked) == n:
            break

    if len(picked) < n:
        picked += overflow[: n - len(picked)]

    return ranked.loc[picked]


def arrange_flow(
    playlist: pd.DataFrame,
    flow: str = "keep",
    *,
    by: str = "energy",
) -> pd.DataFrame:
    """
    기분 흐름에 맞게 곡 순서를 재배열한다.

    flow:
      keep  점수 순 그대로
      up    by 값이 점점 올라감 (예: 에너지가 점점 커짐)
      down  by 값이 점점 내려감 (예: 점점 차분해짐)
      arc   올라갔다가 내려옴 (중간이 정점)
    by: 흐름의 기준이 되는 피처 (energy, valence 등)
    """
    if flow not in FLOWS:
        raise ValueError(f"flow는 {FLOWS} 중 하나여야 합니다")
    if flow == "keep":
        return playlist
    if by not in playlist.columns:
        raise ValueError(f"기준 컬럼이 없습니다: {by}")

    asc = playlist.sort_values(by, ascending=True, kind="stable")
    if flow == "up":
        return asc
    if flow == "down":
        return asc.iloc[::-1]

    # arc: 오름차순에서 번갈아 뽑아 앞쪽은 올라가고 뒤쪽은 내려가게 배치
    order = list(range(0, len(asc), 2)) + list(range(1, len(asc), 2))[::-1]
    return asc.iloc[order]


TRACK_COLUMNS = [
    "track_id", "track_name", "artists", "album_name", "genres",
    "popularity", "explicit", "cluster_name",
    "danceability", "energy", "valence", "acousticness",
    "instrumentalness", "speechiness", "tempo", "loudness",
    "similarity", "condition_rate", "score",
]


def recommend_playlist(
    levels: dict,
    n: int = 10,
    *,
    flow: str = "keep",
    by: str = "energy",
    min_popularity: int = 0,
    allow_explicit: bool = True,
    max_per_artist: int = 2,
    popularity_weight: float = 0.2,
) -> dict:
    """
    levels: 목표 단계. 예: {"energy": "low", "valence": "low", "tempo": "slow"}
    n: 곡 수
    flow: 기분 흐름 (keep / up / down / arc), by: 흐름 기준 피처
    나머지: 필터링·다양성·점수 옵션

    반환 (JSON으로 바꿀 수 있는 dict):
      levels  입력한 단계
      target  피처 8개의 목표 수치
      count   곡 수
      tracks  곡 목록 (재생 순서대로)
    """
    if flow not in FLOWS:
        raise ValueError(f"flow는 {FLOWS} 중 하나여야 합니다")

    profile = build_target_profile(levels)
    candidates = filter_candidates(
        profile["ranges"],
        min_popularity=min_popularity,
        allow_explicit=allow_explicit,
        min_candidates=max(100, n * 10),
    )
    ranked = score_candidates(
        candidates, profile, popularity_weight=popularity_weight
    )
    picked = diversify(ranked, n=n, max_per_artist=max_per_artist)
    final = arrange_flow(picked, flow, by=by)

    columns = [c for c in TRACK_COLUMNS if c in final.columns]
    # to_json을 거치면 numpy 숫자가 일반 숫자로 바뀌어 JSON 직렬화가 된다
    tracks = json.loads(final[columns].to_json(orient="records", force_ascii=False))

    return {
        "levels": levels,
        "target": {k: float(v) for k, v in profile["target"].items()},
        "count": len(tracks),
        "tracks": tracks,
    }


if __name__ == "__main__":
    result = recommend_playlist(
        {"energy": "low", "valence": "low", "tempo": "slow"}, n=10, flow="up"
    )
    print(f"{result['count']}곡")
    for i, t in enumerate(result["tracks"], 1):
        print(
            f"{i:2d}. {t['track_name']} - {t['artists']}  "
            f"(energy {t['energy']:.2f}, score {t['score']:.3f})"
        )