"""다양성 조절과 기분 흐름 배치."""
import re

import pandas as pd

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


if __name__ == "__main__":
    from recommendation.filtering import filter_candidates
    from recommendation.profile import build_target_profile
    from recommendation.scoring import score_candidates

    profile = build_target_profile({"energy": "low", "valence": "low", "tempo": "slow"})
    candidates = filter_candidates(profile["ranges"])
    ranked = score_candidates(candidates, profile)

    picked = diversify(ranked, n=10)
    final = arrange_flow(picked, flow="up", by="energy")
    print(final[["track_name", "artists", "energy", "score"]])