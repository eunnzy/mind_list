"""곡의 음악권(언어·지역) 판정. 유사곡 추천에서 '같은 음악권' 곡을 우선하는 데 쓴다.

왜 장르가 아니라 음악권인가
  - 데이터셋 장르는 곡의 스타일이 아니라 수집한 스포티파이 장르 플레이리스트 이름이라
    스타일 판단에는 부정확하다 (Bruno Mars 발라드도 dance). 곡 스타일은 특성값 8개가 더 정확하다.
  - 대신 장르 태그는 음악권(한국·일본·라틴·인도 …)을 구분하는 데는 쓸 만하고,
    가수가 여러 장르를 해도 음악권은 거의 바뀌지 않는다.
  - ReccoBeats에는 장르 정보가 없다 → 같은 가수의 카탈로그 곡에서 음악권을 빌린다.

    from machine_learning.music_region import seed_region, regions_of
    seed_region({"genres": [], "artists": "Lady Gaga;Bruno Mars"})   # → ("global", "artist")
    regions_of(catalog)                                              # → 곡마다 음악권 (Series)
"""
from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

import pandas as pd

from machine_learning.data import load_catalog

GLOBAL = "global"

# 음악권 → 장르. 여기 없는 장르(pop, rock, dance, jazz, classical …)는 global(영미·글로벌)
REGION_GENRES = {
    "korean": ["k-pop", "k-indie", "k-ballad", "trot"],
    "japanese": ["j-pop", "j-rock", "j-idol", "j-dance", "anime"],
    "chinese": ["cantopop", "mandopop"],
    "indian": ["indian", "pop-film"],
    "latin": ["latin", "latino", "reggaeton", "salsa", "tango", "spanish",
              "brazil", "mpb", "sertanejo", "pagode", "samba", "forro"],
    "european": ["french", "german", "swedish", "romance"],     # romance = 러시아 로망스
    "world": ["turkish", "iranian", "malay", "world-music", "afrobeat"],
}
REGION_NAMES = {"korean": "한국", "japanese": "일본", "chinese": "중화권", "indian": "인도", "latin": "라틴·브라질",
                "european": "유럽(비영어)", "world": "기타 세계", GLOBAL: "영미·글로벌"}
GENRE_REGION = {g: region for region, genres in REGION_GENRES.items() for g in genres}
MIN_ARTIST_SHARE = 0.5   # 가수 곡의 절반 이상이 같은 음악권이어야 그 음악권으로 본다 (아니면 global)


def _norm(name) -> str:
    return re.sub(r"\W+", "", str(name).casefold())


def genre_region(genre: str) -> str:
    return GENRE_REGION.get(genre, GLOBAL)


def track_region(genres) -> str | None:
    """곡의 장르 목록 → 음악권. 지역 장르가 하나라도 있으면 그 음악권 (k-pop + pop → korean).
    지역 장르가 여럿이면 가장 많이 붙은 쪽. 장르가 없으면 None."""
    genres = list(genres or [])
    if not genres:
        return None
    local = [r for r in map(genre_region, genres) if r != GLOBAL]
    return Counter(local).most_common(1)[0][0] if local else GLOBAL


def artist_region_counts(catalog: pd.DataFrame) -> dict[str, Counter]:
    """{가수 비교 키: 그 가수 곡들의 음악권 개수}. 협업곡은 참여한 가수 모두에게 센다."""
    counts: dict[str, Counter] = {}
    for genres, artists in zip(catalog["genres"], catalog["artists"]):
        region = track_region(genres)
        if region is None:
            continue
        for name in str(artists).split(";"):
            counts.setdefault(_norm(name), Counter())[region] += 1
    return counts


def region_from_counts(counts: Counter | None) -> str | None:
    """가수의 음악권: 곡의 MIN_ARTIST_SHARE 이상이 같은 음악권이면 그것, 아니면 global. 곡이 없으면 None."""
    if not counts:
        return None
    region, n = counts.most_common(1)[0]
    return region if n / sum(counts.values()) >= MIN_ARTIST_SHARE else GLOBAL


@lru_cache(maxsize=1)
def _artist_counts() -> dict[str, Counter]:
    return artist_region_counts(load_catalog())


def artist_region(name: str) -> str | None:
    """가수의 음악권 (카탈로그에 그 가수 곡이 없으면 None)."""
    return region_from_counts(_artist_counts().get(_norm(name)))


def seed_region(track: dict) -> tuple[str | None, str]:
    """기준 곡의 (음악권, 출처). 출처: genres(곡 장르) / artist(같은 가수의 카탈로그 곡) / unknown.

    카탈로그 곡은 장르로, ReccoBeats로 찾은 곡(장르 없음)은 참여 가수 중 카탈로그에 있는 가수로 정한다.
    """
    region = track_region(track.get("genres"))
    if region is not None:
        return region, "genres"
    found = [r for r in (artist_region(a) for a in str(track.get("artists", "")).split(";")) if r]
    if found:
        local = [r for r in found if r != GLOBAL]
        return (local[0] if local else GLOBAL), "artist"
    return None, "unknown"


def regions_of(df: pd.DataFrame) -> pd.Series:
    """곡 표의 곡마다 음악권 (장르 없는 곡은 None)."""
    return df["genres"].map(track_region)


if __name__ == "__main__":
    cat = load_catalog()
    share = regions_of(cat).value_counts(normalize=True)
    print("카탈로그 음악권 분포:", ", ".join(f"{REGION_NAMES[r]} {v:.1%}" for r, v in share.items()))
    for t in [{"genres": [], "artists": "Lady Gaga;Bruno Mars"}, {"genres": [], "artists": "Lim Young Woong"},
              {"genres": [], "artists": "Ado"}, {"genres": [], "artists": "Nobody Zzq"},
              {"genres": ["k-pop", "pop"], "artists": "ROSÉ;Bruno Mars"}]:
        print(f"  {t['artists']:<22} 장르 {str(t['genres']):<18} → {seed_region(t)}")
