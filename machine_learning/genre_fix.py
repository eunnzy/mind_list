"""원본 데이터셋의 잘못된 k-pop 태그 정리.

Kaggle 원본의 k-pop 플레이리스트에는 인도 영화음악(타밀·칸나다·힌디 등)이 대량으로 섞여 있다
(k-pop 태그 899곡 중 약 450곡). 그대로 두면 "K-pop 추천"에 인도 곡이 나오고,
음악권 판정에서 인도 가수가 '한국'으로 잡힌다.

한국 곡이라는 근거가 없고 다른 음악권(인도·라틴 …)이라는 근거가 있는 곡만 k-pop 태그를 뗀다.
  한국 근거: 제목·가수·앨범에 한글 / 가수가 ReccoBeats로 직접 모은 한국 가수 (extra_*.csv)
  다른 음악권 근거: 인도 영화음악 제목 형식 '(From "영화")' / 가수의 다른 곡 장르가 주로 특정 음악권
                   / 위 근거로 뗀 곡과 같은 가수
근거가 없으면 그대로 둔다 (진짜 K-pop 태그를 잘못 떼지 않도록).
"""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from machine_learning.music_region import GENRE_REGION, REGION_GENRES

KPOP = "k-pop"
KOREAN_GENRES = set(REGION_GENRES["korean"])
HANGUL = re.compile("[가-힣]")
FILM_TITLE = re.compile(r"\(From\s*[\"“]")
MIN_OTHER_SHARE = 0.5   # 가수의 다른 장르 중 이 비율 이상이 특정 비한국 음악권이면 다른 음악권으로 본다


def _artists(value) -> list[str]:
    return [a.strip() for a in str(value).split(";") if a.strip()]


def _key(name: str) -> str:
    return name.casefold()


def korean_artist_set(extra: pd.DataFrame | None) -> set[str]:
    """ReccoBeats로 직접 모은 한국 장르(k-pop·k-indie·k-ballad·trot) 곡의 가수."""
    if extra is None or extra.empty:
        return set()
    rows = extra[extra["genres"].map(lambda gs: bool(KOREAN_GENRES & set(gs)))]
    return {_key(a) for value in rows["artists"] for a in _artists(value)}


def _other_region(genres: Counter) -> str | None:
    """k-pop을 뺀 장르들의 음악권이 한 곳(한국·글로벌 제외)에 MIN_OTHER_SHARE 이상 몰려 있으면 그 음악권."""
    total = sum(genres.values())
    if not total:
        return None
    regions = Counter()
    for g, n in genres.items():
        region = GENRE_REGION.get(g)
        if region and region != "korean":
            regions[region] += n
    if not regions:
        return None
    region, n = regions.most_common(1)[0]
    return region if n / total >= MIN_OTHER_SHARE else None


def fix_kpop_tags(dataset: pd.DataFrame, extra: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list]:
    """한국 근거 없이 다른 음악권 근거가 있는 곡에서 k-pop 태그를 뗀다. (고친 표, 태그를 뗀 행 번호)"""
    korean = korean_artist_set(extra)
    other_genres: dict[str, Counter] = {}
    for genres, artists in zip(dataset["genres"], dataset["artists"]):
        for a in _artists(artists):
            other_genres.setdefault(_key(a), Counter()).update(g for g in genres if g != KPOP)

    tagged = dataset.index[dataset["genres"].map(lambda gs: KPOP in gs)]
    undecided, removed, foreign_artists = [], [], set()
    for i in tagged:
        row = dataset.loc[i]
        names = [_key(a) for a in _artists(row["artists"])]
        text = f"{row['track_name']} {row['artists']} {row.get('album_name', '')}"
        if HANGUL.search(text) or any(n in korean for n in names):
            continue
        genres = Counter(g for g in row["genres"] if g != KPOP)
        for n in names:
            genres.update(other_genres.get(n, {}))
        if FILM_TITLE.search(str(row["track_name"])) or _other_region(genres):
            removed.append(i)
            foreign_artists.update(names)
        else:
            undecided.append((i, names))
    # 함께 부른 가수가 위 근거로 떼어진 곡의 가수면 이 곡도 뗀다 (장르가 k-pop뿐인 인도 곡). 더 늘지 않을 때까지 반복
    changed = True
    while changed:
        changed = False
        for i, names in list(undecided):
            if any(n in foreign_artists for n in names):
                removed.append(i)
                foreign_artists.update(names)
                undecided.remove((i, names))
                changed = True

    fixed = dataset.copy()
    fixed.loc[removed, "genres"] = fixed.loc[removed, "genres"].map(lambda gs: [g for g in gs if g != KPOP])
    return fixed, removed
