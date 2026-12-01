"""트로트 곡 추가: ReccoBeats에서 트로트 가수의 곡을 받아 datasets/processed/extra_trot.csv로 저장.

순서 (프로젝트 맨 위 폴더에서):
  1) python -m machine_learning.add_trot --check   이름 확인: 각 가수가 ReccoBeats에서 맞게 찾아지는지
  2) TROT_ARTISTS를 확인된 이름으로 고친 뒤
     python -m machine_learning.add_trot           수집·정제 → extra_trot.csv
  3) python -m machine_learning.train              catalog·NN 인덱스에 합쳐짐

- 수집·정제 기준은 add_kpop.py와 같다 (함수를 그대로 사용). 트로트 가수만 받으므로 K-pop 등은 다시 받지 않는다
- 장르 라벨은 trot → 추천 엔진의 '트로트' 별칭(recommendation/preferences.py)과 연결된다
- 이미 extra_kpop.csv에 있는 곡(예: 임영웅)은 train 때 add_kpop.load_extra()가 장르를 합쳐 [k-pop, trot]이 된다
- 값의 한계는 add_kpop과 같다 (ReccoBeats 자체 분석값, 최신 곡은 등록이 늦음)
"""
from __future__ import annotations

import sys

import pandas as pd

from machine_learning import reccobeats as rb
from machine_learning.add_kpop import MAX_ALBUMS_OTHER, clean_extra, collect
from machine_learning.data import PROCESSED_DIR, load_clean, read_tracks, write_tracks

TROT_PATH = PROCESSED_DIR / "extra_trot.csv"
GENRES = ["trot"]

# 한글 이름 → ReccoBeats 검색 이름 후보 (앞에서부터 시도). --check로 확인한 뒤 TROT_ARTISTS에 반영한다
CANDIDATES = {
    "임영웅": ["Lim Young Woong"],            # extra_kpop.csv에도 있음 → 장르가 합쳐짐
    "송가인": ["Song Ga In", "Song Gain"],
    "장윤정": ["Jang Yoon Jeong", "Jang Yun Jeong", "Jang Yoonjeong", "Jang Yun-jeong", "Jang Yoon-jeong"],
    "영탁": ["Young Tak", "YOUNGTAK"],
    "이찬원": ["Lee Chan Won", "Lee Chanwon", "Lee Chan-won"],
    "정동원": ["Jeong Dong Won", "JEONG DONG WON"],
    "장민호": ["Jang Min Ho", "Jang Minho", "Jang Min-ho"],
    "홍진영": ["Hong Jin Young"],
    "박현빈": ["Park Hyun Bin", "Park Hyunbin", "Park Hyun-bin"],
    "진성": ["Jin Sung", "Jinsung"],
    "김연자": ["Kim Yeon Ja", "Kim Yon Ja", "Kim Yeonja", "Kim Yeon-ja"],
    "주현미": ["Joo Hyun Mi", "Ju Hyun Mi"],
    "남진": ["Nam Jin"],
    "나훈아": ["Na Hoon A", "Na Hoon-a"],
    "태진아": ["Tae Jin Ah", "Tae Jin-ah"],
    "설운도": ["Sul Woon Do", "Seol Woon Do"],
    "손태진": ["Son Tae Jin"],
    "박서진": ["Park Seo Jin"],
    "양지은": ["Yang Ji Eun"],
    "홍지윤": ["Hong Ji Yun", "Hong Ji Yoon", "Hong Jiyun"],
    "김다현": ["Kim Da Hyun"],
    "전유진": ["Jeon Yu Jin", "Jeon Yujin"],
    "안성훈": ["Ahn Sung Hoon", "An Sung Hoon"],
}

# 수집할 이름: --check 결과(12/1)로 확정. 표기는 ReccoBeats 검색에 쓴 이름
TROT_ARTISTS = [
    "Lim Young Woong", "Song Ga In", "Jang Yoon-jeong", "YOUNGTAK", "Lee Chanwon", "Jeong Dong Won",
    "Jang Minho", "Hong Jin Young", "Park Hyun-bin", "Jin Sung", "Kim Yeonja", "Joo Hyun Mi",
    "Nam Jin", "Na Hoon A", "Sul Woon Do", "Son Tae Jin", "Park Seo Jin", "Yang Ji Eun",
    "Hong Jiyun", "Kim Da Hyun", "Jeon Yu Jin", "Ahn Sung Hoon", "Tae Jin Ah",
]
MIN_ALBUMS = 3   # --check에서 앨범이 이보다 적으면 ⚠ 표시하고 다른 표기도 시도
# 가수당 최대 곡 수 (인기도 높은 순). None이면 제한 없음.
# 원로 가수(남진·설운도·주현미)는 다시 녹음한 앨범이 많아 곡 수가 크게 늘어난다 → 비중을 맞추려면 숫자를 넣는다
MAX_TRACKS_PER_ARTIST: int | None = None # 너무 한 가수 곡만 많이 나오면 수정해서 다시 수집하면 됨

# 이름이 짧거나 동명이인이 있어 검색이 어려운 가수 → 대표곡으로 찾음 (add_kpop.SEED_TRACKS와 같은 방식)
TROT_SEED_TRACKS: dict[str, str] = {}


def trot_plan() -> dict[str, tuple[list[str], int]]:
    """add_kpop.collect()에 넘길 계획: 가수 → (장르, 앨범 수)."""
    return {name: (GENRES, MAX_ALBUMS_OTHER) for name in TROT_ARTISTS}


def _lookup(name: str) -> tuple[dict, list[dict]] | None:
    """ReccoBeats에서 아티스트와 앨범 목록(최신순). 못 찾거나 앨범이 0개면 None."""
    artist = rb.find_artist(name, TROT_SEED_TRACKS.get(name))
    if artist is None:
        return None
    albums = sorted(rb.artist_albums(artist["id"]), key=lambda a: a.get("releaseDate") or "", reverse=True)
    return (artist, albums) if albums else None


def pick_name(options: list[str], lookup=_lookup) -> tuple[str, dict, list[dict]] | None:
    """후보 표기 중 쓸 이름을 고른다. 앨범이 MIN_ALBUMS개 이상인 첫 표기, 없으면 앨범이 가장 많은 표기."""
    best = None
    for name in options:
        found = lookup(name)
        if found is None:
            continue
        artist, albums = found
        if len(albums) >= MIN_ALBUMS:
            return name, artist, albums
        if best is None or len(albums) > len(best[2]):
            best = (name, artist, albums)
    return best


def check_names() -> None:
    """후보 이름마다 ReccoBeats에서 찾은 아티스트와 최근 앨범·곡을 보여 준다 (수집 전 확인용)."""
    confirmed = []
    for korean, options in CANDIDATES.items():
        picked = pick_name(options)
        if picked is None:
            print(f"✗ {korean:<5} 못 찾음 (앨범 0개 포함): {', '.join(options)}  → 다른 표기를 CANDIDATES에 추가")
            continue
        name, artist, albums = picked
        songs = [t["trackTitle"] for t in rb.album_tracks(albums[0]["id"])[:3]]
        mark = "✓" if len(albums) >= MIN_ALBUMS else "⚠"
        print(f"{mark} {korean:<5} {name!r:<20} → {artist['name']!r}  앨범 {len(albums)}개  "
              f"최근: {albums[0].get('name', '')} ({', '.join(songs)})")
        confirmed.append(name)
    print(f"\n✓ 앨범 {MIN_ALBUMS}개 이상 / ⚠ 그보다 적음 (다른 계정이 있는지 확인)")
    print("확인된 이름 (곡이 맞는지 위 목록을 보고 판단한 뒤 TROT_ARTISTS에 반영):")
    print(confirmed)


def other_extra_ids() -> set[str]:
    """트로트 파일을 뺀 다른 추가곡 파일(extra_kpop.csv 등)의 track_id."""
    ids = set()
    for path in PROCESSED_DIR.glob("extra_*.csv"):
        if path.name != TROT_PATH.name:
            ids |= set(read_tracks(path)["track_id"])
    return ids


def limit_per_artist(df: pd.DataFrame, main_artist: pd.Series, limit: int | None) -> pd.DataFrame:
    """가수(검색한 가수 기준)마다 인기도 높은 순으로 limit곡까지만 남긴다. limit이 None이면 그대로."""
    if limit is None:
        return df
    order = df.assign(_main=main_artist).sort_values("popularity", ascending=False)
    keep = order.groupby("_main", sort=False).head(limit).index
    return df.loc[sorted(keep)].reset_index(drop=True)


def main() -> None:
    print(f"트로트 가수 {len(TROT_ARTISTS)}명 수집")
    raw = collect(trot_plan(), TROT_SEED_TRACKS)
    print("정제")
    # 데이터셋과 겹치는 곡만 뺀다. extra_kpop.csv와 겹치는 곡은 남겨서 train 때 장르를 합친다
    trot, _ = clean_extra(raw, load_clean())
    main_of = raw.drop_duplicates("track_id").set_index("track_id")["main_artist"]   # 검색한 가수 (듀엣곡도 그 가수로)
    trot = limit_per_artist(trot, trot["track_id"].map(main_of), MAX_TRACKS_PER_ARTIST)
    if MAX_TRACKS_PER_ARTIST is not None:
        print(f"  {'가수당 최대 ' + str(MAX_TRACKS_PER_ARTIST) + '곡':<30} {len(trot):>6,}")
    write_tracks(trot, TROT_PATH)

    overlap = int(trot["track_id"].isin(other_extra_ids()).sum())
    year = trot["release_date"].str[:4]
    print(f"저장: {TROT_PATH.name} {len(trot):,}곡 (연도 {year.min()}~{year.max()}), "
          f"다른 추가곡 파일(extra_kpop 등)에 이미 있던 곡 {overlap:,}곡 → train 때 장르 합침")
    by_artist = trot["track_id"].map(main_of).value_counts()
    print("  가수별 곡 수 (검색한 가수 기준, 듀엣 포함):", ", ".join(f"{a} {n}" for a, n in by_artist.items()))


if __name__ == "__main__":
    check_names() if "--check" in sys.argv else main()
