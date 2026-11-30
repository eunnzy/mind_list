"""최신 K-pop 추가: ReccoBeats에서 아티스트별 곡을 받아 datasets/processed/extra_kpop.csv로 저장.

실행:  python -m machine_learning.add_kpop      (처음 20~40분, 이후엔 캐시로 수십 초)
그다음: python -m machine_learning.train        (catalog·NN 인덱스에 합쳐짐)

- 기존 데이터셋은 2022년 10월에서 멈춰 있고 한국 곡이 거의 없음 → 보완
- scaler·K-means는 다시 학습하지 않음. 새 곡은 저장된 모델로 군집만 판정 (train.py)
- 값의 한계: 데이터셋 이후 곡은 ReccoBeats 자체 분석값 (스포티파이 원본과 비교 불가)
"""
from __future__ import annotations

import re

import pandas as pd

from machine_learning import reccobeats as rb
from machine_learning.data import (
    AUDIO_FEATURES, GENRE_SEP, LOUDNESS_FLOOR, MAX_DURATION_MS, MAX_SPEECHINESS, MIN_DURATION_MS,
    OUTPUT_COLUMNS, PROCESSED_DIR, load_clean, read_tracks, write_tracks,
)

EXTRA_PATH = PROCESSED_DIR / "extra_kpop.csv"
EXTRA_COLUMNS = OUTPUT_COLUMNS + ["release_date", "source"]
SOURCE = "reccobeats"
GENRE = "k-pop"
MAX_ALBUMS_PER_ARTIST = 40   # 최신 앨범부터

# 세대·장르(아이돌, 솔로, 발라드, 밴드, 힙합·R&B)가 고르게 섞이도록 고른 아티스트
ARTISTS = [
    # 아이돌 (2세대~5세대)
    "BIGBANG", "Girls' Generation", "SHINee", "EXO", "Red Velvet", "MAMAMOO", "TWICE", "BLACKPINK",
    "BTS", "SEVENTEEN", "NCT 127", "NCT DREAM", "Stray Kids", "ATEEZ", "ITZY", "TOMORROW X TOGETHER",
    "ENHYPEN", "aespa", "IVE", "LE SSERAFIM", "NewJeans", "NMIXX", "STAYC", "fromis_9", "(G)I-DLE",
    "ZEROBASEONE", "RIIZE", "BOYNEXTDOOR", "KISS OF LIFE", "TWS", "ILLIT", "BABYMONSTER", "PLAVE",
    "MEOVV", "Hearts2Hearts", "izna", "ALLDAY PROJECT", "NCT WISH", "QWER",
    # 솔로
    "IU", "Jung Kook", "Jimin", "V", "JENNIE", "ROSÉ", "LISA", "JISOO", "TAEYEON", "G-DRAGON", "TAEMIN",
    "Hwasa", "SUNMI", "Lim Young Woong", "WOODZ",
    # 발라드·밴드·인디
    "AKMU", "10CM", "Paul Kim", "BOL4", "DAY6", "LUCY", "Car, the garden", "HYUKOH", "Jannabi",
    # 힙합·R&B
    "ZICO", "Crush", "DEAN", "Heize", "Jay Park", "pH-1", "BIG Naughty", "PSY",
]

# 원곡만 남기기 (리믹스·인스트·다른 언어 버전 등 제외)
VERSION_PATTERN = re.compile(
    r"\b(?:inst\.?|instrumental|remix|mix|sped ?up|slowed|nightcore|acapella|a cappella|karaoke|"
    r"live|ver\.?|version|edit|demo|mr|off vocal|remaster(?:ed)?|8d)\b",
    re.IGNORECASE,
)
SKIP_ALBUM_TYPES = {"compilation"}
# 이름이 3자 미만이라 검색이 안 되는 아티스트 → 대표곡으로 찾음
SEED_TRACKS = {"IU": "Love wins all", "V": "Love Me Again"}


def norm(s: str) -> str:
    return re.sub(r"[\W_]+", "", str(s).casefold())


def collect() -> pd.DataFrame:
    rows, missing = [], []
    for name in ARTISTS:
        artist = rb.find_artist(name, SEED_TRACKS.get(name))
        if artist is None:
            missing.append(name)
            continue
        albums = [a for a in rb.artist_albums(artist["id"]) if a.get("albumType") not in SKIP_ALBUM_TYPES]
        albums.sort(key=lambda a: a.get("releaseDate") or "", reverse=True)
        n_before = len(rows)
        for album in albums[:MAX_ALBUMS_PER_ARTIST]:
            for t in rb.album_tracks(album["id"]):
                names = [a["name"] for a in t["artists"]]
                if artist["name"] not in names:           # 피처링으로만 참여한 곡 제외
                    continue
                rows.append({
                    "track_id": rb.spotify_id(t), "track_name": t["trackTitle"],
                    "artists": GENRE_SEP.join(names), "album_name": album["name"],
                    "popularity": t.get("popularity") or album.get("popularity") or 0,
                    "duration_ms": t.get("durationMs"), "release_date": album.get("releaseDate"),
                    "main_artist": artist["name"],
                })
        print(f"  {name:<22} 앨범 {len(albums):>3}개 → 곡 {len(rows) - n_before:>4}개")
    if missing:
        print("ReccoBeats에서 못 찾은 아티스트:", ", ".join(missing))
    return pd.DataFrame(rows)


def clean_extra(raw: pd.DataFrame, existing: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """수집한 곡 정제. 기준은 기존 정제(data.py)와 같게 + 원곡만 + 기존 카탈로그와 중복 제거."""
    steps = []

    def log(name, frame):
        steps.append({"step": name, "rows": len(frame)})
        print(f"  {name:<30} {len(frame):>6,}")

    df = raw.drop_duplicates("track_id")
    log("수집 (track_id 중복 제거)", df)
    df = df[~df["track_name"].str.contains(VERSION_PATTERN)]
    log("리믹스·인스트·다른 버전 제외", df)
    df = df[~df["track_id"].isin(existing["track_id"])]
    key_existing = set(existing["track_name"].map(norm) + "|" + existing["artists"].map(norm))
    df = df[~(df["track_name"].map(norm) + "|" + df["artists"].map(norm)).isin(key_existing)]
    log("기존 데이터셋에 있는 곡 제외", df)
    df = df.sort_values(["popularity", "release_date"], ascending=[False, True])
    df = df.drop_duplicates(["track_name", "artists"])     # 같은 곡이 여러 앨범에 실린 경우
    log("곡명+아티스트 중복 제거", df)

    feats = rb.audio_features(df["track_id"].tolist())
    feat_df = pd.DataFrame.from_dict(feats, orient="index")[AUDIO_FEATURES]
    df = df.join(feat_df, on="track_id", how="inner")
    log("특성값 있는 곡만", df)
    df = df[df["tempo"] > 0]
    df = df[df["duration_ms"].between(MIN_DURATION_MS, MAX_DURATION_MS)]
    df = df[df["speechiness"] <= MAX_SPEECHINESS]
    log("tempo·길이·speechiness 기준", df)
    df["loudness"] = df["loudness"].clip(lower=LOUDNESS_FLOOR)

    df = df.assign(genres=[[GENRE]] * len(df), explicit=False, source=SOURCE)  # explicit 정보는 API에 없음
    return df[EXTRA_COLUMNS].reset_index(drop=True), steps


def load_extra() -> pd.DataFrame | None:
    return read_tracks(EXTRA_PATH) if EXTRA_PATH.exists() else None


def main() -> None:
    print("아티스트별 수집")
    raw = collect()
    print("정제")
    extra, _ = clean_extra(raw, load_clean())
    write_tracks(extra, EXTRA_PATH)
    year = extra["release_date"].str[:4]
    print(f"저장: {EXTRA_PATH.name} {len(extra):,}곡  "
          f"(2022-11 이후 발매 {(extra['release_date'] >= '2022-11').sum():,}곡, 연도 {year.min()}~{year.max()})")


if __name__ == "__main__":
    main()
