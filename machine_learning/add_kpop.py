"""최신 곡 추가: ReccoBeats에서 아티스트별 곡을 받아 datasets/processed/extra_kpop.csv로 저장.

대상: K-pop + J-pop + 한국 인디 + 한국 발라드 (12/1 추가, 사람들이 많이 찾는 장르 보강)
  - 파일 이름은 처음 만든 그대로(extra_kpop.csv) 둠. 곡마다 genres 열에 장르가 들어감
  - 한 아티스트가 여러 목록에 있으면 장르를 모두 붙임 (예: HYUKOH → k-pop, k-indie, indie)

실행:  python -m machine_learning.add_kpop      (처음 1~2시간, 이후엔 캐시로 수십 초)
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
GENRE = "k-pop"               # genres 정보가 없을 때 기본값
MAX_ALBUMS_PER_ARTIST = 40   # 최신 앨범부터 (K-pop)
MAX_ALBUMS_OTHER = 25        # J-pop·인디·발라드 (오래 활동한 가수가 많아 최근 앨범 위주)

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

# J-pop: 최근 인기 아티스트 위주 (기존 데이터셋 j-pop 828곡은 2022년까지 + 해외 곡 섞임)
JPOP_ARTISTS = [
    "YOASOBI", "Kenshi Yonezu", "Ado", "Vaundy", "Fujii Kaze", "King Gnu", "Official HIGE DANdism",
    "Mrs. GREEN APPLE", "Aimer", "LiSA", "Eve", "ヨルシカ", "ZUTOMAYO", "Creepy Nuts", "back number",
    "RADWIMPS", "Aimyon", "SEKAI NO OWARI", "Hikaru Utada", "BUMP OF CHICKEN", "imase", "tuki.",
    "Tatsuya Kitani", "Gen Hoshino", "milet", "Uru", "Saucy Dog", "ONE OK ROCK", "Spitz", "Ikimonogakari",
    "Number_i", "Ryokuoushoku Shakai", "Novelbright", "natori",
]
# 한국 인디·밴드
KINDIE_ARTISTS = [
    "Silica Gel", "SE SO NEON", "The Black Skirts", "ADOY", "wave to earth", "The Volunteers",
    "Lee Seung Yoon", "Nerd Connection", "N.Flying", "The Rose", "Busker Busker", "Standing Egg",
    "Hanroro", "Choi Yu Ree", "Kiha & The Faces", "Peppertones", "Guckkasten", "Dragon Pony",
    "Xdinary Heroes", "Jaurim", "Nell", "Thornapple", "SURL", "O.WHEN",
    # K-pop 목록에도 있는 밴드·인디 (장르 추가로 붙음)
    "HYUKOH", "Jannabi", "Car, the garden", "10CM", "LUCY", "DAY6",
]
# 한국 발라드
KBALLAD_ARTISTS = [
    "Sung Si Kyung", "Park Hyo Shin", "Naul", "K.will", "Davichi", "Baek Z Young", "Ailee",
    "Jung Seung Hwan", "Lee Mujin", "MeloMance", "Gummy", "SG WANNABE", "Huh Gak", "Yoon Jong Shin",
    "Kim Bumsoo", "Roy Kim", "Kim Kwang Seok", "Lee Moon Sae", "Kyuhyun", "2AM", "WSG WANNABE",
    "Kim Na Young", "Lee Seok Hoon", "Lee Juck", "Paul Kim", "AKMU", "BOL4",
]
# 장르 이름 → (아티스트, 붙일 genres, 아티스트당 앨범 수)
# 'indie'는 기존 데이터셋 장르와 같은 이름이라 추천 엔진의 "인디" 필터에 바로 걸림
GENRE_GROUPS: dict[str, tuple[list[str], list[str], int]] = {
    "k-pop": (ARTISTS, ["k-pop"], MAX_ALBUMS_PER_ARTIST),
    "j-pop": (JPOP_ARTISTS, ["j-pop"], MAX_ALBUMS_OTHER),
    "k-indie": (KINDIE_ARTISTS, ["k-indie", "indie"], MAX_ALBUMS_OTHER),
    "k-ballad": (KBALLAD_ARTISTS, ["k-ballad"], MAX_ALBUMS_OTHER),
}


def artist_plan() -> dict[str, tuple[list[str], int]]:
    """아티스트 → (붙일 장르 목록, 앨범 수). 여러 목록에 있으면 장르는 합치고 앨범 수는 큰 쪽."""
    plan: dict[str, tuple[list[str], int]] = {}
    for artists, genres, n_albums in GENRE_GROUPS.values():
        for name in artists:
            old_genres, old_n = plan.get(name, ([], 0))
            plan[name] = (old_genres + [g for g in genres if g not in old_genres], max(old_n, n_albums))
    return plan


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


def collect(plan: dict[str, tuple[list[str], int]] | None = None,
            seed_tracks: dict[str, str] | None = None) -> pd.DataFrame:
    """plan(아티스트 → (장르, 앨범 수))의 곡을 수집. 기본은 이 파일의 artist_plan() (add_trot.py가 자기 목록을 넘김)."""
    seeds = {**SEED_TRACKS, **(seed_tracks or {})}
    rows, missing = [], []
    for name, (genres, n_albums) in (plan or artist_plan()).items():
        artist = rb.find_artist(name, seeds.get(name))
        if artist is None:
            missing.append(name)
            continue
        albums = [a for a in rb.artist_albums(artist["id"]) if a.get("albumType") not in SKIP_ALBUM_TYPES]
        albums.sort(key=lambda a: a.get("releaseDate") or "", reverse=True)
        n_before = len(rows)
        for album in albums[:n_albums]:
            for t in rb.album_tracks(album["id"]):
                names = [a["name"] for a in t["artists"]]
                if artist["name"] not in names:           # 피처링으로만 참여한 곡 제외
                    continue
                rows.append({
                    "track_id": rb.spotify_id(t), "track_name": t["trackTitle"],
                    "artists": GENRE_SEP.join(names), "album_name": album["name"],
                    "popularity": t.get("popularity") or album.get("popularity") or 0,
                    "duration_ms": t.get("durationMs"), "release_date": album.get("releaseDate"),
                    "main_artist": artist["name"], "genre_list": genres,
                })
        print(f"  {name:<22} 앨범 {len(albums):>3}개 → 곡 {len(rows) - n_before:>4}개  {','.join(genres)}")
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

    genres = df["genre_list"] if "genre_list" in df else pd.Series([[GENRE]] * len(df), index=df.index)
    df = df.assign(genres=genres.map(list), explicit=False, source=SOURCE)  # explicit 정보는 API에 없음
    return df[EXTRA_COLUMNS].reset_index(drop=True), steps


def load_extra() -> pd.DataFrame | None:
    """추가곡 파일(datasets/processed/extra_*.csv)을 모두 읽어 합친다. 없으면 None.

    extra_kpop.csv(이 파일) 외에 extra_trot.csv(add_trot.py) 등이 있으면 함께 읽는다.
    """
    frames = [read_tracks(p) for p in sorted(PROCESSED_DIR.glob("extra_*.csv"))]
    frames = [f for f in frames if len(f)]
    return merge_extra(frames) if frames else None


def merge_extra(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """여러 추가곡 표를 차례로 합친다. 뒤 파일의 곡이 앞 파일에 이미 있으면(같은 track_id, 또는 같은
    곡명+아티스트) 새 줄을 만들지 않고 앞 줄에 장르만 더한다. 한 파일 안의 곡은 그대로 둔다.

    예: 임영웅 곡이 extra_kpop.csv(k-pop)와 extra_trot.csv(trot)에 모두 있으면 → genres [k-pop, trot]
    """
    def song_key(df):
        return df["track_name"].map(norm) + "|" + df["artists"].map(norm)

    out = frames[0].copy()
    for new in frames[1:]:
        by_id = pd.Series(out.index, index=out["track_id"]).groupby(level=0).first()
        by_song = pd.Series(out.index, index=song_key(out)).groupby(level=0).first()
        target = new["track_id"].map(by_id).fillna(song_key(new).map(by_song))
        for row, idx in target.dropna().astype(int).items():
            merged = out.at[idx, "genres"] + [g for g in new.at[row, "genres"] if g not in out.at[idx, "genres"]]
            out.at[idx, "genres"] = merged
        out = pd.concat([out, new[target.isna()]], ignore_index=True)
    return out


def main() -> None:
    print("아티스트별 수집")
    raw = collect()
    print("정제")
    extra, _ = clean_extra(raw, load_clean())
    write_tracks(extra, EXTRA_PATH)
    year = extra["release_date"].str[:4]
    print(f"저장: {EXTRA_PATH.name} {len(extra):,}곡  "
          f"(2022-11 이후 발매 {(extra['release_date'] >= '2022-11').sum():,}곡, 연도 {year.min()}~{year.max()})")
    for g in ["k-pop", "j-pop", "k-indie", "k-ballad"]:
        print(f"  {g:<9} {extra['genres'].map(lambda gs: g in gs).sum():>6,}곡")


if __name__ == "__main__":
    main()
