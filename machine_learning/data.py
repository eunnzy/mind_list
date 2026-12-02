"""원본 Spotify Tracks Dataset 정제 (정제 규칙: docs/데이터정제_모델계획.md 1-6).

실행:  python -m machine_learning.data
산출:  datasets/processed/clean.csv, datasets/processed/clean_steps.json

다른 모듈은 `load_clean()`으로 정제 결과를 읽는다.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "datasets" / "raw" / "dataset.csv"
PROCESSED_DIR = ROOT / "datasets" / "processed"
CLEAN_PATH = PROCESSED_DIR / "clean.csv"
# CSV에는 리스트를 못 넣으므로 genres는 "dance;pop"처럼 ;로 이어 저장 (artists와 같은 방식)
GENRE_SEP = ";"
# 엑셀에서 열어도 한글·독일어가 안 깨지도록 BOM 포함 UTF-8
CSV_ENCODING = "utf-8-sig"
STEPS_PATH = PROCESSED_DIR / "clean_steps.json"
CATALOG_PATH = PROCESSED_DIR / "catalog.csv"

AUDIO_FEATURES = [
    "danceability", "energy", "valence", "acousticness",
    "instrumentalness", "speechiness", "tempo", "loudness",
]
# clean.csv 컬럼 순서 (팀 약속: 작업 분담 문서 '주고받을 파일 약속')
OUTPUT_COLUMNS = [
    "track_id", "track_name", "artists", "album_name", "genres",
    "popularity", "explicit", "duration_ms", *AUDIO_FEATURES,
]

MIN_DURATION_MS = 60_000
MAX_DURATION_MS = 600_000
MAX_SPEECHINESS = 0.66
LOUDNESS_FLOOR = -35.0

# ── 백색소음·자연음 판정 ──────────────────────────────────────────
# 근거: sleep 장르 상위 아티스트·곡명을 직접 확인 (2026-11-27).
# 단순 'noise'/'rain'은 Kill The Noise, Extreme Noise Terror, November Rain 같은
# 실제 음악까지 잡아서 쓰지 않고, '소리 이름' 구절과 확인된 아티스트만 쓴다.
NOISE_ARTIST_PATTERN = re.compile(
    r"white noise|pink noise|brown noise|rauschen|rain sounds|regen zum schlafen|"
    r"lluvia para dormir|rain for deep sleep|rain library|nature sounds|naturger[äa]usche|"
    r"ocean waves|ocean sounds|wave sounds|waterfall sounds|sleep sounds|sleep sound library|"
    r"sound sleeping|healing sounds|thunderstorm|hair dryer|fan sounds|relaxing water|truesound|"
    r"^granular$|^silent knights$|^avslappning sound$|^outside broadcast recordings$",
    re.IGNORECASE,
)
# 곡명 키워드는 연주곡일 때만 소음으로 본다 (The Acacia Strain - Brown Noise 같은 노래 보호)
NOISE_TITLE_PATTERN = re.compile(
    r"white noise|pink noise|brown noise|loopable|air conditioner|hair dryer|"
    r"rain loop|continuous rain|waterfall sounds",
    re.IGNORECASE,
)
NOISE_TITLE_MIN_INSTRUMENTALNESS = 0.5
# sleep 장르 안에서만: 에너지는 높은데 밝기가 0에 가까우면 소음(빗소리·벽난로·폭포).
# 전체 장르에 걸면 블랙메탈·그라인드코어·테크노 1,468곡이 잡히므로 sleep으로 제한.
SLEEP_NOISE_MIN_ENERGY = 0.5
SLEEP_NOISE_MAX_VALENCE = 0.05


def load_raw(path: Path | str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.drop(columns=["Unnamed: 0"], errors="ignore")


def _artist_is_noise(artists: str) -> bool:
    return any(NOISE_ARTIST_PATTERN.search(a.strip()) for a in str(artists).split(";"))


def noise_mask(raw: pd.DataFrame) -> pd.Series:
    """원본 행 단위로 백색소음·자연음 여부 (track_genre가 필요하므로 중복 제거 전에 계산)."""
    by_artist = raw["artists"].fillna("").map(_artist_is_noise)
    by_title = raw["track_name"].fillna("").str.contains(NOISE_TITLE_PATTERN) & (
        raw["instrumentalness"] > NOISE_TITLE_MIN_INSTRUMENTALNESS
    )
    by_sleep_features = (
        (raw["track_genre"] == "sleep")
        & (raw["energy"] > SLEEP_NOISE_MIN_ENERGY)
        & (raw["valence"] < SLEEP_NOISE_MAX_VALENCE)
    )
    return by_artist | by_title | by_sleep_features


def clean(raw: pd.DataFrame, clip_loudness: bool = True) -> tuple[pd.DataFrame, list[dict]]:
    """정제 규칙 1~8을 순서대로 적용하고, 단계별 남은 곡 수를 함께 돌려준다."""
    steps: list[dict] = [{"step": "원본", "rows": len(raw)}]

    def log(name: str, frame: pd.DataFrame) -> None:
        steps.append({"step": name, "rows": len(frame)})

    # 소음 판정과 장르 목록은 원본 행 전체에서 먼저 만든다 (한 곡이 여러 장르에 중복 등록됨)
    noise_ids = set(raw.loc[noise_mask(raw), "track_id"])
    genres = raw.groupby("track_id")["track_genre"].agg(lambda g: sorted(set(g)))

    # 1. 곡명·아티스트 결측 제거
    df = raw.dropna(subset=["track_name", "artists"])
    log("1. 곡명·아티스트 결측 제거", df)

    # 2. 인기도 내림차순 정렬 후 track_id 중복 제거 (장르는 목록으로 보존)
    df = df.sort_values("popularity", ascending=False, kind="stable")
    df = df.drop_duplicates("track_id").copy()
    df["genres"] = df["track_id"].map(genres)
    log("2. track_id 중복 제거", df)

    # 3. 곡명+아티스트 중복 제거 (인기도 최고 버전만)
    df = df.drop_duplicates(["track_name", "artists"])
    log("3. 곡명+아티스트 중복 제거", df)

    # 4. tempo == 0 제거
    df = df[df["tempo"] > 0]
    log("4. tempo=0 제거", df)

    # 5. 길이 1~10분만 유지
    df = df[df["duration_ms"].between(MIN_DURATION_MS, MAX_DURATION_MS)]
    log("5. 1분 미만·10분 초과 제거", df)

    # 6. speechiness > 0.66 제거 (낭독·코미디)
    df = df[df["speechiness"] <= MAX_SPEECHINESS]
    log("6. speechiness>0.66 제거", df)

    # 7. 백색소음·자연음 제거
    df = df[~df["track_id"].isin(noise_ids)]
    log("7. 백색소음·자연음 제거", df)

    # 8. loudness 하한 clip (행 수는 그대로, 극단값만 -35dB로)
    df = df.copy()
    if clip_loudness:
        n_clipped = int((df["loudness"] < LOUDNESS_FLOOR).sum())
        df["loudness"] = df["loudness"].clip(lower=LOUDNESS_FLOOR)
        steps.append({"step": f"8. loudness < {LOUDNESS_FLOOR:g}dB clip", "rows": len(df), "clipped": n_clipped})

    df = df[OUTPUT_COLUMNS].reset_index(drop=True)
    df["explicit"] = df["explicit"].astype(bool)
    return df, steps


def write_tracks(df: pd.DataFrame, path: Path | str) -> None:
    """곡 표(clean·catalog)를 CSV로 저장. genres 리스트는 ;로 이어 붙인다."""
    out = df.copy()
    out["genres"] = out["genres"].map(GENRE_SEP.join)
    out.to_csv(path, index=False, encoding=CSV_ENCODING)


def read_tracks(path: Path | str) -> pd.DataFrame:
    """write_tracks로 저장한 CSV를 읽어 genres를 리스트로, explicit을 bool로 되돌린다."""
    # keep_default_na=False: 곡 제목이 "NA"·"None"인 곡(예: 화사 'NA')이 빈 값으로 바뀌지 않게. 빈 칸만 빈 값
    df = pd.read_csv(path, encoding=CSV_ENCODING, keep_default_na=False, na_values=[""],
                     dtype={"track_id": str, "track_name": str, "artists": str, "album_name": str, "release_date": str})
    df["genres"] = df["genres"].fillna("").map(lambda s: s.split(GENRE_SEP) if s else [])   # 장르 없는 곡은 []
    df["explicit"] = df["explicit"].astype(bool)
    return df


def save(df: pd.DataFrame, steps: list[dict]) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    write_tracks(df, CLEAN_PATH)
    STEPS_PATH.write_text(json.dumps(steps, ensure_ascii=False, indent=2), encoding="utf-8")


def load_clean(path: Path | str = CLEAN_PATH) -> pd.DataFrame:
    return read_tracks(path)


def load_catalog(path: Path | str = CATALOG_PATH) -> pd.DataFrame:
    """clean + cluster_id·cluster_name·source. `python -m machine_learning.train`으로 생성."""
    return read_tracks(path)


def main() -> None:
    df, steps = clean(load_raw())
    save(df, steps)
    for s in steps:
        extra = f"  (clip {s['clipped']}곡)" if "clipped" in s else ""
        print(f"{s['step']:<32} {s['rows']:>7,}{extra}")
    print(f"\n저장: {CLEAN_PATH.relative_to(ROOT)}, {STEPS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
