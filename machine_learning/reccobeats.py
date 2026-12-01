"""ReccoBeats API 호출 (무료, 키 불필요). https://reccobeats.com/docs

- 데이터셋 곡: 값이 스포티파이 원본과 동일함을 확인 (100곡, 일치율 99%)
- 이후 곡: ReccoBeats 자체 분석값. 스포티파이가 2024-11부터 신규 앱에 오디오 특성 API 제공을
  중단해 원본과 비교 검증은 불가 (HANDOFF 10장)

모든 응답은 datasets/cache/reccobeats/에 저장 → 같은 요청은 다시 보내지 않음 (중단 후 재실행 OK).
요청 사이 0.7초 대기, 429면 Retry-After만큼 기다렸다 재시도.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import requests

from machine_learning.data import ROOT

BASE = "https://api.reccobeats.com/v1"
CACHE_DIR = ROOT / "datasets" / "cache" / "reccobeats"
DELAY = 0.7
MAX_RETRY = 3
FEATURE_BATCH = 20


def _cache_path(path: str, params: dict) -> Path:
    key = path + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
    return CACHE_DIR / (hashlib.sha1(key.encode()).hexdigest() + ".json")


def get(path: str, **params) -> dict | None:
    """GET 요청 (캐시 우선). 404면 None."""
    cp = _cache_path(path, params)
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8"))
    for attempt in range(MAX_RETRY):
        try:
            r = requests.get(f"{BASE}/{path}", params=params, timeout=30)
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
            continue
        time.sleep(DELAY)
        if r.status_code == 429:
            time.sleep(int(r.headers.get("Retry-After", 10)))
            continue
        if r.status_code in (400, 404):   # 400: 검색어 3자 미만 등 잘못된 요청
            return None
        if r.ok:
            data = r.json()
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            return data
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"ReccoBeats 요청 실패: {path} {params}")


def spotify_id(item: dict) -> str:
    """ReccoBeats 객체의 href(open.spotify.com/...)에서 스포티파이 ID 추출."""
    return item["href"].rstrip("/").rsplit("/", 1)[-1]


def find_artist(name: str, seed_track: str | None = None, max_candidates: int | None = None) -> dict | None:
    """이름이 정확히 같은(대소문자 무시) 아티스트.

    검색어는 3자 이상이어야 해서 'IU'·'V' 같은 이름은 대표곡(seed_track)으로 찾는다.
    max_candidates: 동명이인을 앨범 수로 비교할 최대 인원 (실시간 조회용. 'nobody'처럼 흔한 이름은
    수십 명이라 전부 비교하면 30초 넘게 걸림). None이면 전부 비교 (수집 스크립트용).
    """
    if seed_track:
        data = get("track/search", searchText=seed_track, size=50) or {}
        cands = [a for t in data.get("content", []) for a in t["artists"]]
    else:
        cands = (get("artist/search", searchText=name) or {}).get("content", [])
    exact = list({a["id"]: a for a in cands if a["name"].casefold() == name.casefold()}.values())
    if len(exact) <= 1:
        return exact[0] if exact else None
    if max_candidates:
        exact = exact[:max_candidates]   # 검색 결과는 관련도 순
    # 동명이인(예: EXO가 여러 명) → 앨범이 가장 많은 아티스트
    def n_albums(a: dict) -> int:
        return (get(f"artist/{a['id']}/album", size=50, page=0) or {}).get("totalElements", 0)
    return max(exact, key=n_albums)


def paged(path: str, size: int = 50, max_pages: int = 10) -> list[dict]:
    out = []
    for page in range(max_pages):
        data = get(path, size=size, page=page) or {}
        out += data.get("content", [])
        if page + 1 >= data.get("totalPages", 1):
            break
    return out


def artist_albums(artist_id: str) -> list[dict]:
    return paged(f"artist/{artist_id}/album")


def album_tracks(album_id: str) -> list[dict]:
    return paged(f"album/{album_id}/track")


def audio_features(spotify_ids: list[str]) -> dict[str, dict]:
    """스포티파이 ID 목록 → {ID: 특성값}. 없는 곡은 빠짐."""
    out = {}
    for i in range(0, len(spotify_ids), FEATURE_BATCH):
        batch = spotify_ids[i:i + FEATURE_BATCH]
        data = get("audio-features", ids=",".join(batch)) or {}
        for f in data.get("content", []):
            out[spotify_id(f)] = f
    return out
