"""Spotify 앨범 사진 · 링크 가져오기.

1순위: Spotify Web API (Client Credentials, SPOTIFY_CLIENT_ID/SECRET 필요)
2순위: Spotify oEmbed (키 없이 사용 가능, 앨범 사진 썸네일 제공)
결과는 track_id 별로 메모리 캐시된다.

[이 파일이 하는 일]
- 곡 카드에 보여 줄 앨범 사진 · Spotify 링크 · 임베드 플레이어 주소를 만든다.
- 그 곡이 Spotify 에서 실제로 재생 가능한지 확인한다 (재생 불가 곡은 추천에서 자동 교체).

[Client Credentials 란]
'앱 자체'로 로그인하는 방식이다. 사용자 계정이 필요 없어서 곡 정보 조회만 할 수 있다.
(사용자 계정에 플레이리스트를 만드는 건 spotify_export.py 의 사용자 로그인(OAuth)이 따로 필요)
"""
from __future__ import annotations

import threading                                  # 여러 스레드가 동시에 토큰을 받지 않게 잠금
import time
from concurrent.futures import ThreadPoolExecutor  # 여러 곡을 동시에(병렬로) 조회
from dataclasses import dataclass
from functools import lru_cache                    # 같은 곡은 한 번만 조회하도록 결과 기억

import requests                                    # HTTP 요청 라이브러리

from config import SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET, SPOTIFY_MARKET

TOKEN_URL = "https://accounts.spotify.com/api/token"   # 접근 토큰 발급 주소
API_URL = "https://api.spotify.com/v1"                 # Web API 기본 주소
OEMBED_URL = "https://open.spotify.com/oembed"         # 키 없이 쓰는 곡 정보(썸네일) 주소
TIMEOUT = 6                                            # 요청 하나당 최대 대기 시간(초). 넘으면 실패로 처리


# 곡 하나의 Spotify 정보를 담는 상자.
# frozen=True: 만든 뒤에는 값을 바꿀 수 없다 → 캐시에 넣어 여러 곳에서 공유해도 안전하다.
@dataclass(frozen=True)
class TrackMeta:
    track_id: str
    image_url: str | None          # 앨범 사진 주소 (없으면 None → 화면에서 대체 이미지)
    spotify_url: str               # open.spotify.com 곡 페이지
    embed_url: str                 # 앱 안에 넣는 Spotify 플레이어 주소
    album_name: str | None = None
    release_date: str | None = None
    source: str = "none"   # "api" | "oembed" | "none"   ← 어디서 가져온 정보인지
    # Spotify 에서 재생 가능한가: True / False(내려갔거나 지역 제한) / None(확인 못 함 → 가능으로 취급)
    available: bool | None = None


def track_url(track_id: str) -> str:
    """곡 페이지 주소 (브라우저 · Spotify 앱에서 열림)."""
    return f"https://open.spotify.com/track/{track_id}"


def embed_url(track_id: str) -> str:
    """앱 안에 iframe 으로 넣는 Spotify 플레이어 주소 ('▶ 이 곡 재생'에서 사용)."""
    return f"https://open.spotify.com/embed/track/{track_id}?utm_source=generator"


class SpotifyClient:
    """Spotify Web API 를 부르는 작은 클라이언트. 토큰 발급 · 재발급을 알아서 처리한다."""

    def __init__(self, client_id: str = SPOTIFY_CLIENT_ID, client_secret: str = SPOTIFY_CLIENT_SECRET):
        self.client_id, self.client_secret = client_id, client_secret
        self._token: str | None = None     # 지금 쓰는 접근 토큰 (처음엔 없음)
        self._expires = 0.0                # 토큰 만료 시각 (time.time() 기준 초)
        self._blocked_until = 0.0          # 요청 한도 초과(429)로 막힌 동안은 Web API 를 부르지 않는다
        self._lock = threading.Lock()      # fetch_many 가 8개 스레드로 동시에 부르므로 토큰 발급은 한 번에 하나만
        self._session = requests.Session() # 연결을 재사용해 요청을 빠르게

    @property
    def enabled(self) -> bool:
        """.env 에 ID 와 Secret 이 모두 있으면 True."""
        return bool(self.client_id and self.client_secret)

    @property
    def blocked(self) -> bool:
        """요청 한도 초과로 Spotify 가 알려 준 시간이 아직 지나지 않았으면 True."""
        return time.time() < self._blocked_until

    def _get_token(self) -> str:
        """접근 토큰을 돌려준다. 없거나 1분 안에 만료되면 새로 받는다 (토큰 유효 시간은 보통 1시간)."""
        with self._lock:
            if self._token and time.time() < self._expires - 60:
                return self._token
            # Client Credentials: ID/Secret 으로 '앱 자체' 토큰을 받는다
            r = self._session.post(
                TOKEN_URL, data={"grant_type": "client_credentials"},
                auth=(self.client_id, self.client_secret), timeout=TIMEOUT,
            )
            r.raise_for_status()           # 4xx/5xx 면 예외 (키가 틀렸을 때 등)
            body = r.json()
            self._token = body["access_token"]
            self._expires = time.time() + body.get("expires_in", 3600)
            return self._token

    def get_track(self, track_id: str) -> dict | None:
        """곡 정보 조회. 일시적 오류(429, 401)는 한 번만 다시 시도한다."""
        for attempt in range(2):
            r = self._session.get(
                f"{API_URL}/tracks/{track_id}", params={"market": SPOTIFY_MARKET},  # market → is_playable 포함
                headers={"Authorization": f"Bearer {self._get_token()}"}, timeout=TIMEOUT,
            )
            if r.status_code == 404:                        # 삭제된 곡
                return {"_not_found": True}
            if r.status_code == 429:                        # 요청 한도 초과
                wait = int(r.headers.get("Retry-After", "1"))   # Spotify 가 알려 준 대기 시간(초)
                if wait <= 2 and attempt == 0:              # 잠깐이면 기다렸다가 한 번만 재시도
                    time.sleep(wait)
                    continue
                # 오래 막혔으면(예: 하루 한도 초과) 기다리지 않고 그 시간 동안 Web API 를 건너뛴다
                # → 곡마다 기다리지 않고 바로 oEmbed 로 넘어간다
                self._blocked_until = time.time() + wait
                return None
            if r.status_code == 401 and attempt == 0:       # 토큰 만료
                self._token = None                          # 토큰을 버리면 다음 _get_token() 이 새로 받는다
                continue
            return r.json() if r.ok else None
        return None


# 앱 전체에서 하나만 만들어 공유하는 클라이언트 (토큰을 한 번 받아 계속 재사용)
_client = SpotifyClient()


def _from_api(track_id: str) -> TrackMeta | None:
    """1순위: Web API 로 곡 정보 조회. 키가 없거나 실패하면 None → 다음 방법(oEmbed)으로."""
    if not _client.enabled or _client.blocked:    # 키가 없거나, 요청 한도 초과로 막힌 동안
        return None
    try:
        data = _client.get_track(track_id)
    except requests.RequestException:
        return None
    if not data:
        return None
    if data.get("_not_found"):          # 404 = Spotify 에서 지워진 곡 → 재생 불가
        return TrackMeta(track_id, None, track_url(track_id), embed_url(track_id), source="api", available=False)
    album = data.get("album") or {}
    images = album.get("images") or []  # 큰 사진부터 작은 사진 순으로 들어 있다
    return TrackMeta(
        track_id=track_id,
        image_url=images[0]["url"] if images else None,   # 가장 큰 이미지 (보통 640px)
        spotify_url=(data.get("external_urls") or {}).get("spotify", track_url(track_id)),
        embed_url=embed_url(track_id),
        album_name=album.get("name"),
        release_date=album.get("release_date"),
        source="api",
        # market(KR)을 넣어 조회했으므로 '한국에서' 재생 가능한지가 온다
        available=data.get("is_playable", True),
    )


def _from_oembed(track_id: str) -> TrackMeta | None:
    """2순위: 키 없이 쓰는 oEmbed. 곡 3개 중 1개꼴로 앨범 사진이 빠져 올 수 있다."""
    try:
        r = requests.get(OEMBED_URL, params={"url": track_url(track_id)}, timeout=TIMEOUT)
        if not r.ok:
            return None
        data = r.json()
    except (requests.RequestException, ValueError):   # ValueError = 응답이 JSON 이 아닐 때
        return None
    # 내려간 곡은 oEmbed 가 200 을 주지만 제목·앨범 사진이 비어 있다 (예: Moosedrilla)
    available = bool(data.get("title") or data.get("thumbnail_url"))
    return TrackMeta(
        track_id=track_id, image_url=data.get("thumbnail_url"),
        spotify_url=track_url(track_id), embed_url=embed_url(track_id), source="oembed",
        available=available,
    )


def unavailable_ids(track_ids: list[str]) -> set[str]:
    """Spotify 에서 재생할 수 없는 곡 ID (확인 실패는 제외). 결과는 캐시된다.

    ⚠️ 추천 엔진이 쓰는 함수 (docs/FRONTEND.md 8-3)
    available 이 None(확인 실패)인 곡은 멀쩡할 수도 있으므로 빼지 않는다 → 'is False' 만 고른다.
    """
    return {t for t, m in fetch_many(list(track_ids)).items() if m.available is False}


# lru_cache: 같은 track_id 로 다시 부르면 네트워크 요청 없이 기억해 둔 결과를 돌려준다 (최대 4,096곡).
# 서버(프로세스)가 켜져 있는 동안 유지되고, 서버를 재시작하면 비워진다.
@lru_cache(maxsize=4096)
def fetch_track_meta(track_id: str) -> TrackMeta:
    """곡 하나의 정보. Web API → oEmbed → 빈 값 순서로 시도한다 (앞에서 성공하면 뒤는 안 함)."""
    return (
        _from_api(track_id)
        or _from_oembed(track_id)
        or TrackMeta(track_id, None, track_url(track_id), embed_url(track_id))   # 둘 다 실패: 사진 없이 링크만
    )


def fetch_many(track_ids: list[str], max_workers: int = 8) -> dict[str, TrackMeta]:
    """여러 곡의 앨범 사진을 병렬로 가져온다."""
    ids = list(dict.fromkeys(track_ids))   # 중복 제거 (순서는 유지)
    # 15곡을 하나씩 부르면 오래 걸리므로 최대 8곡을 동시에 조회한다
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return dict(zip(ids, ex.map(fetch_track_meta, ids)))


def is_api_enabled() -> bool:
    """사이드바 '연결 상태' 표시용: Spotify 키가 있는지."""
    return _client.enabled
