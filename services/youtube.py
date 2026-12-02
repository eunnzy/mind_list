"""YouTube 재생 주소 만들기.

- YOUTUBE_API_KEY 가 있으면 YouTube Data API v3 search 로 실제 영상 ID 를 찾아
  watch / embed 주소를 만든다. (search 1회 = 쿼터 100, 하루 기본 10,000 → 곡을 눌렀을 때만 호출)
- 키가 없으면 YouTube / YouTube Music 검색 결과 주소를 돌려준다.
- 여러 영상 ID 로 로그인 없이 열리는 임시 재생목록 주소(watch_videos)도 만들 수 있다.

[쿼터(하루 사용량 한도) 계산]
- 곡 하나 찾기 = 검색(search.list) 100 + 재생 가능 확인(videos.list) 1 = 101
- 15곡 재생목록 ≈ 1,515 → 하루 10,000 이면 약 6번 (미국 태평양 시간 자정에 초기화)
- find_video 는 결과를 기억(lru_cache)하므로 서버가 켜져 있는 동안 같은 곡은 다시 쓰지 않는다
  (단, 쿼터 초과 · 네트워크 오류로 실패한 경우는 기억하지 않는다 → 쿼터가 풀리면 다시 찾는다)
- 찾은 영상의 ID 는 파일(.cache/youtube_videos.json)에도 적어 둔다 → 서버를 다시 켜도 같은 곡은 검색하지 않는다
  (영상 ID 만 저장하고 제목·채널 이름 등은 저장하지 않는다. '영상 없음' · 실패는 적지 않는다.
   적은 지 CACHE_DAYS(30일)가 지난 기록은 지우고 다시 찾는다 — YouTube 정책의 30일 갱신·삭제 규칙)
- 쿼터 초과(403 quotaExceeded)를 한 번 받으면 QUOTA_BLOCK 동안 API 를 부르지 않고 검색 링크로 대신한다
- 현재 사용량: Google Cloud 콘솔 → API 및 서비스 → YouTube Data API v3 → 할당량

[주소 종류]
- watch_url : youtube.com/watch?v=ID       → 새 탭에서 영상 페이지
- embed_url : youtube.com/embed/ID         → 앱 안 iframe 플레이어
- music_url : music.youtube.com/watch?v=ID → YouTube Music
"""
from __future__ import annotations

import json
import logging
import threading                                   # 여러 곡을 동시에 찾을 때 파일을 한 번에 하나씩만 쓰게
import time
from concurrent.futures import ThreadPoolExecutor  # 여러 곡을 동시에 검색
from dataclasses import dataclass
from functools import lru_cache                    # 같은 곡은 한 번만 검색 (쿼터 절약)
from urllib.parse import quote_plus                # 검색어를 주소에 넣을 수 있게 변환 (공백 → +)

import requests

from config import ROOT, YOUTUBE_API_KEY

log = logging.getLogger(__name__)

SEARCH_API = "https://www.googleapis.com/youtube/v3/search"   # 영상 검색 (쿼터 100)
VIDEOS_API = "https://www.googleapis.com/youtube/v3/videos"   # 영상 상세 정보 (쿼터 1, 최대 50개 한 번에)
YOUTUBE_REGION = "KR"   # 이 나라에서 재생 가능한 영상만 고른다
TIMEOUT = 6
# 쿼터 초과로 판단하는 403 응답의 reason 값들
QUOTA_REASONS = {"quotaExceeded", "dailyLimitExceeded"}
# 쿼터 초과를 받은 뒤 API 를 부르지 않는 시간(초). 하루 쿼터는 미국 태평양 시간 자정(한국 오후 4~5시)에 풀린다
QUOTA_BLOCK = 30 * 60
QUOTA_MESSAGE = ("YouTube 하루 사용량(쿼터)을 다 써서 일부 곡의 영상을 찾지 못했어요. "
                 "곡을 누르면 YouTube 검색 결과로 열려요. 쿼터는 매일 오후 4~5시에 초기화돼요.")

# 쿼터 초과로 막힌 동안의 종료 시각 (모든 세션이 공유. 서버를 재시작하면 0)
_quota_blocked_until = 0.0

# 찾은 영상을 적어 두는 파일 (서버를 다시 켜도 남는다. git 에는 올리지 않음: .gitignore 의 .cache/)
CACHE_PATH = ROOT / ".cache" / "youtube_videos.json"
CACHE_DAYS = 30                 # 적은 지 이만큼 지나면 지우고 다시 검색 (YouTube 정책: 30일 안에 갱신·삭제)
_cache_lock = threading.Lock()


class YouTubeAPIError(RuntimeError):
    """API 호출 실패 (네트워크 오류 등). '영상이 없음'과 달리 다음에 다시 시도해야 하므로 캐시하지 않는다."""


class YouTubeQuotaError(YouTubeAPIError):
    """하루 쿼터 초과 (403 quotaExceeded)."""


def quota_blocked() -> bool:
    """쿼터 초과로 막혀 있으면 True."""
    return time.time() < _quota_blocked_until


def _get(url: str, params: dict) -> dict:
    """YouTube Data API GET. 쿼터 초과면 YouTubeQuotaError, 그 밖의 실패는 YouTubeAPIError."""
    global _quota_blocked_until
    if quota_blocked():
        raise YouTubeQuotaError("YouTube 쿼터 초과 (차단 중)")
    try:
        r = requests.get(url, params=params, timeout=TIMEOUT)
    except requests.RequestException as e:
        raise YouTubeAPIError(f"YouTube 요청 실패: {e}") from e
    if r.status_code == 403:
        try:
            reasons = {e.get("reason") for e in r.json().get("error", {}).get("errors", [])}
        except (ValueError, AttributeError):
            reasons = set()
        if reasons & QUOTA_REASONS:
            _quota_blocked_until = time.time() + QUOTA_BLOCK
            raise YouTubeQuotaError("YouTube 쿼터 초과")
    if not r.ok:
        raise YouTubeAPIError(f"YouTube API 오류 ({r.status_code})")
    try:
        return r.json()
    except ValueError as e:
        raise YouTubeAPIError("YouTube 응답이 JSON 이 아님") from e


# 찾은 영상 하나. frozen=True → 만든 뒤 바뀌지 않아 캐시에 넣어 공유해도 안전
# 재생 주소에는 영상 ID 만 있으면 된다. 제목·채널 이름 등은 플레이어가 직접 보여 주므로 받아 두지 않는다
# (API 로 받은 데이터를 최소한으로만 보관하기 위해서).
@dataclass(frozen=True)
class YouTubeVideo:
    video_id: str          # 영상 ID (주소의 v= 뒤 11글자)

    # @property: 함수지만 video.watch_url 처럼 괄호 없이 값처럼 쓴다
    @property
    def watch_url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}"

    @property
    def embed_url(self) -> str:
        return f"https://www.youtube.com/embed/{self.video_id}"

    @property
    def music_url(self) -> str:
        return f"https://music.youtube.com/watch?v={self.video_id}"


def _query(title: str, artists: str) -> str:
    """검색어: '대표 아티스트 제목' (아티스트가 여러 명이면 ; 로 구분돼 있어 첫 번째만)."""
    artist = artists.split(";")[0].strip()
    return f"{artist} {title}"


def search_url(title: str, artists: str) -> str:
    """키가 없을 때 쓰는 YouTube 검색 결과 주소. 'audio' 를 붙여 음원 영상이 위로 오게 한다."""
    return "https://www.youtube.com/results?search_query=" + quote_plus(_query(title, artists) + " audio")


def music_search_url(title: str, artists: str) -> str:
    """키가 없을 때 쓰는 YouTube Music 검색 결과 주소."""
    return "https://music.youtube.com/search?q=" + quote_plus(_query(title, artists))


def is_api_enabled() -> bool:
    """.env 에 YOUTUBE_API_KEY 가 있으면 True (화면에서 영상 재생 · 전체 재생 버튼을 보여 줄지 결정)."""
    return bool(YOUTUBE_API_KEY)


def _playable_ids(video_ids: list[str]) -> set[str]:
    """앱 안 플레이어(임베드)로 한국에서 재생할 수 있는 영상만 골라낸다 (videos.list, 쿼터 1).

    검색 결과에는 임베드가 막혔거나, 연령 제한이거나, 한국에서 차단된 영상이 섞여 있다.
    이런 영상이 재생목록에 들어가면 플레이어에 '이 동영상은 볼 수 없습니다'가 뜬다.
    확인 자체가 실패하면 YouTubeAPIError 를 그대로 올린다 (확인 안 된 영상을 통과시키지 않는다).
    """
    # 여러 영상 ID 를 쉼표로 이어 한 번에 조회 → 영상 수와 상관없이 쿼터 1
    items = _get(VIDEOS_API, {
        "part": "status,contentDetails", "id": ",".join(video_ids), "key": YOUTUBE_API_KEY,
    }).get("items", [])
    ok = set()
    for it in items:
        st, cd = it.get("status", {}), it.get("contentDetails", {})
        region = cd.get("regionRestriction") or {}   # {"allowed": [...]} 또는 {"blocked": [...]} 또는 없음
        # 비공개 · 일부 공개이거나, 다른 사이트에 넣는 것(임베드)을 막아 둔 영상
        if st.get("privacyStatus") != "public" or not st.get("embeddable", False):
            continue
        if (cd.get("contentRating") or {}).get("ytRating") == "ytAgeRestricted":
            continue            # 연령 제한 영상은 임베드로 재생할 수 없다
        if YOUTUBE_REGION in region.get("blocked", []):          # 한국이 차단 목록에 있음
            continue
        if "allowed" in region and YOUTUBE_REGION not in region["allowed"]:   # 허용 목록이 있는데 한국이 없음
            continue
        ok.add(it["id"])
    return ok


# ── 파일 캐시: 찾은 영상을 .cache/youtube_videos.json 에 적어 둔다 ─────────────
# 모양: {"artist title": {"video_id": "…", "saved_at": 1764…}, ...}  ← 영상 ID 와 저장 시각만

def _cache_key(title: str, artists: str) -> str:
    """파일 캐시의 키 = 검색어(대표 아티스트 + 제목)를 소문자로. 검색어가 같으면 결과도 같다."""
    return _query(title, artists).lower()


def _read_cache() -> dict:
    """파일을 읽는다. 없거나 깨졌으면 빈 dict (캐시는 없어도 동작해야 하므로 오류를 내지 않는다)."""
    try:
        data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _is_fresh(entry) -> bool:
    """적은 지 CACHE_DAYS 이내인 올바른 기록이면 True."""
    return isinstance(entry, dict) and time.time() - entry.get("saved_at", 0) <= CACHE_DAYS * 86400


def _write_cache(data: dict) -> None:
    """파일에 쓴다. 쓰기에 실패해도 재생에는 지장이 없으므로 로그만 남긴다. (_cache_lock 안에서 부른다)"""
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_PATH.with_suffix(".tmp")   # 임시 파일에 다 쓴 뒤 바꿔치기 → 쓰다 끊겨도 원본이 안 깨짐
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(CACHE_PATH)
    except OSError as e:
        log.warning("YouTube 캐시 파일 저장 실패 (%s): %s", CACHE_PATH, e)


def _read_fresh_cache() -> dict:
    """파일을 읽고, CACHE_DAYS 가 지난 기록은 파일에서도 지운다. (_cache_lock 안에서 부른다)

    YouTube 정책: API 로 받은 데이터는 30일 안에 갱신하거나 삭제해야 한다 (영상 ID 만 저장하지만 안전하게 지킨다).
    다시 찾지 않은 곡의 기록도 남지 않도록, 읽을 때마다 오래된 기록을 정리한다.
    """
    data = _read_cache()
    # 예전 형식(제목·채널 등을 함께 저장)으로 남은 기록도 영상 ID 와 저장 시각만 남긴다
    fresh = {k: {"video_id": v.get("video_id"), "saved_at": v.get("saved_at", 0)}
             for k, v in data.items() if _is_fresh(v)}
    if fresh != data:
        _write_cache(fresh)
    return fresh


def _cached_video(title: str, artists: str) -> YouTubeVideo | None:
    """파일에 적어 둔 영상. 없거나, 형식이 이상하거나, CACHE_DAYS 가 지났으면 None."""
    with _cache_lock:
        entry = _read_fresh_cache().get(_cache_key(title, artists))
    if entry is None:
        return None
    video_id = entry.get("video_id")
    return YouTubeVideo(video_id) if isinstance(video_id, str) and video_id else None


def _save_video(title: str, artists: str, video: YouTubeVideo) -> None:
    """찾은 영상을 파일에 적는다 (오래된 기록은 이때도 함께 정리된다)."""
    with _cache_lock:   # 재생목록을 만들 때 여러 곡이 동시에 쓰므로 한 번에 하나씩
        data = _read_fresh_cache()
        data[_cache_key(title, artists)] = {"video_id": video.video_id, "saved_at": time.time()}   # ID 만 저장
        _write_cache(data)


# lru_cache: (제목, 아티스트)가 같으면 검색하지 않고 기억해 둔 결과를 돌려준다 → 쿼터 절약.
# '정말 영상이 없음(None)'은 기억해서 같은 곡을 계속 다시 검색하지 않는다. 서버 재시작 시 초기화.
# 쿼터 초과 · 네트워크 오류는 예외로 올라가므로 lru_cache 에 남지 않는다 → 나중에 다시 찾는다.
# 찾은 영상은 파일에도 적으므로, 서버를 다시 켜도 파일에서 꺼내 쓰고 검색하지 않는다.
@lru_cache(maxsize=2048)
def find_video(title: str, artists: str) -> YouTubeVideo | None:
    """곡 제목 + 아티스트로 YouTube 영상을 1개 찾는다 (음악 카테고리 우선).

    ① 파일 캐시에 있으면 그대로 (쿼터 0)  ② 없으면 검색 상위 5개 중 앱 안에서 실제로 재생 가능한
    첫 영상을 고르고 (검색 100 + 확인 1 쿼터) 파일에 적는다.
    영상이 없으면 None, API 호출이 실패하면 YouTubeAPIError(쿼터 초과는 YouTubeQuotaError).
    """
    if not YOUTUBE_API_KEY:
        return None
    cached = _cached_video(title, artists)
    if cached is not None:
        return cached
    video = _search_video(title, artists)   # 실패하면 예외 → 파일에도 lru_cache 에도 남지 않음
    if video is not None:
        _save_video(title, artists, video)
    return video


def _search_video(title: str, artists: str) -> YouTubeVideo | None:
    """YouTube API 로 실제 검색 (find_video 가 파일 캐시에 없을 때만 부른다)."""
    params = {
        "part": "snippet", "q": _query(title, artists), "type": "video",
        "maxResults": 5,                # 상위 5개를 받아 재생 가능한 것을 고른다 (5개여도 쿼터는 100 그대로)
        "videoCategoryId": "10",        # 10 = 음악 카테고리
        "videoEmbeddable": "true",      # 임베드 가능한 영상 위주로 (그래도 _playable_ids 로 한 번 더 확인)
        "regionCode": YOUTUBE_REGION, "key": YOUTUBE_API_KEY,
    }
    items = _get(SEARCH_API, params).get("items", [])   # 실패하면 예외 → 캐시되지 않음
    if not items:
        return None
    playable = _playable_ids([i["id"]["videoId"] for i in items])
    items = [i for i in items if i["id"]["videoId"] in playable]   # 검색 순위는 유지한 채 재생 가능한 것만
    if not items:
        return None
    return YouTubeVideo(items[0]["id"]["videoId"])   # 재생 가능한 것 중 검색 순위가 가장 높은 영상


def playback_links(title: str, artists: str, resolve: bool = False) -> dict:
    """화면에서 쓰는 재생 주소 묶음. resolve=True 면 API 로 실제 영상을 찾는다.

    영상을 찾으면 영상 주소를, 못 찾았거나 resolve=False 면 검색 결과 주소를 넣는다.
    → 화면은 키 유무와 상관없이 항상 links["watch_url"] 을 쓰면 된다.
    API 호출이 실패하면(쿼터 초과 등) 검색 결과 주소로 대신한다.
    """
    try:
        video = find_video(title, artists) if resolve else None
    except YouTubeAPIError:
        video = None
    return {
        "watch_url": video.watch_url if video else search_url(title, artists),
        "embed_url": video.embed_url if video else None,       # 영상이 없으면 앱 안 플레이어도 없음
        "music_url": video.music_url if video else music_search_url(title, artists),
        "video": video,
        "resolved": video is not None,  # True = 영상으로 바로 감(▶), False = 검색 결과(🔎)
    }


# 여러 곡을 이어 재생하는 재생목록 (YouTube 계정에 저장되는 정식 재생목록이 아니라 주소로 만드는 임시 목록)
@dataclass(frozen=True)
class YouTubePlaylist:
    video_ids: tuple[str, ...]        # 찾은 영상 ID 들 (곡 순서대로)
    missing: tuple[str, ...]          # 영상을 못 찾은 곡 제목 (영상이 없음 + 쿼터 초과로 못 찾음)
    quota_exceeded: bool = False      # 찾는 도중 쿼터 초과가 있었는지 (화면 안내용)

    @property
    def watch_url(self) -> str:
        """로그인 없이 열리는 임시 재생목록 (내 재생목록으로 저장은 안 됨)."""
        return "https://www.youtube.com/watch_videos?video_ids=" + ",".join(self.video_ids)

    @property
    def embed_url(self) -> str:
        """앱 안에서 이어 재생하는 플레이어.

        playlist 파라미터에는 첫 곡까지 '전부' 넣어야 한다. YouTube 는 playlist 목록부터 재생하므로
        embed/{첫 곡}?playlist={나머지} 로 하면 첫 곡이 건너뛰어진다 (브라우저로 확인함).
        """
        return f"https://www.youtube.com/embed/{self.video_ids[0]}?playlist={','.join(self.video_ids)}"


def resolve_playlist(tracks: list[tuple[str, str]], max_workers: int = 6) -> YouTubePlaylist | None:
    """(제목, 아티스트) 목록 → YouTube 재생목록 (최대 50곡, 곡당 쿼터 100).

    키가 없으면 None. 그 밖에는 항상 YouTubePlaylist 를 돌려준다 (video_ids 가 비어 있을 수 있음).
    """
    if not YOUTUBE_API_KEY:
        return None
    tracks = tracks[:50]   # watch_videos 주소에 넣을 수 있는 영상 수 제한에 맞춰 최대 50곡

    def find(t: tuple[str, str]) -> tuple[YouTubeVideo | None, bool]:
        """(영상 또는 None, 쿼터 초과였는지)."""
        try:
            return find_video(*t), False
        except YouTubeQuotaError:
            return None, True
        except YouTubeAPIError:
            return None, False

    # 6곡씩 동시에 검색. find_video 가 캐시돼 있어 이미 찾은 곡은 쿼터를 쓰지 않는다
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        results = list(ex.map(find, tracks))
    ids = tuple(v.video_id for v, _ in results if v)
    missing = tuple(t[0] for t, (v, _) in zip(tracks, results) if not v)
    return YouTubePlaylist(ids, missing, quota_exceeded=any(q for _, q in results))
