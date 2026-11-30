"""YouTube 재생 주소 만들기.

- YOUTUBE_API_KEY 가 있으면 YouTube Data API v3 search 로 실제 영상 ID 를 찾아
  watch / embed 주소를 만든다. (search 1회 = 쿼터 100, 하루 기본 10,000 → 곡을 눌렀을 때만 호출)
- 키가 없으면 YouTube / YouTube Music 검색 결과 주소를 돌려준다.
- 여러 영상 ID 로 로그인 없이 열리는 임시 재생목록 주소(watch_videos)도 만들 수 있다.

[쿼터(하루 사용량 한도) 계산]
- 곡 하나 찾기 = 검색(search.list) 100 + 재생 가능 확인(videos.list) 1 = 101
- 15곡 재생목록 ≈ 1,515 → 하루 10,000 이면 약 6번 (미국 태평양 시간 자정에 초기화)
- find_video 는 결과를 기억(lru_cache)하므로 서버가 켜져 있는 동안 같은 곡은 다시 쓰지 않는다
- 현재 사용량: Google Cloud 콘솔 → API 및 서비스 → YouTube Data API v3 → 할당량

[주소 종류]
- watch_url : youtube.com/watch?v=ID       → 새 탭에서 영상 페이지
- embed_url : youtube.com/embed/ID         → 앱 안 iframe 플레이어
- music_url : music.youtube.com/watch?v=ID → YouTube Music
"""
from __future__ import annotations

import html                                        # &amp; 같은 HTML 표기를 원래 글자로
from concurrent.futures import ThreadPoolExecutor  # 여러 곡을 동시에 검색
from dataclasses import dataclass
from functools import lru_cache                    # 같은 곡은 한 번만 검색 (쿼터 절약)
from urllib.parse import quote_plus                # 검색어를 주소에 넣을 수 있게 변환 (공백 → +)

import requests

from config import YOUTUBE_API_KEY

SEARCH_API = "https://www.googleapis.com/youtube/v3/search"   # 영상 검색 (쿼터 100)
VIDEOS_API = "https://www.googleapis.com/youtube/v3/videos"   # 영상 상세 정보 (쿼터 1, 최대 50개 한 번에)
YOUTUBE_REGION = "KR"   # 이 나라에서 재생 가능한 영상만 고른다
TIMEOUT = 6


# 찾은 영상 하나. frozen=True → 만든 뒤 바뀌지 않아 캐시에 넣어 공유해도 안전
@dataclass(frozen=True)
class YouTubeVideo:
    video_id: str          # 영상 ID (주소의 v= 뒤 11글자)
    title: str
    channel: str
    thumbnail: str | None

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
    """
    try:
        # 여러 영상 ID 를 쉼표로 이어 한 번에 조회 → 영상 수와 상관없이 쿼터 1
        r = requests.get(VIDEOS_API, timeout=TIMEOUT, params={
            "part": "status,contentDetails", "id": ",".join(video_ids), "key": YOUTUBE_API_KEY})
        r.raise_for_status()
        items = r.json().get("items", [])
    except (requests.RequestException, ValueError):
        return set(video_ids)      # 확인 자체가 실패하면 걸러내지 않는다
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


# lru_cache: (제목, 아티스트)가 같으면 검색하지 않고 기억해 둔 결과를 돌려준다 → 쿼터 절약.
# '못 찾음(None)'도 기억하므로 같은 곡을 계속 다시 검색하지 않는다. 서버 재시작 시 초기화.
@lru_cache(maxsize=2048)
def find_video(title: str, artists: str) -> YouTubeVideo | None:
    """곡 제목 + 아티스트로 YouTube 영상을 1개 찾는다 (음악 카테고리 우선).

    검색 상위 5개 중 앱 안에서 실제로 재생 가능한 첫 영상을 고른다 (검색 100 + 확인 1 쿼터).
    """
    if not YOUTUBE_API_KEY:
        return None
    params = {
        "part": "snippet", "q": _query(title, artists), "type": "video",
        "maxResults": 5,                # 상위 5개를 받아 재생 가능한 것을 고른다 (5개여도 쿼터는 100 그대로)
        "videoCategoryId": "10",        # 10 = 음악 카테고리
        "videoEmbeddable": "true",      # 임베드 가능한 영상 위주로 (그래도 _playable_ids 로 한 번 더 확인)
        "regionCode": YOUTUBE_REGION, "key": YOUTUBE_API_KEY,
    }
    try:
        r = requests.get(SEARCH_API, params=params, timeout=TIMEOUT)
        r.raise_for_status()
        items = r.json().get("items", [])
    except (requests.RequestException, ValueError):
        return None                     # 쿼터 초과(403) · 네트워크 오류 등 → 못 찾은 것으로
    if not items:
        return None
    playable = _playable_ids([i["id"]["videoId"] for i in items])
    items = [i for i in items if i["id"]["videoId"] in playable]   # 검색 순위는 유지한 채 재생 가능한 것만
    if not items:
        return None
    it = items[0]
    sn = it.get("snippet", {})
    thumbs = sn.get("thumbnails", {})
    thumb = (thumbs.get("high") or thumbs.get("default") or {}).get("url")
    # YouTube 는 제목의 &, ' 등을 &amp; 같은 HTML 표기로 보내므로 원래 글자로 되돌린다
    title, channel = html.unescape(sn.get("title", "")), html.unescape(sn.get("channelTitle", ""))
    return YouTubeVideo(it["id"]["videoId"], title, channel, thumb)


def playback_links(title: str, artists: str, resolve: bool = False) -> dict:
    """화면에서 쓰는 재생 주소 묶음. resolve=True 면 API 로 실제 영상을 찾는다.

    영상을 찾으면 영상 주소를, 못 찾았거나 resolve=False 면 검색 결과 주소를 넣는다.
    → 화면은 키 유무와 상관없이 항상 links["watch_url"] 을 쓰면 된다.
    """
    video = find_video(title, artists) if resolve else None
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
    missing: tuple[str, ...]          # 영상을 못 찾은 곡 제목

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
    """(제목, 아티스트) 목록 → YouTube 재생목록 (최대 50곡, 곡당 쿼터 100)."""
    if not YOUTUBE_API_KEY:
        return None
    tracks = tracks[:50]   # watch_videos 주소에 넣을 수 있는 영상 수 제한에 맞춰 최대 50곡
    # 6곡씩 동시에 검색. find_video 가 캐시돼 있어 이미 찾은 곡은 쿼터를 쓰지 않는다
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        videos = list(ex.map(lambda t: find_video(*t), tracks))
    ids = tuple(v.video_id for v in videos if v)
    missing = tuple(t[0] for t, v in zip(tracks, videos) if not v)
    return YouTubePlaylist(ids, missing) if ids else None   # 하나도 못 찾으면 None → 화면에 경고
