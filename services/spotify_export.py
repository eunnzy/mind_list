"""추천 결과를 사용자의 Spotify 계정에 플레이리스트로 내보내기.

[OAuth(Authorization Code) 흐름 — 이 파일의 함수가 쓰이는 순서]
  1. authorize_url(state)  : Spotify 로그인 · 동의 화면 주소를 만든다 → 사용자가 새 탭에서 연다
  2. (사용자가 로그인 · 동의하면) Spotify 가 Redirect URI 로 돌려보낸다: ...:8501/?code=…&state=…
  3. exchange_code(code)    : 일회용 code 를 access_token(+ refresh_token)으로 바꾼다
  4. create_playlist(token, …): 그 토큰으로 사용자 계정에 플레이리스트를 만들고 곡을 넣는다
  5. ensure_fresh(token)    : 토큰은 1시간이면 만료 → 다시 만들기 전에 refresh_token 으로 갱신
  화면 쪽 처리(상태 맡기기 · 복원)는 views/export.py 에 있다.

[spotify.py 와의 차이]
spotify.py 는 '앱 자체' 토큰(Client Credentials)으로 곡 정보만 읽는다.
이 파일은 '사용자 본인' 토큰으로 그 사람 계정에 쓰기(플레이리스트 생성)를 한다.
"""
from __future__ import annotations

import time
from urllib.parse import urlencode   # dict → "a=1&b=2" 형태의 주소 뒷부분으로 변환

import requests

from config import SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET, SPOTIFY_REDIRECT_URI

AUTH_URL = "https://accounts.spotify.com/authorize"   # 로그인 · 동의 화면
TOKEN_URL = "https://accounts.spotify.com/api/token"  # code / refresh_token → access_token
API_URL = "https://api.spotify.com/v1"
# 사용자에게 요청하는 권한: 비공개 · 공개 플레이리스트 수정 (그 외 권한은 요청하지 않는다)
SCOPES = "playlist-modify-private playlist-modify-public"
TIMEOUT = 10
# 429(요청 한도 초과) 재시도: 기다릴 시간이 MAX_WAIT 초 이하일 때만 기다렸다가 최대 MAX_RETRIES 번 다시 시도
MAX_RETRIES = 3
MAX_WAIT = 10
# 개발 모드 할당량을 다 쓴 429 의 본문 reason 값 (일반 속도 한도 429 와 구분, 2026-07 Spotify 변경)
QUOTA_REASON = "QUOTA_EXCEEDED"
# 할당량 소진을 기억하는 시간(초). 응답에 Retry-After 가 있으면 그 값을, 없으면 이 값을 쓴다.
QUOTA_BLOCK_DEFAULT = 60 * 60
QUOTA_MESSAGE = ("Spotify API 사용량(할당량)을 모두 써서 지금은 플레이리스트를 만들 수 없어요. "
                 "아래 '로그인 없이' 방법으로 곡 링크를 복사하거나, YouTube 탭에서 들어 주세요.")

# 할당량이 소진된 동안의 종료 시각 (time.time() 기준). 0 이면 막히지 않음.
# 할당량은 개발자 계정 단위라 한 사용자가 걸리면 모두 막힌다 → 세션이 아니라 프로세스 전체에서 공유한다.
# (모듈 변수는 서버가 켜져 있는 동안 모든 세션이 같은 값을 본다. 서버를 재시작하면 0 으로 돌아간다)
_quota_blocked_until = 0.0


class SpotifyExportError(RuntimeError):
    """내보내기 중 실패. 메시지는 그대로 화면의 빨간 오류 상자에 표시된다."""
    pass


def is_configured() -> bool:
    """.env 에 ID · Secret · Redirect URI 가 모두 있으면 True (없으면 화면에 로그인 버튼 대신 안내)."""
    return bool(SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET and SPOTIFY_REDIRECT_URI)


def authorize_url(state: str) -> str:
    """① Spotify 로그인 · 동의 화면 주소.

    state: 로그인 전에 맡겨 둔 세션 상태의 '보관함 번호' (views/export.py 가 만든다).
           Spotify 가 돌아올 때 그대로 붙여 주므로, 어느 세션의 요청인지 알 수 있다.
    """
    return AUTH_URL + "?" + urlencode({
        "client_id": SPOTIFY_CLIENT_ID,
        "response_type": "code",              # Authorization Code 방식 → 돌아올 때 ?code=… 를 준다
        "redirect_uri": SPOTIFY_REDIRECT_URI, # 대시보드에 등록한 주소와 한 글자도 다르면 안 된다
        "scope": SCOPES,
        "state": state,
        "show_dialog": "false",               # 이미 동의한 사용자는 동의 화면을 건너뛴다
    })


def _token_request(data: dict) -> dict:
    """토큰 발급 요청 공통 처리. 응답에 만료 시각(expires_at)을 계산해 붙여서 돌려준다."""
    r = requests.post(TOKEN_URL, data=data, auth=(SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET), timeout=TIMEOUT)
    if not r.ok:
        raise SpotifyExportError(f"Spotify 로그인 실패 ({r.status_code}): {r.text[:200]}")
    body = r.json()   # {"access_token", "refresh_token", "expires_in", ...}
    body["expires_at"] = time.time() + body.get("expires_in", 3600)
    return body


def exchange_code(code: str) -> dict:
    """③ 로그인 후 받은 일회용 code → 사용자 토큰. code 는 한 번 쓰면 다시 못 쓴다."""
    return _token_request({"grant_type": "authorization_code", "code": code,
                           "redirect_uri": SPOTIFY_REDIRECT_URI})


def ensure_fresh(token: dict) -> dict:
    """⑤ 만료 1분 전이면 refresh_token 으로 갱신."""
    if time.time() < token.get("expires_at", 0) - 60:
        return token                        # 아직 충분히 남았으면 그대로
    if not token.get("refresh_token"):
        raise SpotifyExportError("로그인이 만료됐어요. 다시 로그인해 주세요.")
    new = _token_request({"grant_type": "refresh_token", "refresh_token": token["refresh_token"]})
    # 갱신 응답에는 refresh_token 이 빠질 수 있다 → 없으면 예전 것을 계속 쓴다
    new.setdefault("refresh_token", token["refresh_token"])
    return new


def _retry_after_header(r: requests.Response) -> int | None:
    """429 응답의 Retry-After(초). 없거나 숫자가 아니면 None."""
    try:
        return max(int(r.headers["Retry-After"]), 0)
    except (KeyError, ValueError):
        return None


def _retry_after(r: requests.Response) -> int:
    """속도 한도 재시도용 대기 시간(초). Retry-After 가 없거나 숫자가 아니면 1초로 본다."""
    wait = _retry_after_header(r)
    return 1 if wait is None else wait


def quota_remaining() -> int:
    """할당량 소진으로 막혀 있는 남은 시간(초). 막히지 않았으면 0. 화면이 버튼을 막을 때 쓴다."""
    return max(int(_quota_blocked_until - time.time()), 0)


def _block_for_quota(r: requests.Response) -> None:
    """할당량 소진을 기억한다: Retry-After 가 있으면 그만큼, 없으면 QUOTA_BLOCK_DEFAULT(1시간) 동안."""
    global _quota_blocked_until
    wait = _retry_after_header(r) or QUOTA_BLOCK_DEFAULT   # 0 이나 없음 → 기본 1시간
    _quota_blocked_until = time.time() + wait


def _is_quota_exceeded(r: requests.Response) -> bool:
    """429 가 '할당량 소진'인가. Spotify 는 본문에 reason: QUOTA_EXCEEDED 를 넣어 일반 속도 한도와 구분한다.

    reason 은 본문 맨 위({"reason": …}) 또는 error 안({"error": {"reason": …}})에 올 수 있어 둘 다 본다.
    """
    try:
        body = r.json()
    except ValueError:            # 본문이 JSON 이 아니면 일반 429 로 본다
        return False
    if not isinstance(body, dict):
        return False
    err = body.get("error")
    err_reason = err.get("reason") if isinstance(err, dict) else None
    return QUOTA_REASON in (body.get("reason"), err_reason)


def _call(method: str, path: str, token: dict, **kw) -> requests.Response:
    """사용자 토큰을 붙여 Web API 를 부르는 공통 함수 (예: _call("POST", "/me/playlists", token, json=…)).

    429 는 두 가지로 나눠 처리한다.
    - 할당량 소진(QUOTA_EXCEEDED): 기다려도 금방 풀리지 않으므로 재시도하지 않고 바로 오류로 알린다.
      그리고 일정 시간(_block_for_quota) 동안 기억해, 그동안은 요청을 보내지 않고 바로 오류로 알린다.
    - 요청 속도 한도(최근 30초 기준): Retry-After 만큼 기다렸다가 다시 시도한다 (최대 MAX_RETRIES 번).
      기다려야 하는 시간이 MAX_WAIT 초보다 길면 화면을 오래 멈추지 않도록 바로 오류로 알린다.
    """
    if quota_remaining():
        raise SpotifyExportError(QUOTA_MESSAGE)
    for attempt in range(MAX_RETRIES + 1):
        r = requests.request(method, f"{API_URL}{path}", timeout=TIMEOUT,
                             headers={"Authorization": f"Bearer {token['access_token']}"}, **kw)
        if r.status_code != 429:
            return r
        if _is_quota_exceeded(r):
            _block_for_quota(r)
            raise SpotifyExportError(QUOTA_MESSAGE)
        wait = _retry_after(r)
        if wait > MAX_WAIT or attempt == MAX_RETRIES:
            raise SpotifyExportError(
                f"Spotify 요청 한도를 넘었어요. 약 {max(wait, 1)}초 뒤에 다시 시도해 주세요.")
        time.sleep(wait)
    return r   # 도달하지 않음 (반복문 안에서 return 또는 raise)


def _raise(r: requests.Response, what: str):
    """실패 응답을 사람이 읽을 수 있는 오류로 바꿔 던진다. 403 은 가장 흔한 원인을 함께 알려 준다."""
    # 화면(st.error)은 마크다운이라 "  \n"(공백 두 칸 + 줄바꿈)이 줄바꿈이 된다
    lines = [f"{what} 실패 ({r.status_code})"]
    if r.status_code == 403:
        # 403 은 '권한 없음'이라 원인이 여러 가지다. Spotify 원문으로 원인을 구분해 안내한다
        if "premium" in r.text.lower():
            lines.append("Spotify 앱을 등록한 계정에 Premium 구독이 필요해요. "
                         "구독을 바꾼 뒤 반영까지 몇 시간 걸릴 수 있어요.")
        else:
            lines.append("개발 모드 앱이면 Spotify 대시보드 User Management 에 이 계정을 등록해야 해요.")
    if r.text.strip():
        lines.append(r.text[:200].strip())
    raise SpotifyExportError("  \n".join(lines))


def create_playlist(token: dict, name: str, track_ids: list[str],
                    description: str = "", public: bool = False) -> dict:
    """④ 플레이리스트 생성 + 곡 추가. {'id', 'url'} 반환."""
    # Spotify 제한에 맞춰 이름 100자 · 설명 300자로 자른다. public=False → 비공개 플레이리스트
    body = {"name": name[:100], "description": description[:300], "public": public}
    r = _call("POST", "/me/playlists", token, json=body)
    if r.status_code in (404, 405):     # 구버전 엔드포인트 폴백
        # /me/playlists 가 없는 버전이면, 내 사용자 ID 를 먼저 조회해 /users/{id}/playlists 로 만든다
        me = _call("GET", "/me", token)
        if not me.ok:
            _raise(me, "사용자 정보 조회")
        r = _call("POST", f"/users/{me.json()['id']}/playlists", token, json=body)
    if not r.ok:
        _raise(r, "플레이리스트 생성")
    pl = r.json()

    # 곡은 "spotify:track:ID" 형태(URI)로 넣는다
    uris = [f"spotify:track:{t}" for t in track_ids]
    for i in range(0, len(uris), 100):             # 한 번에 최대 100곡
        chunk = {"uris": uris[i:i + 100]}
        r = _call("POST", f"/playlists/{pl['id']}/items", token, json=chunk)
        if r.status_code in (404, 405, 410):
            # 신 · 구 엔드포인트 이름이 달라서(/items ↔ /tracks), 없으면 다른 쪽으로 다시 시도
            r = _call("POST", f"/playlists/{pl['id']}/tracks", token, json=chunk)
        if not r.ok:
            _raise(r, "곡 추가")

    return {"id": pl["id"], "url": (pl.get("external_urls") or {}).get("spotify",
                                    f"https://open.spotify.com/playlist/{pl['id']}")}


def playlist_embed_url(playlist_id: str) -> str:
    """만든 플레이리스트를 앱 안에서 '전체 재생'하는 Spotify 플레이어 주소."""
    return f"https://open.spotify.com/embed/playlist/{playlist_id}?utm_source=generator"
