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


def _call(method: str, path: str, token: dict, **kw) -> requests.Response:
    """사용자 토큰을 붙여 Web API 를 부르는 공통 함수 (예: _call("POST", "/me/playlists", token, json=…))."""
    return requests.request(method, f"{API_URL}{path}", timeout=TIMEOUT,
                            headers={"Authorization": f"Bearer {token['access_token']}"}, **kw)


def _raise(r: requests.Response, what: str):
    """실패 응답을 사람이 읽을 수 있는 오류로 바꿔 던진다. 403 은 가장 흔한 원인을 함께 알려 준다."""
    hint = ""
    if r.status_code == 403:
        hint = " — 개발 모드 앱이면 Spotify 대시보드 User Management 에 이 계정을 등록해야 해요."
    raise SpotifyExportError(f"{what} 실패 ({r.status_code}){hint} {r.text[:200]}")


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
