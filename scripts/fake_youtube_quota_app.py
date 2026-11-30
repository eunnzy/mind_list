r"""YouTube 쿼터 초과 화면 확인용 실행 스크립트 (개발용, 앱 코드는 바꾸지 않는다).

app.py 를 그대로 실행하되, 이 프로세스 안에서만 아래를 가짜로 바꾼다.
  - googleapis.com/youtube 로 가는 요청은 실제로 보내지 않는다
    → 검색은 403 quotaExceeded 를 돌려준다 (services/youtube.py 의 쿼터 처리 로직이 그대로 실행된다)
  - .env 에 YOUTUBE_API_KEY 가 없어도 'YouTube 재생목록 만들기' 버튼이 보이게 한다
  - 카탈로그 인기곡 15곡으로 채운 플레이리스트로 시작한다 → 채팅을 하지 않으면 OpenAI 를 호출하지 않는다
  - 앨범 사진 조회 등 YouTube 가 아닌 요청은 건드리지 않는다

[실행] 프로젝트 폴더에서 (PowerShell):
    .venv\Scripts\python -m streamlit run scripts\fake_youtube_quota_app.py

[환경 변수]
    FAKE_YT_KIND    all  (기본) 한 곡도 못 찾음 → 노란 안내 + 🔎 검색 링크만, 플레이어 없음
                    part        처음 몇 곡만 찾고 쿼터 초과 → 플레이어 + 노란 안내 + 못 찾은 곡은 🔎
    FAKE_YT_FOUND   part 에서 성공시킬 검색 수 (기본 3)

    예) 일부만 찾는 화면:
        $env:FAKE_YT_KIND = "part"
        .venv\Scripts\python -m streamlit run scripts\fake_youtube_quota_app.py
    PowerShell 의 $env: 값은 그 창에 남는다. 원래대로 돌리려면:
        Remove-Item Env:FAKE_YT_KIND, Env:FAKE_YT_FOUND

[확인 순서] 오른쪽 플레이리스트 → ▶ 전체 재생 → 🔴 YouTube 탭 → [YouTube 재생목록 만들기]
    all  : 노란 안내 상자 + 곡마다 🔎 + 터미널 WARNING 'YouTube 쿼터 초과로 재생목록을 만들지 못함'
    part : 플레이어 + '🔴 YouTube 에서 전체 재생' + 노란 안내 상자 + 못 찾은 곡은 🔎
           (가짜 영상 ID 라 플레이어 안에는 '동영상을 볼 수 없음'이 뜨는 게 정상)
    쿼터 차단(30분)과 검색 결과 캐시는 서버 전체에서 공유된다 → 모드를 바꾸거나 다시 보려면 서버 재시작
"""
import json
import os
import runpy
import sys
import threading
import types
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import requests  # noqa: E402
import streamlit as st  # noqa: E402

from services import youtube as yt  # noqa: E402

KIND = os.environ.get("FAKE_YT_KIND", "all").strip().lower()
if KIND not in ("all", "part"):
    sys.exit(f"FAKE_YT_KIND 는 all 또는 part 여야 해요 (지금: {KIND!r})")
FOUND = int(os.environ.get("FAKE_YT_FOUND", "3")) if KIND == "part" else 0
YT_PREFIX = "https://www.googleapis.com/youtube/"


def _response(url: str, status: int, body: dict) -> requests.Response:
    r = requests.Response()
    r.status_code = status
    r.url = url
    r._content = json.dumps(body).encode()
    return r


# 모듈은 rerun 사이에도 유지되므로, 가짜 교체는 처음 한 번만 한다
if not getattr(yt, "_fake_quota", False):
    _real_get = requests.get
    _lock = threading.Lock()     # 곡 검색은 여러 스레드에서 동시에 돈다
    _searches = [0]

    def _fake_get(url, params=None, **kw):
        if not url.startswith(YT_PREFIX):
            return _real_get(url, params=params, **kw)
        params = params or {}
        if url == yt.VIDEOS_API:
            # 재생 가능 확인: 가짜 영상은 모두 공개 · 임베드 가능으로
            items = [{"id": i, "status": {"privacyStatus": "public", "embeddable": True}, "contentDetails": {}}
                     for i in params.get("id", "").split(",") if i]
            return _response(url, 200, {"items": items})
        with _lock:
            _searches[0] += 1
            n = _searches[0]
        if n <= FOUND:
            vid = f"fakeVideo{n:02d}"[:11]
            print(f"[fake youtube] 검색 {n}: {params.get('q')!r} -> 성공 ({vid})", flush=True)
            return _response(url, 200, {"items": [{
                "id": {"videoId": vid},
                "snippet": {"title": params.get("q", ""), "channelTitle": "fake", "thumbnails": {}},
            }]})
        print(f"[fake youtube] 검색 {n}: {params.get('q')!r} -> 403 quotaExceeded", flush=True)
        return _response(url, 403, {"error": {"code": 403, "message": "fake quota",
                                              "errors": [{"reason": "quotaExceeded"}]}})

    yt.requests.get = _fake_get
    if not yt.YOUTUBE_API_KEY:
        yt.YOUTUBE_API_KEY = "fake"           # 키가 없어도 버튼이 보이게
    yt._fake_quota = True
    print(f"[fake youtube] 모드: {KIND}" + (f", 성공 검색 {FOUND}번" if KIND == "part" else ""), flush=True)

# 첫 실행: app.py 의 '더미 상태 초기화'를 건너뛰고, 카탈로그 인기곡 15곡으로 플레이리스트를 채운다
if "playlist" not in st.session_state:
    from machine_learning.data import load_catalog

    df = load_catalog().nlargest(15, "popularity").reset_index(drop=True)
    df["position"] = range(1, len(df) + 1)
    df["primary_artist"] = df["artists"].str.split(";").str[0]
    df["mood_name"] = ""
    df["target_energy"] = float("nan")
    df["target_valence"] = float("nan")
    df["why"] = "(가짜 실행용 예시 플레이리스트)"
    df["pinned"] = False
    st.session_state["app_mode"] = "real_integration"
    st.session_state["playlist"] = types.SimpleNamespace(tracks=df, profile=None, title="YouTube 쿼터 테스트")

runpy.run_path(str(PROJECT / "app.py"), run_name="__main__")
