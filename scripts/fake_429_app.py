r"""Spotify 429 오류 화면 확인용 실행 스크립트 (개발용, 앱 코드는 바꾸지 않는다).

app.py 를 그대로 실행하되, 이 프로세스 안에서만 아래를 가짜로 바꾼다.
  - Spotify '로그인된 상태'로 시작한다 (가짜 토큰, 실제 로그인 없음)
  - api.spotify.com 으로 가는 내보내기 요청은 실제로 보내지 않고 항상 429 를 돌려준다
    → services/spotify_export.py 의 429 처리 로직이 그대로 실행된다
  - 앨범 사진 조회(services/spotify.py)는 건드리지 않는다

[실행] 프로젝트 폴더에서 (PowerShell):
    .venv\Scripts\python -m streamlit run scripts\fake_429_app.py

[환경 변수]
    FAKE_429_KIND     rate  (기본) 요청 속도 한도 429
                      quota        할당량 소진 429 (본문 reason: QUOTA_EXCEEDED)
    FAKE_RETRY_AFTER  429 응답의 Retry-After 초
                      rate  : 기본 30. 10초보다 길면 바로 오류, 3 이면 3초씩 3번 재시도한 뒤 오류
                      quota : 기본은 헤더 없음 → 1시간 동안 막힘. 값을 주면 그 시간만큼 막힘 (예: 120)

    예) 할당량 소진 화면, 2분 뒤 풀림:
        $env:FAKE_429_KIND = "quota"; $env:FAKE_RETRY_AFTER = "120"
        .venv\Scripts\python -m streamlit run scripts\fake_429_app.py
    PowerShell 의 $env: 값은 그 창에 남는다. 원래대로 돌리려면:
        Remove-Item Env:FAKE_429_KIND, Env:FAKE_RETRY_AFTER

[확인 순서] 채팅이나 상황 칩으로 플레이리스트 만들기 → ▶ 전체 재생 → 🟢 Spotify 탭
            → [Spotify 플레이리스트 만들기]
    rate  : 빨간 오류 상자 + 터미널 WARNING 로그
    quota : 노란 안내 상자 + 버튼 비활성화 + '링크 복사' 펼쳐짐 + 터미널 WARNING 로그
            (막힌 상태는 서버 전체에서 공유 → 새 탭을 열어도 처음부터 막혀 있다. 풀려면 서버 재시작)
"""
import json
import os
import runpy
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import requests  # noqa: E402
import streamlit as st  # noqa: E402

from services import spotify_export as sx  # noqa: E402

KIND = os.environ.get("FAKE_429_KIND", "rate").strip().lower()
if KIND not in ("rate", "quota"):
    sys.exit(f"FAKE_429_KIND 는 rate 또는 quota 여야 해요 (지금: {KIND!r})")
# quota 는 기본으로 Retry-After 를 붙이지 않는다 → 앱이 기본 1시간 동안 막는다
RETRY_AFTER = os.environ.get("FAKE_RETRY_AFTER", "30" if KIND == "rate" else "")

# 모듈은 rerun 사이에도 유지되므로, 가짜 교체는 처음 한 번만 한다
if not getattr(sx, "_fake_429", False):
    _real_request = requests.request

    def _fake_request(method, url, **kw):
        if not url.startswith(sx.API_URL):
            return _real_request(method, url, **kw)
        r = requests.Response()
        r.status_code = 429
        r.url = url
        if RETRY_AFTER:
            r.headers["Retry-After"] = RETRY_AFTER
        error = {"status": 429, "message": f"fake {KIND} limit"}
        if KIND == "quota":
            error["reason"] = sx.QUOTA_REASON
        r._content = json.dumps({"error": error}).encode()
        print(f"[fake 429 {KIND}] {method} {url} -> 429 (Retry-After {RETRY_AFTER or '없음'})", flush=True)
        return r

    sx.requests.request = _fake_request
    sx.is_configured = lambda: True          # .env 에 키가 없어도 버튼이 보이게
    sx.ensure_fresh = lambda token: token     # 가짜 토큰을 갱신하러 가지 않게
    sx._fake_429 = True
    print(f"[fake 429] 모드: {KIND}, Retry-After: {RETRY_AFTER or '없음'}", flush=True)

# 매 세션마다 '로그인된 상태'로 시작
st.session_state.setdefault("spotify_token", {"access_token": "fake", "expires_at": 9e18})

runpy.run_path(str(PROJECT / "app.py"), run_name="__main__")
