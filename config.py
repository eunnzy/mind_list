"""
프로젝트 공통 설정: 상황 목록, API 키, 기본 곡 수.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# ── 상황 (장르 sleep/study/party/chill 로 정의) ─────────
SITUATIONS = ["sleep", "study", "party", "chill"]
SITUATION_KO = {"sleep": "수면", "study": "공부·집중", "party": "파티", "chill": "휴식"}

# ── 외부 API ─────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

SPOTIFY_CLIENT_ID = os.getenv("SPOTIFY_CLIENT_ID", "")
SPOTIFY_CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET", "")
SPOTIFY_MARKET = os.getenv("SPOTIFY_MARKET", "KR")   # 이 국가에서 재생 가능한 곡만 추천
# 플레이리스트 내보내기(OAuth)용. Spotify 대시보드 Redirect URIs 에 똑같이 등록해야 한다.
SPOTIFY_REDIRECT_URI = os.getenv("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8501/")

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")

DEFAULT_PLAYLIST_LENGTH = 15
