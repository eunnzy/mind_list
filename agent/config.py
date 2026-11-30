"""
    open AI API 설정 
"""
import os
from openai import OpenAI
from dotenv import load_dotenv

# 환경변수 로드
load_dotenv()

# API Key
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
OPENAI_MODEL = os.getenv('OPENAI_MODEL')

# API Key 확인
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY가 설정되지 않았습니다.")

# 모델 확인
if not OPENAI_MODEL:
    raise ValueError("OPENAI_MODEL이 설정되지 않았습니다.")


# Open AI 연결 객체 생성
client = OpenAI(api_key=OPENAI_API_KEY)

