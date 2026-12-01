"""
프롬프트와 사용자 입력을 OpenAI API에 전달하여
사용자 의도를 분석하고 의도 유형을 반환한다.

이전 대화, 추천 프로필, 기본 추천곡 수 및
현재 플레이리스트를 활용한 의도 분석을 지원한다.
"""

import json
from dataclasses import asdict

from agent.config import client, OPENAI_MODEL
from agent.prompts import INTENT_ANALYSIS_PROMPT
from agent.schemas import IntentAnalysis
from agent.profile_builder import RecommendationProfile


def analyze_intent(
    user_input: str,
    previous_response_id: str | None = None,
    previous_profile: RecommendationProfile | None = None,
    default_length: int = 15,
    current_playlist: list[dict] | None = None,
) -> IntentAnalysis:
    """이전 대화와 사용자 입력을 기반으로 의도를 분석한다."""

    # 사용자 입력 확인
    if not user_input.strip():
        raise ValueError("사용자 입력값이 존재하지 않습니다.")

    # 기본 추천곡 수 범위 제한
    default_length = max(5, min(40, default_length))

    # 사용자 입력 및 기존 추천 정보 구성
    input_data = {
        "user_input": user_input,

        "default_length": default_length,

        "previous_profile": (
            asdict(previous_profile)
            if previous_profile is not None
            else None
        ),

        "current_playlist": current_playlist or [],
    }

    # 사용자 의도 분석 및 구조화된 응답 생성
    response = client.responses.parse(
        model=OPENAI_MODEL,
        previous_response_id=previous_response_id,
        instructions=INTENT_ANALYSIS_PROMPT,
        input=json.dumps(
            input_data,
            ensure_ascii=False,
            allow_nan=False,
        ),
        text_format=IntentAnalysis,
    )

    # 파싱된 응답 추출
    analysis = response.output_parsed

    # 응답 생성 여부 확인
    if analysis is None:
        raise ValueError(
            "사용자 의도 분석 결과를 생성하지 못했습니다."
        )

    return analysis