"""
    프롬프트와 사용자 입력을 OpenAI API에 전달하여
    사용자 의도를 분석하고 의도 유형을 반환한다.
    (사용자 의도 분석을 수행)
"""

from agent.config import client, OPENAI_MODEL
from agent.prompts import INTENT_ANALYSIS_PROMPT
from agent.schemas import IntentAnalysis

def analyze_intent(user_input: str) -> IntentAnalysis:
    """ 사용자 입력을 OpenAI API에 전달해 사용자 의도를 분석해 파싱된 응답을 반환 """

    if not user_input:
        raise ValueError("사용자 입력값이 존재하지 않습니다.")

    # 사용자 의도 분석 및 구조화된 응답 생성 
    response = client.responses.parse(
        model=OPENAI_MODEL,
        instructions=INTENT_ANALYSIS_PROMPT,
        input=user_input,
        text_format=IntentAnalysis
    )

    # 파싱된 응답 추출
    analysis = response.output_parsed

    # 응답 생성 여부 확인
    if analysis is None:
        raise ValueError("사용자 의도 분석 결과를 생성하지 못했습니다.")

    return analysis




