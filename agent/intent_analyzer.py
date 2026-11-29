"""
    프롬프트와 사용자 입력을 OpenAI API에 전달하여
    사용자 의도를 분석하고 의도 유형을 반환한다.
    (사용자 의도 분석을 수행)
"""
from agent.config import client, OPENAI_MODEL
from agent.prompts import INTENT_ANALYSIS_PROMPT

# 사용자 의도 분석 함수
def analyze_intent(user_input: str) -> str:
    response = client.responses.create(
        model=OPENAI_MODEL,
        instructions=INTENT_ANALYSIS_PROMPT,
        input=user_input
    )

    return response.output_text.strip()   # 의도 유형 반환



