"""
    OpenAI API 연결 테스트
    실행 명령어: python -m test.test_intent_analyzer
"""
from agent.config import client, OPENAI_MODEL



response = client.responses.create(
    model=OPENAI_MODEL,
    input='안녕하세요. 필요하신 정보나 도움이 필요하시면 말씀해 주세요 '
)

print(response.output_text)