"""
    사용자 의도 분석 테스트
    실행 명령어: python -m test.test_openai
""" 
from agent.intent_analyzer import analyze_intent

user_input = input('사용자 입력: ')
result = analyze_intent(user_input)

print('의도 분석 결과:', result)