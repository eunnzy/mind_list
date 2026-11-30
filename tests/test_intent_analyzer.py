"""
    사용자 의도 분석 테스트
    실행 명령어: python -m tests.test_intent_analyzer
""" 
from agent.intent_analyzer import analyze_intent

user_input = input('사용자 입력: ')
result = analyze_intent(user_input)

print('\n사용자 의도 분석 결과:')
print(result.model_dump_json(indent=4))

# 개별 필드 확인
print("\n[주요 분석 정보]")
print("의도:", result.intent)
print("현재 감정:", result.current_emotion)
print("상황:", result.situation)
print("목표 분위기:", result.target_mood)
print("에너지:", result.audio_features.energy)
print("밝기:", result.audio_features.valence)