"""
    사용자 의도 분석 및 추천 목표 프로필 연동 테스트

    실행 명령어:
    python -m tests.test_profile_integration
"""

from dataclasses import asdict
import json

from agent.intent_analyzer import analyze_intent
from agent.profile_builder import build_profile


def main():

    user_input = input("사용자 입력: ")

    # 1. 사용자 의도 분석
    analysis = analyze_intent(user_input)

    print("\n[사용자 의도 분석 결과]")
    print(analysis.model_dump_json(indent=4))

    # 2. 추천 요청 여부 확인
    if analysis.intent not in (
        "recommend_playlist",
        "find_similar_tracks"
    ):
        print("추천 프로필 생성 대상이 아닙니다.")
        return

    # 3. 추천 목표 프로필 생성
    profile = build_profile(analysis)

    # 4. 추천 목표 프로필 출력
    print("\n[추천 목표 프로필]")
    print(
        json.dumps(
            asdict(profile),
            ensure_ascii=False,
            indent=4
        )
    )


if __name__ == "__main__":
    main()