"""
    이전 추천 프로필 유지 및 변경 테스트
"""

import json
from dataclasses import asdict

from agent.intent_analyzer import analyze_intent
from agent.profile_builder import build_profile


def main():

    profile = None

    print("===== 추천 프로필 연속 대화 테스트 =====")
    print("종료하려면 exit를 입력하세요.")

    while True:

        text = input("\n사용자 입력: ").strip()

        if text.lower() == "exit":
            print("테스트를 종료합니다.")
            break

        if not text:
            continue

        # 기존 추천 프로필 확인
        print("\n===== 이전 추천 프로필 =====")

        if profile is None:
            print(None)
        else:
            print(json.dumps(
                asdict(profile),
                ensure_ascii=False,
                indent=4
            ))

        # 이전 추천 프로필 기반 의도 분석
        analysis = analyze_intent(
            user_input=text,
            previous_profile=profile
        )

        print("\n===== 의도 분석 결과 =====")
        print(analysis.model_dump_json(indent=4))

        # 추천 목표 프로필 생성
        if analysis.intent in (
            "recommend_playlist",
            "find_similar_tracks"
        ):
            profile = build_profile(analysis)

        print("\n===== 현재 추천 프로필 =====")

        if profile is None:
            print(None)
        else:
            print(json.dumps(
                asdict(profile),
                ensure_ascii=False,
                indent=4
            ))


if __name__ == "__main__":
    main()