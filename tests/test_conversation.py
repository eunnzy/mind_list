"""
    AI Agent의 이전 대화 연결 기능 테스트
"""

from agent.service import run_agent


def main():

    # 초기 대화 상태
    response_id = None
    profile = None
    liked = set()
    disliked = set()

    print("===== 연속 대화 테스트 =====")
    print("종료하려면 exit를 입력하세요.")

    while True:

        text = input("\n사용자 입력: ").strip()

        if text.lower() == "exit":
            print("테스트를 종료합니다.")
            break

        if not text:
            continue

        # AI Agent 실행
        turn, ctx = run_agent(
            text=text,
            response_id=response_id,
            profile=profile,
            liked=liked,
            disliked=disliked
        )

        print("\n===== 이전 응답 ID =====")
        print(response_id)

        # 다음 대화에 사용할 상태 저장
        response_id = turn.response_id
        profile = ctx.profile
        liked = ctx.liked
        disliked = ctx.disliked

        print("\n===== 최종 응답 =====")
        print(turn.text)

        print("\n===== 현재 응답 ID =====")
        print(response_id)

        print("\n===== 실행한 Tool =====")
        print(turn.tool_calls)

        print("\n===== Tool 실행 결과 =====")
        print(turn.artifacts)

        print("\n===== 추천 목표 프로필 =====")
        print(profile)

        print("\n===== 사용자 선호 상태 =====")
        print("liked:", liked)
        print("disliked:", disliked)


if __name__ == "__main__":
    main()