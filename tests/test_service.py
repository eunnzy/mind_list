from pprint import pprint
from agent.service import run_agent


def main():

    text = input("사용자 입력: ")

    # AI Agent 실행
    turn, ctx = run_agent(text=text)

    # 실행 결과 확인
    print("\n===== 최종 응답 =====")
    print(turn.text)

    print("\n===== 응답 ID =====")
    print(turn.response_id)

    print("\n===== 실행한 Tool =====")
    pprint(turn.tool_calls)

    print("\n===== Tool 실행 결과 =====")
    pprint(turn.artifacts)

    print("\n===== 추천 목표 프로필 =====")
    pprint(ctx.profile)

    print("\n===== 사용자 선호 상태 =====")
    print("liked:", ctx.liked)
    print("disliked:", ctx.disliked)


if __name__ == "__main__":
    main()