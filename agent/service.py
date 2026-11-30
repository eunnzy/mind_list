"""
    AI Agent의 전체 실행 흐름을 관리한다.

    - 사용자 의도 분석
    - 추천 목표 프로필 생성
    - Custom Tool 및 Function Calling
    - 검색 기능 연동
    - 최종 응답 생성
    - 프론트엔드에 실행 결과 전달
"""

from dataclasses import dataclass
from agent.config import client, OPENAI_MODEL
from agent.intent_analyzer import analyze_intent
from agent.profile_builder import RecommendationProfile, build_profile
from agent.tools import RECOMMENDATION_TOOLS, process_tool_calls
from agent.search import search_music
from agent.prompts import FINAL_RESPONSE_PROMPT

@dataclass
class AgentTurn:
    """사용자에게 전달할 응답 및 추천 결과"""
    text: str
    response_id: str | None
    artifacts: dict
    tool_calls: list[str]


@dataclass
class AgentContext:
    """현재 추천 프로필 및 사용자 선호 상태"""
    profile: RecommendationProfile | None
    liked: set[str]
    disliked: set[str]


def run_agent(
    text: str,
    response_id: str | None = None,
    length: int = 15,
    profile: RecommendationProfile | None = None,
    liked: set[str] | None = None,
    disliked: set[str] | None = None
) -> tuple[AgentTurn, AgentContext]:
    """ AI Agent 실행 """

    text = text.strip()
    if not text:
        raise ValueError("사용자 입력이 없습니다.")

    # 기존 사용자 상태 초기화
    liked = set() if liked is None else liked.copy()
    disliked = set() if disliked is None else disliked.copy()

    # 응답 및 실행 결과 초기화
    result_text = ""
    result_response_id = None
    artifacts = {}
    tool_calls = []
    tool_name = None


    # 사용자 의도 분석 : analyze_intent() 호출
    analysis = analyze_intent(text)


    # 의도 유형에 따른 기능 분기: 추천, 유사곡, 곡 분석, 정보 검색 등
    if analysis.intent in ('recommend_playlist', 'find_similar_tracks'):  # 플레이리스트 추천 / 유사곡 추천
        profile = build_profile(analysis=analysis, default_length=length)  
        tool_name = analysis.intent

    elif analysis.intent == 'analyze_track':   # 개별 곡 분석
        tool_name = analysis.intent

    elif analysis.intent == 'search_info':   # 검색(웹서치/파일서치)
        
        search_result = search_music(text)   # Web Search 실행

        result_text = search_result["text"]
        result_response_id = search_result["response_id"]
        artifacts["sources"] = search_result["sources"]
        tool_calls.append("web_search")

    else:   # 정의되지 않은 의도 유형일 때 
        result_text = "원하는 음악 찾지 못했습니다. 조금 더 구체적으로 알려주세요."
   
    # Custom Tool 및 Function Calling
    if tool_name is not None:

        # execution_profile : Tool 실행용 프로필 설정
        # profile: 사용자 상태로 저장하고 유지할 추천 프로필
        execution_profile = profile

        if execution_profile is None:
            execution_profile = build_profile(
                analysis=analysis,
                default_length=length
            )

        # OpenAI에 Function Calling 요청
        response = client.responses.create(
            model=OPENAI_MODEL,
            input=text,
            tools=RECOMMENDATION_TOOLS,
            tool_choice={
                "type": "function",
                "name": tool_name
            }
        )

        # Custom Tool 실행
        tool_outputs, artifacts, tool_calls = process_tool_calls(
            response=response,
            profile=execution_profile
        )

        if not tool_outputs:
            raise ValueError("Tool 실행 결과가 존재하지 않습니다.")

        # 최종 응답 및 추천 이유 생성
        final_response = client.responses.create(
                model=OPENAI_MODEL,
                previous_response_id=response.id,
                instructions=FINAL_RESPONSE_PROMPT,
                input=tool_outputs
            )

        result_text = final_response.output_text
        result_response_id = final_response.id

    # 응답 데이터 생성 
    turn = AgentTurn(
        text=result_text,
        response_id=result_response_id,
        artifacts=artifacts,
        tool_calls=tool_calls
    )

    # 사용자 상태 데이터 생성
    ctx = AgentContext(
        profile=profile,
        liked=liked,
        disliked=disliked
    )

    return turn, ctx