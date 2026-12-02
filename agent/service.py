
"""
AI Agent의 전체 실행 흐름을 관리한다.

- 사용자 의도 분석
- 이전 대화 및 추천 프로필 활용
- 기본 추천곡 수 설정 연동
- 감정 기반 대화 및 추가 질문
- 추천 목표 프로필 생성
- 기존 추천 조건 유지 및 재추천
- 특정 곡 교체
- Custom Tool 및 Function Calling
- 검색 기능 연동
- 개인화된 추천 이유 생성
- 최종 응답 생성
- 프론트엔드에 실행 결과 전달
"""

import json
from dataclasses import dataclass, asdict

from recommendation.tools import rank_external_tracks
from agent.config import client, OPENAI_MODEL
from agent.intent_analyzer import analyze_intent
from agent.profile_builder import RecommendationProfile, build_profile
from agent.tools import (
    RECOMMENDATION_TOOLS,
    process_tool_calls,
    resolve_recommendation_levels,
)
from agent.search import search_music
from agent.prompts import (
    FINAL_RESPONSE_PROMPT,
    CLARIFICATION_PROMPT
)
from agent.reason_generator import generate_reasons
from agent.prompts import SERVICE_HELP_MESSAGE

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
    disliked: set[str] | None = None,
    current_ids: list[str] | None = None,
    current_playlist: list[dict] | None = None,
) -> tuple[AgentTurn, AgentContext]:
    """AI Agent 실행"""

    text = text.strip()

    if not text:
        raise ValueError("사용자 입력이 없습니다.")

    # 기본 추천곡 수 범위 제한
    length = max(5, min(40, length))

    # 기존 사용자 상태 초기화
    liked = set() if liked is None else liked.copy()
    disliked = set() if disliked is None else disliked.copy()

    # 현재 플레이리스트 정보 초기화
    current_ids = list(current_ids or [])
    current_playlist = list(current_playlist or [])

    # 신규 추천이 제한되는 경우 기존 추천 프로필 유지
    previous_profile = profile

    # 응답 및 실행 결과 초기화
    result_text = ""
    result_response_id = response_id
    artifacts = {}
    tool_calls = []
    tool_name = None
    exclude_ids = set()
    replace_positions = []

    # 이전 대화, 추천 프로필, 현재 플레이리스트 기반 의도 분석
    analysis = analyze_intent(
        user_input=text,
        previous_response_id=response_id,
        previous_profile=profile,
        default_length=length,
        current_playlist=current_playlist,
    )

    # 의도 유형에 따른 기능 분기
    if analysis.intent in (
        "recommend_playlist",
        "find_similar_tracks"
    ):

        # 추천 목표 프로필 생성
        profile = build_profile(
            analysis=analysis,
            default_length=length
        )

        tool_name = analysis.intent

    elif analysis.intent == "reroll_playlist":

        # 기존 추천 프로필 또는 플레이리스트가 없는 경우
        if profile is None or not current_ids:

            result_text = (
                "먼저 원하는 분위기나 상황을 알려주세요. "
                "플레이리스트를 추천해 드릴게요!"
            )

        else:

            # 기존 추천 프로필 그대로 유지
            tool_name = "recommend_playlist"

            # 현재 플레이리스트 곡 제외
            # 좋아요한 곡의 유지 여부는 tools.py에서 처리
            exclude_ids = set(current_ids)

    elif analysis.intent == "replace_track":

        # 기존 추천 프로필 또는 플레이리스트 확인
        if profile is None or not current_ids or not current_playlist:

            result_text = (
                "아직 교체할 플레이리스트가 없어요. "
                "먼저 음악을 추천받아 보세요!"
            )

        # 교체 대상이 명확하지 않은 경우
        elif not analysis.replace_positions:

            result_text = (
                "어떤 곡을 바꿔드릴까요? "
                "교체할 곡의 번호나 제목을 알려주세요."
            )

        # 교체할 곡 번호 범위 검사
        elif any(
            type(position) is not int
            or not 1 <= position <= len(current_ids)
            for position in analysis.replace_positions
        ):

            result_text = (
                f"현재 플레이리스트에는 {len(current_ids)}곡이 있어요. "
                "목록에 있는 곡 번호를 알려주세요."
            )

        # 화면에 표시된 곡과 실제 곡 ID의 순서 확인
        elif [
            track.get("track_id")
            for track in current_playlist
        ] != current_ids:

            result_text = (
                "현재 플레이리스트 정보를 확인하지 못했어요. "
                "곡을 다시 추천받은 후 교체해 주세요."
            )

        else:

            # 중복된 교체 번호 제거
            replace_positions = sorted(
                set(analysis.replace_positions)
            )

            # 기존 추천 프로필 그대로 유지
            tool_name = "replace_track"

        # 교체 대상을 다시 확인해야 하는 경우
        # 이전 사용자 요청과 안내 메시지를 다음 대화에 연결
        if tool_name is None:

            clarification_response = client.responses.create(
                model=OPENAI_MODEL,
                previous_response_id=response_id,
                instructions=(
                    "제공된 안내 메시지를 그대로 반환한다. "
                    "곡 교체가 실행되었다고 말하지 않는다."
                ),
                input=json.dumps(
                    {
                        "user_input": text,
                        "message": result_text,
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                ),
            )

            result_response_id = clarification_response.id

    elif analysis.intent == "request_track":

        if not analysis.track_name:
            result_text = "찾으시는 곡의 제목을 알려주세요."

        else:
            # B파트를 통한 내부 및 외부 곡 조회
            lookup_result = rank_external_tracks(
                items=[
                    {
                        "track_name": analysis.track_name,
                        "artist": analysis.artist,
                    }
                ],
                levels={"energy": "mid"},
                n=1,
            )

            tracks = lookup_result.get("tracks", [])

            if tracks:
                track = tracks[0]
                source = track.get("source")

                if source == "dataset":
                    result_text = (
                        f"요청하신 '{track['track_name']}'을 "
                        "찾았어요."
                    )

                    artifacts["playlist"] = {
                        "count": 1,
                        "tracks": [track],
                    }

                    artifacts["track_reasons"] = [
                        {
                            "track_id": track["track_id"],
                            "why": "사용자가 직접 요청한 곡입니다.",
                        }
                    ]

                elif source == "reccobeats":
                    result_text = (
                        f"요청하신 '{track['track_name']}'은 "
                        "현재 Mind List 음악 데이터에 없어요. "
                        "대신 해당 곡과 음악적 특성이 비슷한 "
                        "곡을 추천해 드릴까요?"
                    )

                else:
                    result_text = (
                        "요청하신 곡의 정보를 확인하지 못했어요."
                    )

            else:
                unresolved = lookup_result.get("unresolved", [])
                failure = unresolved[0] if unresolved else {}

                result_text = (
                    failure.get("message")
                    or "요청하신 곡을 찾지 못했어요."
                )

        # 특정 곡 요청 결과를 다음 대화에 연결
        track_response = client.responses.create(
            model=OPENAI_MODEL,
            previous_response_id=response_id,
            instructions="제공된 안내 메시지를 그대로 반환한다.",
            input=json.dumps(
                {
                    "user_input": text,
                    "track_name": analysis.track_name,
                    "artist": analysis.artist,
                    "message": result_text,
                },
                ensure_ascii=False,
                allow_nan=False,
            ),
            text={"format": {"type": "text"}},
        )

        result_response_id = track_response.id

    elif analysis.intent == "clarify":

        # 추가 질문에 필요한 사용자 상태
        clarification_data = {
            "user_input": text,
            "default_length": length,
            "previous_profile": (
                asdict(profile)
                if profile is not None
                else None
            ),
            "analysis": analysis.model_dump()
        }

        # 감정 기반 대화 및 추가 질문 생성
        clarification_response = client.responses.create(
            model=OPENAI_MODEL,
            previous_response_id=response_id,
            instructions=CLARIFICATION_PROMPT,
            input=json.dumps(
                clarification_data,
                ensure_ascii=False,
                allow_nan=False
            ),
            text={"format": {"type": "text"}}
        )

        result_text = clarification_response.output_text

        if not result_text or not result_text.strip():
            raise ValueError("추가 질문 생성 결과가 없습니다.")

        # 다음 사용자 답변과 연결
        result_response_id = clarification_response.id

        # 기존 추천 프로필 유지
        # 실제 추천 엔진은 호출하지 않음

    elif analysis.intent == "analyze_track":

        # 개별 곡 분석
        tool_name = analysis.intent

    elif analysis.intent == "search_info":

        # 이전 대화를 활용한 Web Search 실행
        search_result = search_music(
            query=text,
            previous_response_id=response_id
        )

        result_text = search_result["text"]
        result_response_id = search_result["response_id"]

        artifacts["sources"] = search_result["sources"]
        tool_calls.append("web_search")

    elif analysis.intent == "service_help":    
        # 서비스 안내 기능 추가 261201 => 서비스 안내 기능은 응답 메시지만 반환
        result_text = SERVICE_HELP_MESSAGE

    else:

        # 음악과 관련 없는 요청
        result_text = (
            "저는 기분이나 상황에 어울리는 음악을 "
            "찾아드리는 AI 음악 큐레이터예요. "
            "지금 기분이나 듣고 싶은 음악을 알려주시면 "
            "어울리는 곡을 찾아드릴게요! 🎧"
        )

    # Custom Tool 및 Function Calling
    if tool_name is not None:

        # Tool 실행용 프로필 설정
        execution_profile = profile

        if execution_profile is None:
            execution_profile = build_profile(
                analysis=analysis,
                default_length=length
            )
        # 기존 추천과 신규 추천의 실제 음악 특성 조건 비교
        filter_liked_by_levels = (
            previous_profile is None
            or resolve_recommendation_levels(previous_profile)
            != resolve_recommendation_levels(execution_profile)
        )

        # 선호 장르 변경 여부 확인
        filter_liked_by_genres = (
            previous_profile is None
            or set(previous_profile.preferred_genres)
            != set(execution_profile.preferred_genres)
        )

        # 선호 아티스트 변경 여부 확인
        filter_liked_by_artists = (
            previous_profile is None
            or set(previous_profile.preferred_artists)
            != set(execution_profile.preferred_artists)
        )

        tool_input = text

        # 유사곡 추천 시 기준 곡 정보 전달
        if tool_name == "find_similar_tracks" and analysis.track_name:
            tool_input = json.dumps(
                {
                    "user_input": text,
                    "track_name": analysis.track_name,
                    "artist": analysis.artist,
                },
                ensure_ascii=False,
            )

        # 이전 대화를 연결하여 Function Calling 요청
        response = client.responses.create(
            model=OPENAI_MODEL,
            previous_response_id=response_id,
            input=tool_input,
            tools=RECOMMENDATION_TOOLS,
            tool_choice={
                "type": "function",
                "name": tool_name
            },
            parallel_tool_calls=False
        )

        # Custom Tool 실행 및 사용자 피드백 전달
        # 재추천 및 특정 곡 교체 정보도 함께 전달

        # 현재 플레이리스트에 포함된 좋아요 곡만 고정 대상으로 사용
        active_liked = liked.copy()

        if tool_name == "recommend_playlist" and current_ids:
            active_liked &= set(current_ids)

        tool_outputs, artifacts, tool_calls = process_tool_calls(
            response=response,
            profile=execution_profile,
            liked=active_liked,
            disliked=disliked,
            exclude_ids=exclude_ids,
            current_ids=current_ids,
            replace_positions=replace_positions,
            filter_liked_by_levels=filter_liked_by_levels,
            filter_liked_by_genres=filter_liked_by_genres,
            filter_liked_by_artists=filter_liked_by_artists,
        )

        if not tool_outputs:
            raise ValueError("Tool 실행 결과가 존재하지 않습니다.")

        # Tool별 결과 데이터 확인
        result_key = {
            "recommend_playlist": "playlist",
            "replace_track": "playlist",
            "find_similar_tracks": "similar_tracks",
            "analyze_track": "track_analysis",
        }.get(tool_name)

        tool_result = artifacts.get(result_key, {})

        # 공통 실패 여부 확인
        is_failed = (
            tool_result.get("ok") is False
            or tool_result.get("found") is False
            or (
                tool_name != "analyze_track"
                and not tool_result.get("tracks")
            )
        )

        # Tool 실행 결과가 실패인 경우
        if is_failed:

            error = tool_result.get("error") or {}

            result_text = (
                tool_result.get("message")
                or error.get("message")
                or "조건에 맞는 곡을 찾지 못했어요."
            )

            # Function Calling 응답 체인 마무리
            final_response = client.responses.create(
                model=OPENAI_MODEL,
                previous_response_id=response.id,
                instructions="제공된 실패 안내 메시지만 그대로 반환한다.",
                input=[
                    *tool_outputs,
                    {
                        "role": "user",
                        "content": result_text,
                    },
                ],
                text={"format": {"type": "text"}}
            )

            result_response_id = final_response.id

            # 실패한 결과 표시 방지
            artifacts.pop(result_key, None)
            artifacts.pop("replaced_tracks", None)

            # 기존 추천 프로필 유지
            profile = previous_profile

        # 특정 곡 교체 결과 처리
        elif tool_name == "replace_track":

            recommendation_result = artifacts["playlist"]

            # 교체된 곡만 추출
            replaced_tracks = artifacts["replaced_tracks"]

            changed_ids = {
                track["new_track_id"]
                for track in replaced_tracks
            }

            changed_result = {
                **recommendation_result,
                "tracks": [
                    track
                    for track in recommendation_result["tracks"]
                    if track["track_id"] in changed_ids
                ],
                "count": len(replaced_tracks),
            }

            # 교체된 곡의 추천 이유만 생성
            # reason_generator.py에서 교체 전용 처리 연동 예정
            reasons = generate_reasons(
                profile=execution_profile,
                recommendation_result=changed_result,
                previous_response_id=response.id,
                tool_outputs=tool_outputs,
                replacement=True,
            )

            # 기존 곡의 추천 이유 유지
            previous_reason_map = {
                track["track_id"]: track.get("why", "")
                for track in current_playlist
            }

            # 새로 교체된 곡의 추천 이유 저장
            new_reason_map = {
                track["track_id"]: track["why"]
                for track in reasons["track_reasons"]
            }

            # 기존 추천 이유와 새로운 추천 이유 결합
            reason_map = {
                **previous_reason_map,
                **new_reason_map,
            }

            # 전체 플레이리스트 순서에 맞춰 추천 이유 구성
            artifacts["track_reasons"] = [
                {
                    "track_id": track["track_id"],
                    "why": reason_map.get(
                        track["track_id"],
                        ""
                    ),
                }
                for track in recommendation_result["tracks"]
            ]

            # 교체한 곡 번호를 사용자에게 안내
            position_text = ", ".join(
                f"{position}번"
                for position in replace_positions
            )

            result_text = (
                f"{position_text} 곡을 교체했어요! "
                "나머지 곡과 기존 추천 조건은 그대로 유지했어요. 🎧"
            )

            result_response_id = reasons["response_id"]

        # 일반 추천 결과 기반 개인화된 추천 이유 생성
        elif tool_name in (
            "recommend_playlist",
            "find_similar_tracks"
        ):

            # 추천 결과 구분
            artifact_key = (
                "playlist"
                if tool_name == "recommend_playlist"
                else "similar_tracks"
            )

            recommendation_result = artifacts[artifact_key]

            # 장르 지원 여부 확인
            preferences = recommendation_result.get("preferences") or {}
            unknown_genres = preferences.get("unknown_genres") or []
            supported_genres = preferences.get("genres") or []

            # 요청한 선호 장르가 모두 미지원인 경우
            if (
                tool_name == "recommend_playlist"
                and recommendation_result.get("ok", True)
                and execution_profile.preferred_genres
                and unknown_genres
                and not supported_genres
            ):
                genre_text = ", ".join(unknown_genres)

                result_text = (
                    f"현재 Mind List에서는 {genre_text} 장르를 "
                    "찾을 수 없어요. "
                    "다른 장르나 원하는 음악 분위기를 알려주시면 "
                    "어울리는 곡을 추천해 드릴게요."
                )

                # Function Calling 응답 체인 마무리
                final_response = client.responses.create(
                    model=OPENAI_MODEL,
                    previous_response_id=response.id,
                    instructions=(
                        "요청한 선호 장르를 지원하지 않아 "
                        "추천 결과를 사용자에게 제공하지 않는다. "
                        "제공된 안내 메시지만 그대로 반환한다."
                    ),
                    input=[
                        *tool_outputs,
                        {
                            "role": "user",
                            "content": result_text,
                        },
                    ],
                )

                result_response_id = final_response.id

                # 관련 없는 추천 결과 표시 방지
                artifacts.pop(artifact_key, None)

                # 기존 추천 프로필 유지
                profile = previous_profile

            else:
                # 실제 추천 결과 기반 추천 이유 생성
                reasons = generate_reasons(
                    profile=execution_profile,
                    recommendation_result=recommendation_result,
                    previous_response_id=response.id,
                    tool_outputs=tool_outputs
                )

                result_text = reasons["summary"]
                # 요청한 곡 수보다 추천 결과가 부족한 경우 안내
                requested_count = execution_profile.length
                actual_count = len(
                    recommendation_result.get("tracks", [])
                )

                if 0 < actual_count < requested_count:
                    result_text = (
                        f"요청하신 {requested_count}곡 중 "
                        f"{actual_count}곡을 추천할 수 있었어요.\n\n"
                        + result_text
                    )

                result_response_id = reasons["response_id"]

                # 곡별 추천 이유 저장
                artifacts["track_reasons"] = reasons["track_reasons"]

        else:

            # 개별 곡 분석 결과 설명
            final_response = client.responses.create(
                model=OPENAI_MODEL,
                previous_response_id=response.id,
                instructions=FINAL_RESPONSE_PROMPT,
                input=tool_outputs,
                text={"format": {"type": "text"}}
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
