import json

from agent.profile_builder import RecommendationProfile


# OpenAI Function Calling에 사용할 추천 도구 정의
RECOMMENDATION_TOOLS = [
    {
        "type": "function",
        "name": "recommend_playlist",
        "description": "사용자의 감정, 상황, 음악 선호 조건에 맞는 플레이리스트를 추천한다.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        "strict": True
    },
    {
        "type": "function",
        "name": "find_similar_tracks",
        "description": "사용자가 지정한 곡과 음악적 특성이 유사한 곡을 추천한다.",
        "parameters": {
            "type": "object",
            "properties": {
                "track_name": {
                    "type": "string",
                    "description": "기준 곡 제목",
                },
                "artist": {
                    "type": ["string", "null"],
                    "description": "기준 아티스트 이름. 미지정 시 null",
                }
            },
            "required": ["track_name", "artist"],
            "additionalProperties": False
        },
        "strict": True
    }
]


def recommend_playlist(
    profile: RecommendationProfile,
    liked: set[str],
    disliked: set[str]
):
    """추천 목표 프로필을 기반으로 플레이리스트를 생성한다."""
    from recommendation.engine import make_playlist

    return make_playlist(
        profile=profile,
        liked=liked,
        disliked=disliked,
    )


def find_similar_tracks(
    track_name: str,
    artist: str | None,
    profile: RecommendationProfile,
    liked: set[str],
    disliked: set[str],
):
    """기준 곡과 음악적 특성이 유사한 곡을 추천한다."""
    from recommendation.engine import find_similar_tracks as engine_find_similar_tracks

    return engine_find_similar_tracks(
        track_name=track_name,
        artist=artist,
        profile=profile,
        liked=liked,
        disliked=disliked,
    )


def execute_tool(
    tool_name: str,
    arguments: dict,
    profile: RecommendationProfile,
    liked: set[str],
    disliked: set[str],
):
    """호출된 Tool 이름에 따라 추천 함수를 실행한다."""
    if tool_name == "recommend_playlist":
        return recommend_playlist(
            profile=profile,
            liked=liked,
            disliked=disliked,
        )

    if tool_name == "find_similar_tracks":
        track_name = arguments.get("track_name")
        artist = arguments.get("artist")

        if not isinstance(track_name, str) or not track_name.strip():
            raise ValueError("기준 곡 제목이 필요합니다.")

        if artist is not None and not isinstance(artist, str):
            raise ValueError("아티스트 이름은 문자열이어야 합니다.")

        if artist is not None:
            artist = artist.strip() or None

        return find_similar_tracks(
            track_name=track_name.strip(),
            artist=artist,
            profile=profile,
            liked=liked,
            disliked=disliked,
        )

    raise ValueError(f"지원하지 않는 Tool입니다: {tool_name}")


def serialize_playlist(playlist) -> str:
    """실제 추천 결과를 GPT에 전달할 JSON 문자열로 변환한다."""
    columns = [
        "position",
        "track_name",
        "artists",
        "mood_name",
        "energy",
        "valence",
        "target_energy",
        "target_valence",
        "why",
    ]

    tracks = json.loads(
        playlist.tracks[columns].to_json(
            orient="records",
            force_ascii=False,
        )
    )

    result = {
        "track_count": len(tracks),
        "n_candidates": int(playlist.n_candidates),
        "n_replaced": int(playlist.n_replaced),
        "tracks": tracks,
    }

    return json.dumps(result, ensure_ascii=False)


def process_tool_calls(
    response,
    profile: RecommendationProfile,
    liked: set[str],
    disliked: set[str]
) -> tuple[list[dict], dict, list[str]]:
    """GPT의 Function Call을 실행하고 결과를 반환한다."""
    tool_outputs = []
    artifacts = {}
    tool_calls = []

    for item in response.output:
        if item.type != "function_call":
            continue

        arguments = json.loads(item.arguments)

        playlist = execute_tool(
            tool_name=item.name,
            arguments=arguments,
            profile=profile,
            liked=liked,
            disliked=disliked,
        )

        output = serialize_playlist(playlist)

        # 프론트엔드에 전달할 실제 추천 결과
        artifacts["playlist"] = playlist

        # 실행한 Tool 이름 기록
        tool_calls.append(item.name)

        # GPT에 전달할 Function Calling 실행 결과
        tool_outputs.append({
            "type": "function_call_output",
            "call_id": item.call_id,
            "output": output,
        })

    return tool_outputs, artifacts, tool_calls,
