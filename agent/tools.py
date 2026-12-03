import json

from recommendation.tools import rank_external_tracks
from agent.profile_builder import RecommendationProfile
from agent.prompts import (
    SPOTIFY_TITLE_RULE,
    SPOTIFY_ARTIST_RULE,
)


# OpenAI Function Calling 도구 정의
RECOMMENDATION_TOOLS = [
    {
        "type": "function",
        "name": "recommend_playlist",
        "description": "사용자의 감정과 상황에 맞는 플레이리스트를 추천한다.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "replace_track",
        "description": "현재 플레이리스트에서 사용자가 지정한 곡만 교체한다.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        "strict": True,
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
                    "description": "기준 곡 제목. " + SPOTIFY_TITLE_RULE,
                },
                "artist": {
                    "type": ["string", "null"],
                    "description": "기준 아티스트 이름. " + SPOTIFY_ARTIST_RULE,
                },
            },
            "required": ["track_name", "artist"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "analyze_track",
        "description": ("특정 곡의 분위기와 오디오 피처를 분석한다. "
                        "결과의 best_situation_name은 이 곡이 가장 잘 어울리는 상황(수면·공부·집중·파티·휴식)이다. "
                        "'이 곡 공부할 때 듣기 좋아?' 같은 질문에는 이 값으로 답하고 확률이나 퍼센트는 말하지 않는다. "
                        "null이면 특정 상황에 두드러지게 어울리는 곡은 아니라고 답한다. "
                        "source가 reccobeats면 기본 데이터에 없는 곡을 실시간으로 분석·예측한 결과임을 함께 알린다."),
        "parameters": {
            "type": "object",
            "properties": {
                "track_name": {
                    "type": "string",
                    "description": "분석할 곡 제목. " + SPOTIFY_TITLE_RULE,
                },
                "artist": {
                    "type": ["string", "null"],
                    "description": "아티스트 이름. " + SPOTIFY_ARTIST_RULE,
                },
            },
            "required": ["track_name", "artist"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]

def request_track(track_name: str, artist: str | None = None) -> dict:
    """B파트를 통해 사용자가 요청한 곡을 조회한다.

    반환값에 in_catalog(카탈로그에 있는 곡인지)를 붙인다.
    곡의 source 값으로는 구분할 수 없다: ReccoBeats로 보강한 곡은 카탈로그 안에 있어도
    source가 "reccobeats"이다. 카탈로그 여부는 lookup_track의 status("catalog")로 판단한다.
    """
    from machine_learning.track_lookup import lookup_track

    statuses = []

    def _lookup(name, artist_name):
        res = lookup_track(name, artist_name)
        statuses.append(res.get("status"))
        return res

    result = rank_external_tracks(
        items=[{"track_name": track_name, "artist": artist}],
        levels={"energy": "mid"},
        n=1,
        lookup=_lookup,
    )
    result["in_catalog"] = bool(result.get("tracks")) and statuses[:1] == ["catalog"]
    return result

def resolve_recommendation_levels(
    profile: RecommendationProfile
) -> dict[str, str]:
    """상황별 참고 프로필과 사용자 음악 조건을 결합한다."""

    # 기존 사용자 조건 복사
    user_levels = profile.levels.copy()

    # 상황별 참고 프로필이 없으면 기존 조건 사용
    if profile.reference_situation is None:
        return user_levels

    # B파트에 구현된 상황별 단계 변환 기능 활용
    from recommendation.safe import _situation_levels

    situation_profiles = _situation_levels()

    situation_levels = situation_profiles.get(
        profile.reference_situation,
        {},
    )

    # 상황별 기본 조건보다 사용자 조건을 우선 적용
    return {
        **situation_levels,
        **user_levels,
    }


def recommend_playlist(
    profile: RecommendationProfile,
    liked: set[str] | None = None,
    disliked: set[str] | None = None,
    exclude_ids: set[str] | None = None,
    filter_liked_by_levels: bool = True,
    filter_liked_by_genres: bool = True,
    filter_liked_by_artists: bool = True,
) -> dict:
    """B파트 플레이리스트 추천 및 피드백 반영"""

    #  recommendation.playlist =>  recommendation.safe 로 변경 
    from recommendation.safe import (
        recommend_playlist as engine_recommend_playlist
    )

    from recommendation.feedback import (
        recommend_with_feedback,
        get_catalog,
        _artist_key,
    )

    from recommendation.preferences import (
        catalog_genres,
        resolve_genres,
        genre_mask,
        find_artist_tracks,
    )

    final_levels = resolve_recommendation_levels(profile)

    liked = set(liked or ())
    disliked = set(disliked or ())

    # 싫어요 우선 적용
    liked -= disliked

    # 좋아요 곡에도 현재 추천 조건 적용
    if liked:
        from recommendation.profile import build_target_profile

        catalog = get_catalog()

        liked_tracks = catalog[
            catalog["track_id"].isin(liked)
        ].copy()

        # 선정성 제외 조건 적용
        if not profile.allow_explicit:
            liked_tracks = liked_tracks[
                ~liked_tracks["explicit"].astype(bool)
            ]

        # 현재 음악 특성 조건 적용
        if filter_liked_by_levels and final_levels:
            target_profile = build_target_profile(final_levels)

            for feature, (low, high) in target_profile["ranges"].items():
                liked_tracks = liked_tracks[
                    liked_tracks[feature].between(low, high)
                ]

        # 전체 카탈로그 기준으로 장르 조건 해석
        vocab = catalog_genres(catalog)

        preferred, _ = resolve_genres(
            profile.preferred_genres, vocab
        )
        excluded_genres, _ = resolve_genres(
            profile.excluded_genres, vocab
        )

        # 선호 아티스트 곡 확인
        artist_tracks, found_artists, _ = find_artist_tracks(
            catalog,
            [_artist_key(name) for name in profile.preferred_artists],
        )
        artist_ids = set(artist_tracks["track_id"])

        # 제외 장르는 항상 적용
        if excluded_genres:
            liked_tracks = liked_tracks[
                ~genre_mask(liked_tracks, excluded_genres)
            ]

        # 선호 장르 변경 시 충돌하는 곡 고정 해제
        # 선호 아티스트 곡은 B파트 정책에 따라 유지
        if filter_liked_by_genres and preferred:
            liked_tracks = liked_tracks[
                genre_mask(liked_tracks, preferred)
                | liked_tracks["track_id"].isin(artist_ids)
            ]

        # 선호 아티스트 변경 시 다른 아티스트 곡 고정 해제
        if filter_liked_by_artists and found_artists:
            liked_tracks = liked_tracks[
                liked_tracks["track_id"].isin(artist_ids)
            ]

        # 현재 조건을 만족하는 좋아요 곡만 고정
        liked &= set(liked_tracks["track_id"])

    # 기존 추천곡 제외 (좋아요한 곡은 유지)
    excluded = (set(exclude_ids or ()) - liked) | disliked

    # 피드백 또는 재추천 조건이 있는 경우
    if liked or excluded:
        return recommend_with_feedback(
            levels=final_levels,
            n=profile.length,
            flow=profile.flow,
            by=profile.by,
            allow_explicit=profile.allow_explicit,
            liked_ids=sorted(liked),
            exclude_ids=sorted(excluded),
            preferred_genres=profile.preferred_genres,
            excluded_genres=profile.excluded_genres,
            preferred_artists=profile.preferred_artists,
            situation=profile.reference_situation,
        )

    # 기본 추천
    return engine_recommend_playlist(
        levels=final_levels,
        n=profile.length,
        flow=profile.flow,
        by=profile.by,
        exclude_explicit=not profile.allow_explicit,
        preferred_genres=profile.preferred_genres,
        excluded_genres=profile.excluded_genres,
        preferred_artists=profile.preferred_artists,
        situation=profile.reference_situation,
    )


def replace_track(
    profile: RecommendationProfile,
    current_ids: list[str],
    replace_positions: list[int],
    disliked: set[str] | None = None,
) -> dict:
    """현재 플레이리스트에서 지정한 곡만 교체한다."""

    from recommendation.feedback import (
        replace_track as engine_replace_track
    )

    # 현재 플레이리스트 확인
    if not current_ids:
        raise ValueError("현재 플레이리스트가 없습니다.")

    # 교체할 곡 번호 확인
    if not replace_positions:
        raise ValueError("교체할 곡 번호가 필요합니다.")

    # 곡 번호 범위 검사
    for position in replace_positions:
        if type(position) is not int:
            raise ValueError("곡 번호는 정수여야 합니다.")

        if not 1 <= position <= len(current_ids):
            raise ValueError(
                f"{position}번 곡은 현재 플레이리스트에 없습니다."
            )

    # 중복된 교체 번호 제거
    positions = sorted(set(replace_positions))

    # 기존 추천 조건 유지
    final_levels = resolve_recommendation_levels(profile)

    # 현재 곡 목록 복사 (순서 유지)
    updated_ids = list(current_ids)

    # 기존 곡 및 싫어요 곡 제외
    excluded = set(current_ids) | set(disliked or ())

    replaced_tracks = []

    # 지정한 곡을 순서대로 교체
    for position in positions:

        index = position - 1
        replace_id = updated_ids[index]

        result = engine_replace_track(
            levels=final_levels,
            current_ids=updated_ids,
            replace_id=replace_id,
            exclude_ids=sorted(excluded),
            allow_explicit=profile.allow_explicit,
            preferred_genres=profile.preferred_genres,
            excluded_genres=profile.excluded_genres,
            situation=profile.reference_situation,
        )

        new_track = result["track"]

        # 교체 결과 반영
        updated_ids = [
            track["track_id"]
            for track in result["tracks"]
        ]

        # 교체된 기존 곡과 새로운 곡의 중복 추천 방지
        excluded.add(replace_id)
        excluded.add(new_track["track_id"])

        replaced_tracks.append({
            "position": position,
            "old_track_id": replace_id,
            "new_track_id": new_track["track_id"],
            "track": new_track,
        })

    # 전체 교체 결과 저장
    result["replaced_tracks"] = replaced_tracks
    result["replace_positions"] = positions

    return result


def find_similar_tracks(
    track_name: str,
    artist: str | None,
    profile: RecommendationProfile,
) -> dict:
    """B파트 유사곡 추천 함수를 호출한다."""

    from recommendation.tools import (
        find_similar_tracks as engine_find_similar_tracks
    )

    return engine_find_similar_tracks(
        track_name=track_name,
        artist=artist,
        n=profile.length,
    )


def analyze_track(
    track_name: str,
    artist: str | None,
) -> dict:
    """B파트 개별 곡 분석 함수를 호출한다."""

    from recommendation.tools import (
        analyze_track as engine_analyze_track
    )

    return engine_analyze_track(
        track_name=track_name,
        artist=artist,
    )


def extract_track_arguments(
    arguments: dict
) -> tuple[str, str | None]:
    """곡 제목과 아티스트 인자를 검사한다."""

    track_name = arguments.get("track_name")
    artist = arguments.get("artist")

    if not isinstance(track_name, str) or not track_name.strip():
        raise ValueError("곡 제목이 필요합니다.")

    if artist is not None and not isinstance(artist, str):
        raise ValueError("아티스트 이름은 문자열이어야 합니다.")

    if artist is not None:
        artist = artist.strip() or None

    return track_name.strip(), artist


def execute_tool(
    tool_name: str,
    arguments: dict,
    profile: RecommendationProfile,
    liked: set[str] | None = None,
    disliked: set[str] | None = None,
    exclude_ids: set[str] | None = None,
    current_ids: list[str] | None = None,
    replace_positions: list[int] | None = None,
    filter_liked_by_levels: bool = True,
    filter_liked_by_genres: bool = True,
    filter_liked_by_artists: bool = True,
) -> dict:
    """호출된 Tool 이름에 따라 실제 함수를 실행한다."""

    if tool_name == "recommend_playlist":
        return recommend_playlist(
            profile=profile,
            liked=liked,
            disliked=disliked,
            exclude_ids=exclude_ids,
            filter_liked_by_levels=filter_liked_by_levels,
            filter_liked_by_genres=filter_liked_by_genres,
            filter_liked_by_artists=filter_liked_by_artists,
        )

    if tool_name == "replace_track":
        return replace_track(
            profile=profile,
            current_ids=current_ids or [],
            replace_positions=replace_positions or [],
            disliked=disliked,
        )

    if tool_name == "find_similar_tracks":
        track_name, artist = extract_track_arguments(arguments)

        return find_similar_tracks(
            track_name=track_name,
            artist=artist,
            profile=profile,
        )

    if tool_name == "analyze_track":
        track_name, artist = extract_track_arguments(arguments)

        return analyze_track(
            track_name=track_name,
            artist=artist,
        )

    raise ValueError(f"지원하지 않는 Tool입니다: {tool_name}")


def serialize_result(result: dict) -> str:
    """추천 및 분석 결과를 JSON 문자열로 변환한다."""

    return json.dumps(
        result,
        ensure_ascii=False,
        allow_nan=False,
    )


def process_tool_calls(
    response,
    profile: RecommendationProfile,
    liked: set[str] | None = None,
    disliked: set[str] | None = None,
    exclude_ids: set[str] | None = None,
    current_ids: list[str] | None = None,
    replace_positions: list[int] | None = None,
    filter_liked_by_levels: bool = True,
    filter_liked_by_genres: bool = True,
    filter_liked_by_artists: bool = True,
) -> tuple[list[dict], dict, list[str]]:
    """GPT의 Function Call을 실행하고 결과를 반환한다."""

    tool_outputs = []
    artifacts = {}
    tool_calls = []

    for item in response.output:

        if item.type != "function_call":
            continue

        try:
            arguments = json.loads(item.arguments)

            result = execute_tool(
                tool_name=item.name,
                arguments=arguments,
                profile=profile,
                liked=liked,
                disliked=disliked,
                exclude_ids=exclude_ids,
                current_ids=current_ids,
                replace_positions=replace_positions,
                filter_liked_by_levels=filter_liked_by_levels,
                filter_liked_by_genres=filter_liked_by_genres,
                filter_liked_by_artists=filter_liked_by_artists,
            )

            output = serialize_result(result)

        except Exception as exc:
            print(f"[Tool Error] {item.name}: {exc}")

            result = {
                "ok": False,
                "error": {
                    "code": "TOOL_EXECUTION_ERROR",
                    "message": "요청을 처리하지 못했어요. 다시 시도해 주세요.",
                },
            }

            output = serialize_result(result)

        if item.name == "recommend_playlist":
            artifacts["playlist"] = result

        elif item.name == "replace_track":
            artifacts["playlist"] = result
            artifacts["replaced_tracks"] = result.get("replaced_tracks", [])

        elif item.name == "find_similar_tracks":
            artifacts["similar_tracks"] = result

        elif item.name == "analyze_track":
            artifacts["track_analysis"] = result

        tool_calls.append(item.name)

        tool_outputs.append({
            "type": "function_call_output",
            "call_id": item.call_id,
            "output": output,
        })

    return tool_outputs, artifacts, tool_calls
