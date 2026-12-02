"""C파트 추천 조건 변경 및 좋아요 필터링 테스트."""

import pandas as pd
import pytest


from types import SimpleNamespace
from agent import service
from agent.profile_builder import RecommendationProfile
from agent.tools import recommend_playlist
from recommendation import feedback, safe


@pytest.fixture
def fake_engine(monkeypatch):
    """테스트용 카탈로그 및 추천 엔진."""

    catalog = pd.DataFrame({
        "track_id": ["a", "b", "c"],
        "artists": ["Artist A", "Artist B", "Artist A"],
        "genres": [["jazz"], ["hip-hop"], ["rock"]],
        "explicit": [False, False, True],
        "energy": [0.4, 1.0, 0.5],
    })

    def fake_recommend(**kwargs):
        return kwargs

    monkeypatch.setattr(
        feedback, "get_catalog", lambda: catalog
    )

    monkeypatch.setattr(
        feedback, "recommend_with_feedback", fake_recommend
    )

    monkeypatch.setattr(
        safe, "recommend_playlist", fake_recommend
    )


# 1. 동일 음악 특성 조건에서 좋아요 유지
def test_same_levels_keep_liked(fake_engine):
    profile = RecommendationProfile(
        levels={"energy": "low"},
        length=5,
    )

    result = recommend_playlist(
        profile,
        liked={"b"},
        filter_liked_by_levels=False,
    )

    assert result["liked_ids"] == ["b"]


# 2. 신규 음악 특성과 충돌하는 좋아요 고정 해제
def test_changed_levels_release_liked(fake_engine):
    profile = RecommendationProfile(
        levels={"energy": "low"},
        length=5,
    )

    result = recommend_playlist(
        profile,
        liked={"a", "b"},
        filter_liked_by_levels=True,
    )

    assert result["liked_ids"] == ["a"]


# 3. 동일 장르 조건에서 좋아요 유지
def test_same_genre_keep_liked(fake_engine):
    profile = RecommendationProfile(
        levels={},
        length=5,
        preferred_genres=["hip-hop"],
    )

    result = recommend_playlist(
        profile,
        liked={"a", "b"},
        filter_liked_by_genres=False,
    )

    assert result["liked_ids"] == ["a", "b"]


# 4. 신규 장르와 충돌하는 좋아요 고정 해제
def test_changed_genre_release_liked(fake_engine):
    profile = RecommendationProfile(
        levels={},
        length=5,
        preferred_genres=["hip-hop"],
    )

    result = recommend_playlist(
        profile,
        liked={"a", "b"},
        filter_liked_by_genres=True,
    )

    assert result["liked_ids"] == ["b"]


# 5. 제외 장르는 항상 적용
def test_excluded_genre_release_liked(fake_engine):
    profile = RecommendationProfile(
        levels={},
        length=5,
        excluded_genres=["jazz"],
    )

    result = recommend_playlist(
        profile,
        liked={"a", "b"},
        filter_liked_by_genres=False,
    )

    assert result["liked_ids"] == ["b"]


# 6. 동일 아티스트 조건에서 좋아요 유지
def test_same_artist_keep_liked(fake_engine):
    profile = RecommendationProfile(
        levels={},
        length=5,
        preferred_artists=["Artist B"],
    )

    result = recommend_playlist(
        profile,
        liked={"a", "b"},
        filter_liked_by_artists=False,
    )

    assert result["liked_ids"] == ["a", "b"]


# 7. 신규 아티스트와 충돌하는 좋아요 고정 해제
def test_changed_artist_release_liked(fake_engine):
    profile = RecommendationProfile(
        levels={},
        length=5,
        preferred_artists=["Artist B"],
    )

    result = recommend_playlist(
        profile,
        liked={"a", "b"},
        filter_liked_by_artists=True,
    )

    assert result["liked_ids"] == ["b"]


# 8. 원본 좋아요 기록 보존
def test_original_liked_is_preserved(fake_engine):
    profile = RecommendationProfile(
        levels={},
        length=5,
        preferred_genres=["hip-hop"],
    )

    liked = {"a", "b"}

    result = recommend_playlist(
        profile,
        liked=liked,
    )

    assert result["liked_ids"] == ["b"]
    assert liked == {"a", "b"}


# 9. 싫어요 우선 적용
def test_disliked_has_priority(fake_engine):
    profile = RecommendationProfile(
        levels={},
        length=5,
    )

    result = recommend_playlist(
        profile,
        liked={"a", "b"},
        disliked={"a"},
    )

    assert result["liked_ids"] == ["b"]
    assert "a" in result["exclude_ids"]


# 10. 선정성 제외 조건 유지
def test_explicit_filter_is_preserved(fake_engine):
    profile = RecommendationProfile(
        levels={},
        length=5,
        allow_explicit=False,
    )

    result = recommend_playlist(
        profile,
        liked={"a", "c"},
    )

    assert result["liked_ids"] == ["a"]


# 11. 선호 아티스트의 장르 예외 유지
def test_preferred_artist_genre_exception(fake_engine):
    profile = RecommendationProfile(
        levels={},
        length=5,
        preferred_genres=["hip-hop"],
        preferred_artists=["Artist A"],
    )

    result = recommend_playlist(
        profile,
        liked={"a"},
        filter_liked_by_genres=True,
        filter_liked_by_artists=True,
    )

    assert result["liked_ids"] == ["a"]

    # ==================================================
# Agent Service 연동 테스트
# ==================================================

@pytest.fixture
def fake_service(monkeypatch):
    captured = {}

    monkeypatch.setattr(
        service,
        "analyze_intent",
        lambda *args, **kwargs: SimpleNamespace(
            intent="recommend_playlist"
        ),
    )

    monkeypatch.setattr(
        service.client.responses,
        "create",
        lambda **kwargs: SimpleNamespace(
            id="test_response",
            output_text="테스트 응답",
        ),
    )

    def fake_process(**kwargs):
        captured.update(kwargs)

        return (
            [{"type": "function_call_output"}],
            {
                "playlist": {
                    "tracks": captured.get("test_tracks", []),
                    "count": len(captured.get("test_tracks", [])),
                    "preferences": captured.get(
                        "test_preferences", {}
                    ),
                }
            },
            [],
        )

    monkeypatch.setattr(
        service, "process_tool_calls", fake_process
    )

    monkeypatch.setattr(
        service,
        "generate_reasons",
        lambda **kwargs: {
            "summary": "추천 완료",
            "response_id": "test_final",
            "track_reasons": [],
        },
    )

    return captured


# 12~15. 추천 조건 변경 여부 전달
@pytest.mark.parametrize(
    "changes, expected",
    [
        ({}, (False, False, False)),
        (
            {"levels": {"energy": "high"}},
            (True, False, False),
        ),
        (
            {"preferred_genres": ["rock"]},
            (False, True, False),
        ),
        (
            {"preferred_artists": ["Artist B"]},
            (False, False, True),
        ),
    ],
)
def test_service_condition_flags(
    monkeypatch, fake_service, changes, expected
):
    from dataclasses import replace

    previous = RecommendationProfile(
        levels={"energy": "low"},
        length=5,
        preferred_genres=["jazz"],
        preferred_artists=["Artist A"],
    )

    new_profile = replace(previous, **changes)

    monkeypatch.setattr(
        service,
        "build_profile",
        lambda *args, **kwargs: new_profile,
    )

    service.run_agent(
        text="음악 추천해 줘",
        profile=previous,
        liked={"a"},
        current_ids=["a", "b"],
    )

    actual = (
        fake_service["filter_liked_by_levels"],
        fake_service["filter_liked_by_genres"],
        fake_service["filter_liked_by_artists"],
    )

    assert actual == expected


# 16. 현재 플레이리스트에 없는 좋아요 곡 재고정 방지
def test_service_only_pins_current_liked(
    monkeypatch, fake_service
):
    profile = RecommendationProfile(
        levels={},
        length=5,
    )

    monkeypatch.setattr(
        service,
        "build_profile",
        lambda *args, **kwargs: profile,
    )

    liked = {"a", "b"}

    _, ctx = service.run_agent(
        text="다시 추천해 줘",
        profile=profile,
        liked=liked,
        current_ids=["b", "c"],
    )

    assert fake_service["liked"] == {"b"}
    assert ctx.liked == {"a", "b"}
    assert liked == {"a", "b"}


# 17. 미지원 장르 요청 시 기존 상태 유지
def test_service_unknown_genre_preserves_profile(
    monkeypatch, fake_service
):
    previous = RecommendationProfile(
        levels={},
        length=5,
        preferred_genres=["jazz"],
    )

    new_profile = RecommendationProfile(
        levels={},
        length=5,
        preferred_genres=["unknown-genre"],
    )

    monkeypatch.setattr(
        service,
        "build_profile",
        lambda *args, **kwargs: new_profile,
    )

    fake_service["test_preferences"] = {
        "genres": [],
        "unknown_genres": ["unknown-genre"],
    }
    # 실제 엔진은 없는 장르를 요청받으면 장르 조건 없이 곡을 채워 돌려준다
    # (곡이 0곡이면 '추천 실패'로 처리되어 장르 안내 대신 일반 실패 문구가 나온다)
    fake_service["test_tracks"] = [
        {"track_id": "x", "track_name": "곡", "artists": "가수", "energy": 0.5, "valence": 0.5}
    ]

    turn, ctx = service.run_agent(
        text="unknown-genre 추천해 줘",
        profile=previous,
        liked={"a"},
        current_ids=["a", "b"],
    )

    assert ctx.profile == previous
    assert ctx.liked == {"a"}
    assert "playlist" not in turn.artifacts
    assert "track_reasons" not in turn.artifacts
    assert "unknown-genre" in turn.text
    assert "찾을 수 없어요" in turn.text