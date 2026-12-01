"""recommendation/safe.py 테스트 — 어떤 입력에도 예외 없이 {"ok": ...} 로 답하는지 확인."""
import json

import pytest

from machine_learning.data import CATALOG_PATH

pytestmark = pytest.mark.skipif(not CATALOG_PATH.exists(), reason="catalog.csv 없음 (python -m machine_learning.train)")

from recommendation import (  # noqa: E402
    TOOL_SCHEMAS, analyze_track, find_similar_tracks, recommend_playlist, run_function_call,
)
from recommendation.safe import MAX_N  # noqa: E402


def code(result):
    return result["error"]["code"]


def test_situation_only_works_with_korean_alias():
    r = recommend_playlist(situation="공부", n=4)
    assert r["ok"] and r["count"] == 4 and r["situation"] == "study"


def test_none_levels_are_skipped_and_user_levels_win():
    r = recommend_playlist(situation="study", levels={"energy": "높음", "valence": None}, n=3)
    assert r["ok"] and r["levels"]["energy"] == "high"


def test_levels_as_json_string_and_uppercase():
    assert recommend_playlist(levels='{"energy": "LOW"}', n=3)["ok"]


@pytest.mark.parametrize("kwargs", [
    {"levels": {"foo": "low"}},                    # 모르는 특성
    {"levels": {"energy": "엄청"}},                # 모르는 단계
    {"situation": "출근"},                          # 모르는 상황
    {"situation": "party", "n": "abc"},            # 정수 아님
    {"situation": "party", "flow": "zigzag"},      # 모르는 흐름
    {"situation": "party", "by": "mood"},          # 모르는 기준
])
def test_bad_recommend_input_returns_bad_argument(kwargs):
    r = recommend_playlist(**kwargs)
    assert not r["ok"] and code(r) == "BAD_ARGUMENT"


def test_no_goal_is_allowed_with_warning():
    r = recommend_playlist(n=4)
    assert r["ok"] and r["count"] == 4 and r["warnings"]


def test_n_is_clipped_with_warning():
    r = recommend_playlist(situation="party", n=100)
    assert r["ok"] and r["count"] == MAX_N and r["warnings"]


def test_track_not_found_and_empty_name():
    assert code(find_similar_tracks("zzzzqqq없는곡")) == "TRACK_NOT_FOUND"
    assert code(analyze_track("zzzzqqq없는곡")) == "TRACK_NOT_FOUND"
    assert code(find_similar_tracks("")) == "BAD_ARGUMENT"


def test_normal_similar_and_analyze():
    assert find_similar_tracks("Comedy", n=3)["count"] == 3
    assert analyze_track("Comedy")["ok"]


def test_missing_catalog_becomes_error(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("catalog.csv")
    monkeypatch.setattr("recommendation.feedback.get_catalog", boom)
    assert code(recommend_playlist(situation="study")) == "CATALOG_MISSING"


def test_unexpected_exception_becomes_internal(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("깨짐")
    monkeypatch.setattr("recommendation.feedback.get_catalog", boom)
    assert code(recommend_playlist(situation="study")) == "INTERNAL"


@pytest.mark.parametrize("name,args,expected", [
    ("recommend_playlist", '{"situation":"sleep","n":3}', None),
    ("recommend_playlist", "{situation", "BAD_ARGUMENTS"),     # 깨진 JSON
    ("foo", "{}", "UNKNOWN_TOOL"),                              # 없는 도구
    ("analyze_track", "{}", "BAD_ARGUMENTS"),                   # 빠진 인자
    ("analyze_track", '{"title":"x"}', "BAD_ARGUMENTS"),        # 모르는 인자
    ("analyze_track", "[1]", "BAD_ARGUMENTS"),                  # 객체가 아님
])
def test_run_function_call_never_raises_and_returns_json(name, args, expected):
    r = json.loads(run_function_call(name, args))
    assert (r["ok"] is True) if expected is None else r["error"]["code"] == expected


def test_tool_schemas_are_json_serializable():
    json.dumps(TOOL_SCHEMAS)
    assert {s["name"] for s in TOOL_SCHEMAS} == {
        "recommend_playlist", "replace_track", "find_similar_tracks", "find_artist_tracks", "analyze_track"}