"""C팀(에이전트)용 안전 진입점.

- 예외를 던지지 않고 {"ok": False, "error": {"code", "message"}} 로 돌려준다.
- LLM이 보내는 들쭉날쭉한 입력(한글 단계, 대소문자, None, 문자열 JSON 등)을 다듬는다.
- situation(sleep/study/party/chill)만 와도 A팀 situation_profiles.json 으로 기본 단계를 만든다.
- TOOL_SCHEMAS / run_function_call : OpenAI Responses API Function Calling 연결용.

기존 playlist.py / tools.py 는 수정하지 않고 위에 얹는 방식이다.
"""
import functools
import inspect
import json
import logging
from functools import lru_cache

from machine_learning.features import (
    FEATURES, LEVELS, MODELS_DIR, load_feature_levels,
)
from recommendation.playlist import FLOWS
from recommendation.playlist import recommend_playlist as _raw_recommend
from recommendation.tools import analyze_track as _raw_analyze
from recommendation.tools import find_similar_tracks as _raw_similar

log = logging.getLogger("recommendation")

MAX_N = 30           # 플레이리스트 최대 곡 수
MAX_SIMILAR_N = 20   # 유사곡 최대 곡 수
SITUATIONS = ("sleep", "study", "party", "chill")
# 사용자가 직접 목표로 줄 수 있는 특성 (스키마에 노출)
TARGET_FEATURES = ["energy", "valence", "danceability", "acousticness", "instrumentalness", "tempo"]

SITUATION_ALIASES = {
    "수면": "sleep", "잠": "sleep", "취침": "sleep",
    "공부": "study", "집중": "study", "작업": "study",
    "파티": "party", "운동": "party", "신나는": "party",
    "휴식": "chill", "힐링": "chill", "편안": "chill", "칠": "chill",
}
LEVEL_ALIASES = {
    "매우_낮음": "very_low", "매우낮음": "very_low", "낮음": "low", "보통": "mid",
    "높음": "high", "매우_높음": "very_high", "매우높음": "very_high",
    "느림": "low", "빠름": "high", "slow": "low", "fast": "high", "medium": "mid",
}


###################################################################
# 1) 오류 형식
class ToolError(Exception):
    """사용자/에이전트 입력이 잘못됐을 때 쓰는 예외. code 는 에러 코드."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def error(code: str, message: str) -> dict:
    """모든 실패는 이 모양으로 돌려준다."""
    return {"ok": False, "error": {"code": code, "message": message}}


def _safe(fn):
    """함수를 감싸서 예외 대신 오류 dict 를 돌려주는 데코레이터."""
    @functools.wraps(fn)
    def inner(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ToolError as e:
            return error(e.code, e.message)
        except FileNotFoundError as e:   # catalog.csv / scaler / nn_index / feature_levels 등
            return error("CATALOG_MISSING",
                         f"필요한 데이터 파일이 없습니다: {e} (먼저 python -m machine_learning.train 실행)")
        except Exception as e:           # 마지막 방어선: 원인은 로그에 남기고 에이전트에는 짧게
            log.exception("recommendation tool failed: %s", fn.__name__)
            return error("INTERNAL", f"{type(e).__name__}: {e}")
    return inner


###################################################################
# 2) 입력 다듬기
def _to_int(name, value, default, lo, hi, warnings):
    '''정수로 바꾸고 lo~hi 로 맞춥니다. 바꾼 경우 warnings 에 이유를 적습니다.'''
    if value is None:
        return default
    if isinstance(value, bool):
        raise ToolError("BAD_ARGUMENT", f"{name} 은 정수여야 합니다: {value!r}")
    try:
        v = int(value)
    except (TypeError, ValueError):
        raise ToolError("BAD_ARGUMENT", f"{name} 은 정수여야 합니다: {value!r}") from None
    clipped = min(hi, max(lo, v))
    if clipped != v:
        warnings.append(f"{name}={v} 은 범위({lo}~{hi})를 벗어나 {clipped} 로 조정했습니다")
    return clipped


def _norm_level(feature: str, value) -> str:
    k = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    k = LEVEL_ALIASES.get(k, k)
    if k not in LEVELS:
        raise ToolError("BAD_ARGUMENT",
                        f"'{feature}' 의 단계 '{value}' 를 알 수 없습니다. 사용 가능: {LEVELS}")
    return k


def clean_levels(levels) -> dict:
    '''에이전트가 보낸 levels 를 {특성: 표준 단계} 로 바꿉니다. 값이 None 인 특성은 건너뜁니다.'''
    if levels in (None, "", {}):
        return {}
    if isinstance(levels, str):
        try:
            levels = json.loads(levels)
        except json.JSONDecodeError:
            raise ToolError("BAD_ARGUMENT", "levels 는 JSON 객체여야 합니다") from None
    if not isinstance(levels, dict):
        raise ToolError("BAD_ARGUMENT", "levels 는 {특성: 단계} 객체여야 합니다")
    out = {}
    for k, v in levels.items():
        feature = str(k).strip().lower()
        if feature not in FEATURES:
            raise ToolError("BAD_ARGUMENT", f"알 수 없는 특성 '{k}'. 사용 가능: {FEATURES}")
        if v is None:       # GoalProfile 처럼 "말하지 않은 특성" 은 None 으로 온다
            continue
        out[feature] = _norm_level(feature, v)
    return out


def resolve_situation(value):
    '''상황 이름(영어/한글 별칭)을 sleep/study/party/chill 로 바꿉니다. 없으면 None.'''
    if value in (None, "", "none"):
        return None
    k = str(value).strip().lower()
    k = SITUATION_ALIASES.get(k, k)
    if k not in SITUATIONS:
        raise ToolError("BAD_ARGUMENT", f"알 수 없는 상황 '{value}'. 사용 가능: {list(SITUATIONS)}")
    return k


def _nearest_level(bands: dict, value: float) -> str:
    '''값이 들어가는 단계 구간을 찾고, 없으면 단계 대표값이 가장 가까운 단계를 고릅니다.'''
    for level in LEVELS:
        if bands[level]["lo"] <= value <= bands[level]["hi"]:
            return level
    return min(LEVELS, key=lambda lv: abs(bands[lv]["value"] - value))


@lru_cache(maxsize=1)
def _situation_levels() -> dict:
    '''A팀 situation_profiles.json 의 중앙값을 단계로 바꿔 {상황: {특성: 단계}} 로 만듭니다.'''
    profiles = json.loads((MODELS_DIR / "situation_profiles.json").read_text(encoding="utf-8"))
    table = load_feature_levels()
    return {
        s: {f: _nearest_level(table[f], float(p["median"][f]))
            for f in TARGET_FEATURES if f in p["median"]}
        for s, p in profiles.items()
    }


###################################################################
# 3) 툴 3종 (안전 버전)  -- C팀이 가져다 쓰는 이름
@_safe
def recommend_playlist(levels=None, situation=None, n=10, flow="keep", by="energy",
                       exclude_explicit=False, min_popularity=0, max_per_artist=2) -> dict:
    '''목표 단계(levels) 또는 상황(situation)으로 플레이리스트를 만듭니다. 실패해도 예외 대신 오류 dict 를 반환합니다.'''
    warnings = []
    sit = resolve_situation(situation)
    given = clean_levels(levels)
    if not given and not sit:
        raise ToolError("BAD_ARGUMENT", "levels 또는 situation 중 하나는 필요합니다")
    final = {**(_situation_levels()[sit] if sit else {}), **given}   # 직접 준 단계가 우선

    flow = str(flow or "keep").strip().lower()
    if flow not in FLOWS:
        raise ToolError("BAD_ARGUMENT", f"flow 는 {list(FLOWS)} 중 하나여야 합니다: {flow!r}")
    by = str(by or "energy").strip().lower()
    if by not in FEATURES:
        raise ToolError("BAD_ARGUMENT", f"by 는 {FEATURES} 중 하나여야 합니다: {by!r}")

    n = _to_int("n", n, 10, 1, MAX_N, warnings)
    min_popularity = _to_int("min_popularity", min_popularity, 0, 0, 100, warnings)
    max_per_artist = _to_int("max_per_artist", max_per_artist, 2, 1, 5, warnings)

    result = _raw_recommend(final, n=n, flow=flow, by=by, min_popularity=min_popularity,
                            allow_explicit=not exclude_explicit, max_per_artist=max_per_artist)
    if result["count"] == 0:
        raise ToolError("NO_CANDIDATES", "조건에 맞는 곡이 없습니다. 조건을 줄여 보세요")
    if result["count"] < n:
        warnings.append(f"후보가 부족해 {result['count']}곡만 추천합니다")
    return {"ok": True, "situation": sit, **result, "warnings": warnings}


@_safe
def find_similar_tracks(track_name, artist=None, n=10) -> dict:
    '''곡 이름(과 아티스트)으로 분위기가 비슷한 곡을 찾습니다.'''
    if not isinstance(track_name, str) or not track_name.strip():
        raise ToolError("BAD_ARGUMENT", "track_name 은 비어 있지 않은 문자열이어야 합니다")
    warnings = []
    n = _to_int("n", n, 10, 1, MAX_SIMILAR_N, warnings)
    result = _raw_similar(track_name, artist or None, n=n)
    if not result["found"]:
        raise ToolError("TRACK_NOT_FOUND", result["message"])
    return {"ok": True, **result, "warnings": warnings}


@_safe
def analyze_track(track_name, artist=None) -> dict:
    '''곡 하나의 분위기 군집과 특성별 단계를 분석합니다.'''
    if not isinstance(track_name, str) or not track_name.strip():
        raise ToolError("BAD_ARGUMENT", "track_name 은 비어 있지 않은 문자열이어야 합니다")
    result = _raw_analyze(track_name, artist or None)
    if not result["found"]:
        raise ToolError("TRACK_NOT_FOUND", result["message"])
    return {"ok": True, **result}


###################################################################
# 4) OpenAI Function Calling 연결
_LEVEL_PROP = {"type": "string", "enum": list(LEVELS)}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "name": "recommend_playlist",
        "description": ("사용자의 기분/상황 목표로 플레이리스트를 만든다. "
                        "곡 이름과 수치는 반드시 이 결과만 사용한다."),
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "situation": {"type": "string", "enum": list(SITUATIONS),
                              "description": "상황 (sleep 수면 / study 공부 / party 파티 / chill 휴식)"},
                "levels": {
                    "type": "object",
                    "description": "특성별 목표 단계. 말하지 않은 특성은 생략한다.",
                    "properties": {f: _LEVEL_PROP for f in TARGET_FEATURES},
                },
                "n": {"type": "integer", "description": f"곡 수 (1~{MAX_N}, 기본 10)"},
                "flow": {"type": "string", "enum": list(FLOWS),
                         "description": "keep 점수순 / up 점점 고조 / down 점점 차분 / arc 올라갔다 내려옴"},
                "exclude_explicit": {"type": "boolean", "description": "선정적/욕설 표시 곡 제외"},
            },
            "required": [],
        },
    },
    {
        "type": "function",
        "name": "find_similar_tracks",
        "description": "곡 이름(과 아티스트)과 분위기가 비슷한 곡을 찾는다.",
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "track_name": {"type": "string", "description": "곡 이름"},
                "artist": {"type": "string", "description": "아티스트 (선택)"},
                "n": {"type": "integer", "description": f"곡 수 (1~{MAX_SIMILAR_N})"},
            },
            "required": ["track_name"],
        },
    },
    {
        "type": "function",
        "name": "analyze_track",
        "description": "곡 하나의 분위기 군집과 특성별 단계, 한 줄 설명을 알려준다.",
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "track_name": {"type": "string", "description": "곡 이름"},
                "artist": {"type": "string", "description": "아티스트 (선택)"},
            },
            "required": ["track_name"],
        },
    },
]

TOOL_FUNCTIONS = {
    "recommend_playlist": recommend_playlist,
    "find_similar_tracks": find_similar_tracks,
    "analyze_track": analyze_track,
}


def _json_default(o):
    return o.item() if hasattr(o, "item") else str(o)   # numpy 숫자 등 방어


def run_function_call(name: str, arguments) -> str:
    '''
    함수 이름과 인자(JSON 문자열 또는 dict)를 받아 툴을 실행하고 JSON 문자열을 반환합니다.
    -> Responses API 의 function_call_output 의 output 에 그대로 넣으면 됩니다. 절대 예외를 던지지 않습니다.
    '''
    fn = TOOL_FUNCTIONS.get(name)
    if fn is None:
        result = error("UNKNOWN_TOOL", f"등록되지 않은 도구입니다: {name}. 사용 가능: {list(TOOL_FUNCTIONS)}")
    else:
        try:
            kwargs = json.loads(arguments) if isinstance(arguments, str) and arguments.strip() else (arguments or {})
            if not isinstance(kwargs, dict):
                raise TypeError("인자는 JSON 객체여야 합니다")
            inspect.signature(fn).bind(**kwargs)    # 없는 인자 / 빠진 인자를 미리 검사
            result = fn(**kwargs)
        except (json.JSONDecodeError, TypeError) as e:
            result = error("BAD_ARGUMENTS", f"인자를 해석할 수 없습니다: {e}")
    return json.dumps(result, ensure_ascii=False, default=_json_default)
