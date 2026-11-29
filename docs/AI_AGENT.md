<h1><wbr>Open AI agent 개발

# 0. 핵심 구현 기능 요약

<aside>

1. 사용자 의도 파악
   - 사용자의 자연어 입력을 분석 → 비슷한 곡. 곡 분석. 정보 질문 등
2. 사용자 자연어 입력 → 목표 프로필 JSON 변환
   - 현재 감정, 상황, 목표 분위기, 오디오 피처 및 음악 선호 조건 분석
   - 시작·종료 에너지 및 밝기에 따른 분위기 변화 분석은 기본 기능 구현 완료 후 확장 기능으로 검토
3. Custom tool 함수 정의
   - 어떤 파라미터를 입력 받고, 어떻게 반환할 것인지
     - 플레이리스트 추천 함수
     - 비슷한 곡 찾기
     - 곡 분석
4. 툴 결과와 문서 근거로 추천 이유 설명 (수치는 툴 결과만 사용)
5. 파일 서치 / 웹 서치

</aside>

---

# 1. Open AI 사용자 의도 분석

- GPT가 사용자가 입력한 자연어를 분석하여 음악 특성으로 변환
- Open AI가 직접 음악을 선정하는 것이 아닌 어떤 음악이 필요한지 판단하고 실제 음악 선정은 구현한 추천 엔진에게 맡김.

## 1-1. 사용자 의도 유형 정의 [미확정]

- 의도 유형 메소드 네임은 임의적으로 정의해둔 것으로 변경 가능
- 사용자 입력에 따라 어떤 기능을 실행할지 판단할 수 있도록 유형 정의

| **의도 유형**       | **설명**      |             |
| ------------------------- | ------------------- | ----------- |
| `recommend_playlist`   | 플레이리스트 추천   | Custom Tool |
| `find_similar_tracks`  | 비슷한 곡 찾기      | Custom Tool |
| `classify_track`        | 음악 특성 분석      | Custom Tool |
| `search_info`           | 음악 관련 정보 검색 | Web Search  |
| `unknown`               | 미정의              |             |

## 1-2. 자연어에서 추출해야 하는 정보

※ 아래  분석 항목 및 핵심 분석 원칙을 기반으로 프롬프트를 작성할 것

### **핵심 분석 원칙**

- 현재 감정과 원하는 음악 분위기를 구분
- 사용자가 우울하다고 해서 반드시 슬픈 음악을 원하는 것은 아님
- 명시적인 음악 선호 조건을 우선
- 사용자가 언급하지 않은 조건을 임의로 확정하지 않음.

| **분석 항목** | **설명**              | **예시**     | **구현 방향** |
| ------------------- | --------------------------- | ------------------ | ------------------- |
| 현재 감정           | 사용자의 현재 감정 상태     | 우울함, 피곤함     |                     |
| 현재 상황           | 음악을 듣는 현재 상황       | 퇴근길, 공부, 운동 |                     |
| 목표 분위기         | 사용자가 원하는 음악 분위기 | 잔잔함, 밝음       |                     |
| 음악적 특성         | 오디오 피처 관련 선호       | 느린 템포, 연주곡  |                     |
| 장르                | 선호하거나 제외할 장르      | 팝, 재즈           |                     |
| 선호 아티스트       | 특정 아티스트 요청          | 특정 가수          |                     |
| 추천곡 수           | 플레이리스트 추천곡 개수    | 10곡               |                     |
| 제외 조건           | 제외할 조건                 | Explicit 곡 제외   |                     |

**구현 방향**

- OpenAI API를 활용하여 사용자의 자연어를 분석하고 지정된 JSON 형식으로 반환받는다.
- 분석 결과 중 추천에 필요한 정보를 Custom Tool을 통해 추천 엔진에 전달.
  - 추천 엔진에서 지원하는 분석 항목 및 전달 규격 협의 후 확정하기

## 1-3 오디오 피처 정의

- `feature_levels.json` 파일을 이용하여 8개의 피처를 자연어 분석 기준, 허용값을 정의
- 오디오 피처의 단계 별 허용값을 정의.
  - very_low, low, mid, high, very_high
- 각 피처는 데이터 분포를 기반으로 5단계로 구분되어 있음.
- GPT는 실제 수치를 직접 생성하지 않고 사용자의 자연어 입력에 적합한 단계값을 반환.
- 단계값에 해당하는 실제 수치는 `feature_levels.json`을 기반으로 함.

| **오디오 피처**      | **의미**                                                             |
| -------------------------- | -------------------------------------------------------------------------- |
| **danceability**     | 춤추기 좋은 정도. 박자가 일정한지, 리듬과 비트가 뚜렷한지                  |
| **energy**           | 강렬하고 활동적인 느낌. 빠르기, 소리 크기, 소음감 반영                     |
| **valence**          | 곡의 밝기. 긍정적·행복한 느낌인지 슬프고 어두운 느낌인지                  |
| **acousticness**     | 어쿠스틱 악기(통기타, 피아노 등)로 연주했을 가능성                         |
| **instrumentalness** | 보컬이 없을 가능성. 0.5를 넘으면 연주곡일 가능성이 높음                    |
| **speechiness**      | 곡에 말소리가 포함된 정도. 0.33~0.66은 랩, 0.66 넘으면 거의 말만 있는 녹음 |
| **tempo**            | 빠르기. 1분당 박자 수(BPM)                                                 |
| **loudness**         | 곡의 전체적인 평균 음량(dB). 0에 가까울수록 크고 음수가 클수록 조용함      |

| **허용값**    | **의미**     |
| ------------------- | ------------------ |
| **very_low**  | 매우 낮음          |
| **low**       | 낮음               |
| **mid**       | 보통               |
| **high**      | 높음               |
| **very_high** | 매우 높음          |
| **null**      | 사용자 미지정 조건 |

| **오디오 피처**      | very_low                | low                | mid  | high               | very_high               |
| -------------------------- | ----------------------- | ------------------ | ---- | ------------------ | ----------------------- |
| **danceability**     | 매우 낮은 춤 적합도     | 낮은 춤 적합도     | 보통 | 춤추기 좋음        | 매우 춤추기 좋음        |
| **energy**           | 매우 고요함             | 잔잔함             | 보통 | 강렬함             | 매우 강렬함             |
| **valence**          | 매우 어두움             | 어두움             | 보통 | 밝음               | 매우 밝음               |
| **acousticness**     | 매우 낮은 어쿠스틱 특성 | 낮은 어쿠스틱 특성 | 보통 | 높은 어쿠스틱 특성 | 매우 높은 어쿠스틱 특성 |
| **instrumentalness** | 매우 낮은 연주곡 특성   | 낮은 연주곡 특성   | 보통 | 높은 연주곡 특성   | 매우 높은 연주곡 특성   |
| **speechiness**      | 매우 적은 말소리        | 적은 말소리        | 보통 | 많은 말소리        | 매우 많은 말소리        |
| **tempo**            | 매우 느린 템포          | 느림               | 보통 | 빠름               | 매우 빠른 템포          |
| **loudness**         | 매우 조용함             | 조용함             | 보통 | 큼                 | 매우 큼                 |

- 예시) 사용자가 GPT에게 느리고 잔잔하지만 밝은 분위기의 가사 없는 음악을 듣고 싶다라고 요청한다면 아래와 같이 분석할 수 있음.

  ```json
  {
  		"danceability": null,
  		"energy": "low",
  		"valence": "high",
  		"acousticness": null,
  		"instrumentalness": "very_high",
  		"speechiness": null,
  		"tempo": "low",
  		"loudness": null
  	}
  ```

## 1-4. **상황 참고 프로필 활용**

- `situation_profiles.json`  파일 바탕으로 목표 음악 특성 설정하기 위한 참고 데이터로 활용
- 사용자 입력에서 GPT가 현재 상황을 추출하고, 해당 상황에 적용할 수 있는 참고 프로필이 존재하는지 판단
- 현재 지원하는 상황 참고 프로필은 총 4개 : sleep, study, party, chill
- 상황 참고 프로필보다 사용자가 명시한 음악 선호 조건을 우선시

| **상황 참고 프로필** | **설명**                    |
| -------------------------- | --------------------------------- |
| `sleep`                  | 수면, 취침                        |
| `study`                  | 공부, 집중                        |
| `party`                  | 파티, 모임                        |
| `chill`                  | 휴식, 여유                        |
| `null`                   | 적용 가능한 상황 참고 프로필 없음 |

## 1-5. **군집 정보 활용**

- `cluster_names.json` 파일을 통해 추천된 음악의 분위기를 해석하고 추천 이유를 설명하기 위한 참고 자료로 활용
- 추천 엔진에서 반환한 군집 정보를 GPT가 이해하고 설명할 수 있도록 활용

# 2. 목표 프로필 JSON 명세 [미확정]

> 본 내용은 사용자 의도 분석 결과에 대한 데이터 규격이며, 개발 과정 및 타 파트와의 협의에 따라 변경될 수 있음.

- OpenAI API를 통해 사용자의 자연어 입력을 분석하고, 분석 결과를 정형화된 JSON 형태로 반환받음
- 사용자 의도 분석에서 정의한 분석 항목을 기반으로 필드명, 자료형 및 허용값을 정의
- 분석 결과 중 추천에 필요한 정보를 추출하여 Custom Tool을 통해 추천 엔진에 전달

## 2-1. 사용자 의도 분석 입출력 명세

### 1) 기능 정의

| 항목      | 내용                                 |
| --------- | ------------------------------------ |
| 기능명    | 사용자 의도 분석 및 목표 프로필 생성 |
| 함수명    | `analyze_intent()`                 |
| 구현 파일 | `agent/intent_analyzer.py`         |
| 입력 형식 | String                               |
| 출력 형식 | JSON Object                          |
| 명세 상태 | 초안                                 |

### 2) Request

| 필드명         | 자료형 | 필수 여부 | 설명                        |
| -------------- | ------ | --------- | --------------------------- |
| `user_input` | string | Y         | 사용자가 입력한 자연어 문장 |

**입력 예시**

```
공부할 때 듣기 좋은 잔잔한 가사 없는 음악 10곡 추천해 줘.
```

### 3) Response

- **반환 JSON 예시**

  ```json
  {
      "intent": "recommend_playlist",
      "current_emotion": null,
      "situation": "공부",
      "reference_situation": "study",
      "target_mood": "잔잔한 분위기",
      "audio_features": {
          "danceability": null,
          "energy": "low",
          "valence": null,
          "acousticness": null,
          "instrumentalness": "very_high",
          "speechiness": null,
          "tempo": null,
          "loudness": null
      },
      "preferred_genres": [],
      "excluded_genres": [],
      "preferred_artists": [],
      "track_count": 10,
      "exclude_explicit": null
  }
  ```

### **4) Response 필드 상세 정의**

**① 사용자 의도 및 상황 정보**

| **필드명**        | **자료형** | **설명**                                   |
| ----------------------- | ---------------- | ------------------------------------------------ |
| `intent`              | string           | 사용자 의도 유형                                 |
| `current_emotion`     | string           | 사용자의 현재 감정                               |
| `situation`           | string           | 사용자의 현재 상황                               |
| `reference_situation` | string           | 상황 참고 프로필 ( `situation_profiles.json` ) |
| `target_mood`         | string           | 사용자가 원하는 음악 분위기                      |

**② 음악적 특성 정보**

| **필드명**        | **자료형** | **설명**          |
| ----------------------- | ---------------- | ----------------------- |
| └ `danceability`     | string           | 춤추기 좋은 정도        |
| └ `energy`           | string           | 에너지 및 강렬함        |
| └ `valence`          | string           | 음악의 밝기 및 긍정성   |
| └ `acousticness`     | string           | 어쿠스틱 특성           |
| └ `instrumentalness` | string           | 보컬이 없는 음악적 특성 |
| └ `speechiness`      | string           | 말하는 음성의 비중      |
| └ `tempo`            | string           | 음악의 빠르기           |
| └ `loudness`         | string           | 음악의 음량             |

**③ 추천 조건 정보**

| **필드명**      | **자료형** | **설명**             |
| --------------------- | ---------------- | -------------------------- |
| `preferred_genres`  | array            | 선호 장르 목록             |
| `excluded_genres`   | array            | 제외 장르 목록             |
| `preferred_artists` | array            | 선호 아티스트 목록         |
| `track_count`       | integer / null   | 추천받을 음악의 개수       |
| `exclude_explicit`  | boolean / null   | Explicit 표시 곡 제외 여부 |

## **추가 2-2. Custom Tool 입력 JSON 명세 [미확정]**

### 추천 엔진 연동 설계

- C파트는 사용자 의도를 분석하고 추천 목표 프로필을 생성할 예정
- B파트는 전달받은 프로필을 기반으로 실제 음악을 선정
- 오디오 피처 수치 변환은 A파트의 level_to_value() 함수를 활용
- GPT가 임의로 음악 정보나 오디오 피처 수치를 생성하지 않음

### 추천 엔진 호출 함수

| 함수명                    | 역할                                |
| ------------------------- | ----------------------------------- |
| `make_playlist()`       | 감정 및 상황 기반 플레이리스트 추천 |
| `find_similar_tracks()` | 특정 곡과 유사한 음악 추천          |
| `classify_track()`      | 특정 곡의 음악적 특성 및 군집 분석  |

※ classify_track()은 선택 기능으로 팀원들과 협의 후 구현 여부를 결정한다.

### 연동 원칙

- C파트에서 함수 및 입출력 규격을 먼저 설계한다.
- B파트와 규격을 공유하고 협의 후 실제 추천 엔진을 연결한다.
- 임시 추천 엔진 및 더미 데이터는 사용하지 않는다.
- 실제 추천 결과를 기반으로 추천 이유를 생성한다.

### 추천 엔진 함수 호출 규격 [초안]

#### 1) 플레이리스트 추천

```python
playlist = make_playlist(
    profile=profile,   # 추천 목표 프로필
    liked=liked,       # 좋아요 곡 ID
    disliked=disliked  # 싫어요 곡 ID
)
```

#### 2) 유사 음악 추천

```python
playlist = find_similar_tracks(
    track_name=track_name,  # 기준 곡 제목
    artist=artist,         # 기준 아티스트
    profile=profile,       # 추천 목표 프로필
    liked=liked,           # 좋아요 곡 ID
    disliked=disliked      # 싫어요 곡 ID
)
```

#### 3) 음악 특성 분석 (선택 기능)

```python
result = classify_track(
    track_name=track_name,  # 분석할 곡 제목
    artist=artist          # 아티스트
)
```

### 추천 목표 프로필 구조 [초안]

```python
from dataclasses import dataclass, field


@dataclass
class RecommendationProfile:
    situation: str | None
    situation_text: str
    start_energy: float
    end_energy: float
    start_valence: float
    end_valence: float
    length: int
    prefs: dict[str, float] = field(default_factory=dict)
    mood_clusters: list[int] = field(default_factory=list)
    genres: list[str] = field(default_factory=list)
    excluded_genres: list[str] = field(default_factory=list)
    preferred_artists: list[str] = field(default_factory=list)
    exclude_explicit: bool | None = None
```

- energy와 valence는 시작값과 종료값을 구분한다.
- 분위기 변화 요청이 없다면 시작값과 종료값을 동일하게 설정한다.
- 나머지 오디오 피처는 prefs에 저장한다.
- 추천곡 수(length)는 5~40곡으로 제한한다.
- 프로필 클래스의 구현 위치는 B파트와 협의 후 결정한다.

### 추천 엔진 반환값 구조 [초안]

```python
import pandas as pd
from dataclasses import dataclass


@dataclass
class Playlist:
    tracks: pd.DataFrame
    profile: RecommendationProfile
    n_candidates: int
    n_replaced: int = 0
```

| 필드명       | 설명                         |
| ------------ | ---------------------------- |
| tracks       | 추천된 음악 목록             |
| profile      | 추천에 사용한 목표 프로필    |
| n_candidates | 추천 후보곡 수               |
| n_replaced   | 재생 불가능하여 교체된 곡 수 |

- make_playlist()와 find_similar_tracks()는 Playlist 객체를 반환한다.
- Playlist 클래스는 B파트에서 구현한다.
- C파트는 추천 결과를 기반으로 추천 이유를 생성한다.
- D파트는 추천 결과를 화면에 표시한다.

### 추천 음악 목록 필드 정의 [초안]

Playlist.tracks는 pandas DataFrame 형태이며 다음 필드를 포함한다.

| 필드명         | 설명                              |
| -------------- | --------------------------------- |
| position       | 플레이리스트 내 순서 (1부터 시작) |
| track_id       | 음악 고유 ID                      |
| track_name     | 곡 제목                           |
| artists        | 전체 아티스트                     |
| primary_artist | 대표 아티스트                     |
| mood_name      | 음악 분위기 군집 이름             |
| energy         | 실제 에너지 수치                  |
| valence        | 실제 밝기 수치                    |
| target_energy  | 목표 에너지 수치                  |
| target_valence | 목표 밝기 수치                    |
| why            | 개별 음악 추천 이유               |
| pinned         | 곡 고정 여부                      |

- D파트의 화면 출력에 필요한 필드를 포함한다.
- 실제 음악 정보와 수치는 추천 엔진에서 반환한다.
- C파트는 반환된 데이터를 기반으로 전체 플레이리스트 추천 이유를 설명한다.

## 2-3. 프론트엔드 연동 명세 [초안]

### AI Agent 호출 함수

- 구현 파일: `agent/service.py`
- 함수명: `run_agent()`

```python
turn, ctx = run_agent(
    text=text,
    response_id=response_id,
    length=length,
    profile=profile,
    liked=liked,
    disliked=disliked
)
```

### 입력값 정의

| 필드명      | 자료형                          | 설명              |
| ----------- | ------------------------------- | ----------------- |
| text        | str                             | 사용자 입력 문장  |
| response_id | str 또는 None                   | 이전 대화 응답 ID |
| length      | int                             | 기본 추천곡 수    |
| profile     | RecommendationProfile 또는 None | 현재 추천 프로필  |
| liked       | set[str]                        | 좋아요 곡 ID 목록 |
| disliked    | set[str]                        | 싫어요 곡 ID 목록 |

### AI Agent 반환값 구조

```python
@dataclass
class AgentTurn:
    text: str
    response_id: str | None
    artifacts: dict
    tool_calls: list[str]


@dataclass
class AgentContext:
    profile: RecommendationProfile | None
    liked: set[str]
    disliked: set[str]
```

- AgentTurn: 사용자에게 전달할 응답 및 추천 결과
- AgentContext: 현재 추천 프로필 및 사용자 선호 상태
- 플레이리스트 생성 시 artifacts["playlist"]에 추천 결과를 저장한다.
- 일반 대화에서는 기존 플레이리스트를 유지한다.
- response_id를 활용하여 후속 대화의 맥락을 유지한다.
- API 또는 추천 엔진 사용이 불가능한 경우 임의의 추천 결과를 생성하지 않는다.

# 3. 추가 AI Agent 구현 파일 구성

| 파일명             | 담당 기능                                  |
| ------------------ | ------------------------------------------ |
| config.py          | OpenAI API 설정                            |
| schemas.py         | 데이터 스키마 정의                         |
| prompts.py         | 프롬프트 관리                              |
| intent_analyzer.py | 사용자 의도 분석                           |
| profile_builder.py | 추천 목표 프로필 생성 및 수치 변환         |
| tools.py           | Custom Tool 정의 및 실행                   |
| search.py          | Web Search                                 |
| service.py         | AI Agent 전체 기능 연결 및 프론트엔드 연동 |

# 4. 연동 및 테스트 계획

## 4-1. 단계별 개발 계획

| 단계 | 작업 내용                          | 진행 상태      |
| ---- | ---------------------------------- | -------------- |
| 1    | B/D파트 연동 규격 설계 및 문서화   | 완료           |
| 2    | 추천 목표 프로필 생성              | 기본 구현 완료 |
| 3    | Custom Tool 및 Function Calling    | 기본 구현 완료 |
| 4    | Web Search 구현                    | 진행 예정      |
| 5    | Git Commit / Push / PR (중간 공유) | 진행 예정      |
| 6    | 추천 이유 생성                     | 진행 예정      |
| 7    | Agent 서비스 통합                  | 진행 예정      |
| 8    | 자체 테스트                        | 진행 예정      |
| 9    | 실제 API 및 A/B/D파트 연동 테스트  | 진행 예정      |
|      |                                    |                |

## 4-2. 팀별 연동 계획

- A파트: 모델 학습 및 오디오 피처 수치 변환 검증
- B파트: 추천 엔진 입출력 규격 확정 및 실제 추천 기능 연동
- C파트: API Key, 모델, 스키마, 프롬프트 및 Agent 기능 통합
- D파트: AI Agent 호출 및 반환 규격 확정, 프론트엔드 연동

## 4-3. 테스트 계획

- Python 문법 및 import 검사
- 개별 함수 동작 검증
- 실제 모델 데이터 기반 추천 프로필 검증
- Custom Tool 및 Function Calling 동작 검증
- Web Search 및 출처 반환 검증
- 실제 추천 결과 기반 추천 이유 생성 검증
- 후속 대화 및 사용자 피드백 처리 검증
- 예외 처리 및 API 사용 불가 상황 검증
- 프론트엔드 통합 테스트

## 4-4. 코드 공유 및 통합 계획

- 추천 엔진 구현 전까지 C파트 독립 구현 진행
- Web Search 기본 구현 완료 후 중간 Draft PR 생성
- 팀별 협의 사항 공유 및 피드백 반영
- 실제 API 및 추천 엔진 연동 테스트 진행
- 전체 기능 검증 후 최종 PR 업데이트
- 팀원 코드 리뷰 및 Merge 진행

# 5. 구현 진행 현황

### 5-1. 추천 목표 프로필 생성

- 구현 파일: `agent/profile_builder.py`
- 구현 상태: 기본 구현 완료 (문법 및 import 검사 통과, 실제 모델 데이터 기반 테스트 예정)

| 함수명                   | 역할                                   |
| ------------------------ | -------------------------------------- |
| convert_audio_features() | 오디오 피처 단계값을 실제 수치로 변환  |
| load_situation_profile() | 상황별 오디오 피처 중앙값 불러오기     |
| merge_audio_features()   | 상황 참고 수치와 사용자 선호 조건 결합 |
| build_profile()          | 최종 추천 목표 프로필 생성             |

- A파트의 level_to_value() 함수 재사용
- 사용자 선호 조건을 상황 참고 수치보다 우선 적용
- energy와 valence 미지정 시 데이터 기반 mid 값 적용
- 추천곡 수 5~40곡 제한
- 문법 검사 및 import 검사 통과
- 실제 모델 데이터 기반 테스트는 추후 진행
- 분위기 변화 및 후속 대화 프로필 수정은 스키마 협의 후 보완

#### 협의 사항

- B파트

  - RecommendationProfile 구조 및 공통 클래스 위치 확정
  - prefs, mood_clusters 처리 방식
  - 장르, 아티스트, Explicit 제외 조건 지원 여부
  - 미지정 피처의 기본값 처리 방식
- C파트

  - IntentAnalysis 스키마 최종 확정
  - 시작·종료 energy, valence 필드 추가
  - 유사 음악 추천을 위한 기준 곡 정보 필드 추가
  - 후속 대화에 따른 기존 프로필 수정 방식
- D파트

  - RecommendationProfile 호환성 확인
  - describe() 메서드 구현 및 프로필 표시 방식
  - 사용자 피드백 및 기존 프로필 전달 방식

#### 추후 보완 및 검증

- 플레이리스트 분위기 변화 기능
- 후속 대화 기반 프로필 수정
- 목표 분위기에 따른 군집 번호 설정
- describe() 메서드 구현
- A파트 실제 모델 데이터를 활용한 기능 검증
- B/D파트 연동 테스트

### 5-2. Custom Tool 및 Function Calling

- 구현 파일: `agent/tools.py`
- 구현 상태: 기본 구현 완료 (문법 및 import 검사 통과, 실제 연동 테스트 예정)

#### 구현 내용

| 함수명 및 변수명      | 역할                                      |
| --------------------- | ----------------------------------------- |
| RECOMMENDATION_TOOLS  | OpenAI Function Calling 도구 정의         |
| recommend_playlist()  | B파트 플레이리스트 추천 함수 호출         |
| find_similar_tracks() | B파트 유사 음악 추천 함수 호출            |
| execute_tool()        | Tool 이름에 따른 함수 실행 및 입력값 검증 |
| serialize_playlist()  | 추천 결과를 GPT 전달용 JSON으로 변환      |
| process_tool_calls()  | Function Call 실행 및 결과 분리           |

- OpenAI Responses API 기반 Custom Tool 정의
- 추천 목표 프로필 및 사용자 피드백 정보 전달
- 지연 import를 활용한 추천 엔진 연결
- 기준 곡 제목 및 아티스트 입력값 검증
- 실제 추천 결과와 GPT 전달용 JSON 데이터 분리
- call_id 기반 Function Calling 결과 반환
- 실행한 Tool 이름 기록
- 문법 및 import 검사 통과

#### 협의 사항

- B파트

  - recommendation/engine.py 파일 경로 확정
  - make_playlist(), find_similar_tracks() 함수 입출력 규격 확정
  - Playlist 반환 객체 및 DataFrame 필드 확정
  - 기준 곡이 데이터셋에 존재하지 않을 경우 처리 방식
  - 동일한 제목의 곡이 여러 개 존재할 경우 처리 방식
  - 아티스트 미지정 시 검색 방식
  - 기준 곡의 특성과 사용자 선호 조건 간 우선순위
- C파트

  - 사용자 의도 분석 결과와 Custom Tool 연결 방식
  - 기준 곡 제목 및 아티스트 정보 추출 방식
  - classify_track() 기능 추가 여부
  - Function Calling 실행 및 예외 처리 방식
- D파트

  - artifacts["playlist"]를 통한 실제 추천 결과 전달
  - tool_calls를 활용한 실행 도구 표시
  - 추천 실패 및 오류 메시지 표시 방식

#### 추후 보완 및 검증

- 실제 OpenAI API Function Calling 테스트
- B파트 추천 엔진 연동 테스트
- 추천 결과 JSON 변환 검증
- 중복 및 다중 Tool 호출 제어
- 추천 실패 및 기준 곡 검색 실패 예외 처리
- service.py에서 Tool 실행 결과를 GPT에 재전달
- D파트 플레이리스트 출력 연동 테스트

# 작업 기록

| **작업일자** | **담당자** | **기록**                                                                                                                                                                                                                                                             |
| ------------------ | ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 11.29              | 정은지           | • OpenAI API 환경 설정 및 연동<br />• 테스트A파트 산출물 분석 및 OpenAI Agent 설계<br />• 사용자 의도 분석 기준 정의 및 프롬프트 구현·테스트 (초안)<br />• 목표 프로필 JSON 입출력 명세 작성<br />• Pydantic 기반 데이터 스키마 정의 (진행 중)                       |
| 11.29              | 박석진           | • A파트 산출물 및 D파트 연동 요구사항 분석<br />• B파트 추천 엔진 입출력 규격 설계• D파트 AI Agent 연동 규격 설계<br />• 추천 목표 프로필 클래스 구현<br />• 오디오 피처 수치 변환 및 상황 참고 프로필 결합<br />• profile_builder.py 구현 및 문법·import 검사 완료 |
| 11.30              | 박석진           | • Custom Tool 정의 및 추천 엔진 호출 로직 구현• Function Calling 응답 처리 및 추천 결과 JSON 변환 구현<br />• tools.py 문법 및 import 검사 완료                                                                                                                         |
