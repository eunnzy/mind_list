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
4. 실제 추천 결과 기반 개인화된 추천 이유 생성
   - 사용자 감정, 상황 및 추천곡의 실제 오디오 피처 활용
   - 전체 플레이리스트 및 개별 곡 추천 이유 생성
   - 추천곡 추가, 삭제 및 순서 변경 금지
5. Web Search / File Search
   - Web Search는 음악 정보 검색 전용으로 활용
   - 실제 추천곡 선정은 내부 추천 엔진에서만 수행
   - File Search는 구현 여부 및 활용 범위 협의 중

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
- 구현 상태: 연동 규격 설계 단계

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
- 일반 대화에서는 기존 플레이리스트를 유지한다.
- response_id를 활용하여 후속 대화의 맥락을 유지한다.
- API 또는 추천 엔진 사용이 불가능한 경우 임의의 추천 결과를 생성하지 않는다.
- 추천 결과의 프론트엔드 전달 형식은 B/D파트와 협의 후 확정한다.
- 사용자 피드백 및 기존 프로필 수정 기능은 추천 엔진 지원 범위에 따라 구현한다.

# 3. AI Agent 구현 파일 구성

| 파일명              | 담당 기능                                              |
| ------------------- | ------------------------------------------------------ |
| config.py           | OpenAI API 설정                                        |
| schemas.py          | 데이터 스키마 정의                                     |
| prompts.py          | 프롬프트 관리                                          |
| intent_analyzer.py  | 사용자 의도 분석                                       |
| profile_builder.py  | 추천 엔진 연동용 목표 프로필 생성                      |
| tools.py            | Custom Tool 정의 및 추천 엔진 호출                     |
| reason_generator.py | 실제 추천 결과 기반 개인화된 추천 이유 생성            |
| search.py           | 음악 정보 Web Search 및 출처 추출                      |
| file_search.py      | File Search (구현 여부 협의 중)                        |
| service.py          | AI Agent 전체 기능 통합 및 프론트엔드 연동 (구현 예정) |

# 4. 연동 및 테스트 계획

## 4-1. 단계별 개발 계획

| 단계 | 작업 내용                                        | 진행 상태              |
| ---- | ------------------------------------------------ | ---------------------- |
| 1    | OpenAI API 환경 설정 및 연결                     | 완료                   |
| 2    | 사용자 의도 분석 및 데이터 스키마                | 기본 구현 완료         |
| 3    | B/D파트 연동 규격 설계 및 문서화                 | 협의 중                |
| 4    | 추천 목표 프로필 생성                            | 기본 구현 완료         |
| 5    | Custom Tool 및 Function Calling 처리             | 기본 구현 완료         |
| 6    | Web Search 구현 및 음악 정보 검색 전용 역할 분리 | 구현 및 기본 검사 완료 |
| 7    | Git Commit / Push / PR (중간 공유)               | 진행 중                |
| 8    | 실제 추천 엔진 연동 테스트                       | 진행 예정              |
| 9    | File Search 구현                                 | 구현 여부 협의 중      |
| 10   | 실제 추천 결과 기반 추천 이유 생성               | 구현 및 기본 검사 완료 |
| 11   | Agent 서비스 통합                                | 진행 예정              |
| 12   | A/B/D파트 연동 및 전체 테스트                    | 진행 예정              |

## 4-2. 팀별 연동 계획

- A파트: 학습 모델 및 오디오 피처 데이터 제공
- B파트: 목표 수치 변환, 추천 엔진 및 음악 분석 기능 제공
- C파트: 사용자 의도 분석, 추천 목표 프로필 생성, Custom Tool, 개인화된 추천 이유 생성, 음악 정보 Web Search 및 Agent 기능 통합
- D파트: 사용자 인터페이스 구현 및 AI Agent 연동
- File Search는 팀 내 협의 후 구현 여부 및 활용 범위를 결정한다.

## 4-3. 테스트 계획

- Python 문법 및 import 검사
- 사용자 의도 분석 및 데이터 스키마 검증
- 추천 목표 프로필 생성 검증
- 실제 모델 데이터 기반 추천 엔진 연동 테스트
- Custom Tool 및 Function Calling 동작 검증
- 실제 추천 결과 기반 추천 이유 생성 검증
- 전체 및 개별 곡 추천 이유 반환 형식 검증
- 추천곡 ID, 개수 및 순서 일치 여부 검증
- 빈 추천 결과 처리 및 불필요한 API 호출 방지 검증
- Web Search 음악 정보 검색 및 출처 반환 검증
- Web Search를 통한 임의 음악 추천 방지 검증
- 후속 대화 및 사용자 피드백 처리 검증
- 예외 처리 및 API 사용 불가 상황 검증
- 프론트엔드 통합 테스트
- File Search는 구현 결정 후 테스트 계획을 확정한다.

## 4-4. 코드 공유 및 통합 계획

- 기능별 구현 및 개별 테스트 진행
- Git Commit 및 Push를 통한 중간 작업 공유
- 팀별 연동 규격 협의 및 피드백 반영
- 실제 API 및 추천 엔진 연동 테스트
- 전체 기능 검증 후 PR 업데이트
- 팀원 코드 리뷰 및 Merge 진행

# 5. 구현 진행 현황

### 5-1. 추천 목표 프로필 생성

- 구현 파일: `agent/profile_builder.py`
- 구현 상태: 기본 구현 완료
- 테스트 상태: 문법 및 import 검사 통과

#### 구현 내용

| 함수명 및 클래스명     | 역할                                            |
| ---------------------- | ----------------------------------------------- |
| RecommendationProfile  | 추천 목표 프로필 정의                           |
| extract_audio_levels() | 지정된 오디오 피처 단계 추출                    |
| build_profile()        | 사용자 의도 분석 결과를 추천 목표 프로필로 변환 |

#### 추천 목표 프로필 구조

```python
@dataclass
class RecommendationProfile:
    levels: dict[str, str]
    length: int

    current_emotion: str | None = None
    target_mood: str | None = None
    situation: str | None = None
    reference_situation: str | None = None

    preferred_genres: list[str] = field(default_factory=list)
    excluded_genres: list[str] = field(default_factory=list)
    preferred_artists: list[str] = field(default_factory=list)

    allow_explicit: bool = True
    flow: str = "keep"
    by: str = "energy"
```

#### 주요 처리 방식

- 사용자 의도 분석 결과에서 지정된 오디오 피처 단계값만 추출한다.
- 미지정 피처(null)는 levels에서 제외한다.
- 실제 오디오 피처 수치 변환은 B파트 추천 엔진에서 수행한다.
- 미지정 피처는 B파트에서 데이터 중앙값을 활용하여 처리한다.
- 추천곡 수 기본값은 15곡이며, 5~40곡으로 제한한다.
- Explicit 제외 요청을 allow_explicit 옵션으로 변환한다.
- 사용자 감정, 상황 및 음악 선호 정보는 프로필에 저장한다.
- flow와 by의 기본값은 각각 keep, energy로 설정한다.
- 실제 추천 엔진 연동 테스트는 추후 진행한다.

### 5-2. Custom Tool 및 Function Calling

- 구현 파일: `agent/tools.py`
- 구현 상태: 기본 구현 완료
- 테스트 상태: 문법, import 및 Tool 등록 검사 통과

#### 구현 내용

| 함수명 및 변수명          | 역할                              |
| ------------------------- | --------------------------------- |
| RECOMMENDATION_TOOLS      | OpenAI Function Calling 도구 정의 |
| recommend_playlist()      | B파트 플레이리스트 추천 함수 호출 |
| find_similar_tracks()     | B파트 유사 음악 추천 함수 호출    |
| analyze_track()           | B파트 개별 음악 분석 함수 호출    |
| extract_track_arguments() | 곡 제목 및 아티스트 입력값 검증   |
| execute_tool()            | Tool 이름에 따른 함수 실행        |
| serialize_result()        | 추천 및 분석 결과 JSON 변환       |
| process_tool_calls()      | Function Call 실행 및 결과 분리   |

#### Custom Tool 구성

| Tool 이름           | 입력값              | 역할                                    |
| ------------------- | ------------------- | --------------------------------------- |
| recommend_playlist  | 별도 Tool 인자 없음 | 추천 목표 프로필 기반 플레이리스트 추천 |
| find_similar_tracks | track_name, artist  | 기준 곡과 유사한 음악 추천              |
| analyze_track       | track_name, artist  | 개별 음악 특성 분석                     |

※ 개별 음악 분석 기능의 최종 서비스 제공 여부는 팀 내 협의 후 결정한다.

#### 추천 엔진 연동

1. 플레이리스트 추천

```python
from recommendation.playlist import recommend_playlist

result = recommend_playlist(
    levels=profile.levels,
    n=profile.length,
    flow=profile.flow,
    by=profile.by,
    allow_explicit=profile.allow_explicit
)
```

2. 유사 음악 추천

```python
from recommendation.tools import find_similar_tracks

result = find_similar_tracks(
    track_name=track_name,
    artist=artist,
    n=profile.length
)
```

3. 개별 음악 분석

```python
from recommendation.tools import analyze_track

result = analyze_track(
    track_name=track_name,
    artist=artist
)
```

#### Function Calling 처리

- OpenAI Responses API 기반 Custom Tool 정의
- strict 모드를 활용한 Tool 입력 규격 관리
- 지연 import를 활용한 추천 엔진 연결
- 기준 곡 제목 및 아티스트 입력값 검증
- 추천 및 분석 결과를 JSON 문자열로 변환
- 실제 추천 결과와 GPT 전달용 데이터 분리
- call_id 기반 Function Calling 결과 반환
- 실행한 Tool 이름 기록

```python
tool_outputs, artifacts, tool_calls = process_tool_calls(
    response=response,
    profile=profile
)
```

| 반환값       | 설명                                    |
| ------------ | --------------------------------------- |
| tool_outputs | GPT에 전달할 Function Calling 실행 결과 |
| artifacts    | 실제 추천 및 분석 결과                  |
| tool_calls   | 실행한 Tool 이름 목록                   |

#### artifacts 구성

| 키             | 저장 내용              |
| -------------- | ---------------------- |
| playlist       | 플레이리스트 추천 결과 |
| similar_tracks | 유사 음악 추천 결과    |
| track_analysis | 개별 음악 분석 결과    |

- 추천 엔진은 dict 형태로 결과를 반환한다.
- 프론트엔드 최종 전달 규격은 D파트와 협의 후 확정한다.
- 실제 추천 엔진 및 OpenAI Function Calling 연동 테스트는 추후 진행한다.

### 5-3. Web Search

- 구현 파일: `agent/search.py`
- 구현 상태: 음악 정보 검색 전용 기능 구현 완료
- 테스트 상태: 기존 Web Search API 검색 및 출처 반환 확인, 수정 코드 문법 및 import 검사 통과
- 수정된 프롬프트 기반 실제 API 테스트는 추후 진행

#### 구현 내용

| 함수명 및 변수명  | 역할                         |
| ----------------- | ---------------------------- |
| WEB_SEARCH_TOOL   | OpenAI Web Search 도구 정의  |
| WEB_SEARCH_PROMPT | 음악 정보 검색 전용 프롬프트 |
| extract_sources() | 검색 결과 출처 추출          |
| search_music()    | 음악 관련 외부 정보 검색     |

#### 호출 방식

```python
result = search_music(query)
```

#### 반환값 구조

| 필드명      | 설명                  |
| ----------- | --------------------- |
| text        | 음악 정보 검색 결과   |
| sources     | 출처 제목 및 URL 목록 |
| response_id | OpenAI 응답 ID        |

#### 주요 기능

- 음악 제목 및 아티스트 정보 검색
- 앨범 및 발매일 검색
- 장르 및 작사·작곡 정보 검색
- 음악 제작 배경 및 공식 소개 검색
- 동명곡 및 다른 버전 구분
- 검색 결과의 출처 제목 및 URL 추출
- 중복 출처 제거
- 검색 결과 및 OpenAI 응답 ID 반환

#### 활용 원칙

- 실제 음악 선정은 B파트 추천 엔진에서만 수행한다.
- Web Search는 음악 정보 검색 전용으로 활용한다.
- 추천 요청에서는 실제 추천곡 선정 이후 필요한 경우 해당 곡의 추가 정보를 검색한다.
- 음악 정보 질문은 Web Search를 단독으로 실행할 수 있다.
- Web Search를 통해 새로운 추천곡을 생성하지 않는다.
- 기존 추천곡을 추가, 삭제 또는 교체하지 않는다.
- 추천 조건 및 추천 점수를 변경하지 않는다.
- 개인화된 추천 이유를 생성하지 않는다.
- 검색 결과는 추천 결과와 별도로 관리한다.
- 확인된 음악 정보 및 출처만 제공한다.
- Agent 서비스 통합은 추후 진행한다.

### 5-4. File Search [구현 여부 협의 중]

- OpenAI File Search 기반 내부 문서 검색 기능 검토
- 검색 대상 문서 및 활용 목적은 팀 내 협의 후 결정
- 실제 서비스에서 필요한 활용 범위를 확인한 후 구현 여부 결정
- 실제 추천곡 선정은 B파트 추천 엔진에서 수행
- 현재 추천 엔진 및 추천 이유 생성 기능과는 별도로 검토

### 5-5. Agent 서비스 통합 [구현중]

- 구현 파일: `<span>agent/service.py</span>`

* 구현 상태: 기본 구현 완료
* 테스트 상태

  * 테스트 파일: `<span>tests/test_agent_service.py</span>`
  * 테스트 상태: Web Search 실제 API 연동 및 반환  데이터 검증 통과
  * 추천 엔진 및 기타 의도 유형 통합 테스트는 추후 예정

#### 주요 처리 흐름

1. 사용자 자연어 입력
2. 사용자 의도 분석
3. 추천 목표 프로필 생성
4. Custom Tool을 통한 B파트 추천 엔진 호출
5. A파트 데이터 및 학습된 ML 모델을 활용한 추천 처리
6. 실제 추천곡 선정
7. 실제 추천 결과 기반 개인화된 추천 이유 생성
8. 필요한 경우 선정된 음악의 추가 정보 Web Search
9. 프론트엔드에 최종 응답 및 추천 결과 전달


#### 구현 내용

| 함수명 및 클래스명 | 역할                                          |
| ------------------ | --------------------------------------------- |
| AgentTurn          | 프론트엔드에 전달할 AI 응답 및 실행 결과 정의 |
| AgentContext       | 현재 추천 프로필 및 사용자 선호 상태 정의     |
| run_agent()        | AI Agent 전체 실행 흐름 관리                  |

#### 호출 방식

```
turn, ctx = run_agent(
    text=text,
    response_id=response_id,
    length=length,
    profile=profile,
    liked=liked,
    disliked=disliked
)
```


#### 의도 유형별 처리 방식

| 의도 유형           | 처리 기능         | 추천 프로필 생성 | 실행 Tool           |
| ------------------- | ----------------- | ---------------- | ------------------- |
| recommend_playlist  | 플레이리스트 추천 | O                | recommend_playlist  |
| find_similar_tracks | 유사 음악 추천    | O                | find_similar_tracks |
| analyze_track       | 개별 음악 분석    | X                | analyze_track       |
| search_info         | 음악 정보 검색    | X                | web_search          |
| unknown             | 추가 입력 안내    | X                | -                   |

※ 개별 음악 분석 시 기존 추천 프로필이 없는 경우 Custom Tool 실행을 위한 임시 프로필을 생성한다.


### Tool 실행용 프로필 관리

| 변수명            | 역할                                           |
| ----------------- | ---------------------------------------------- |
| profile           | 사용자 상태로 저장하고 유지할 추천 목표 프로필 |
| execution_profile | 현재 Custom Tool 실행에 사용할 프로필          |

- process_tool_calls()는 추천 프로필을 필수 파라미터로 전달받는다.
- 기존 추천 프로필이 존재하는 경우 해당 프로필을 실행용 프로필로 사용한다.
- 기존 추천 프로필이 없는 경우 임시 실행용 프로필을 생성한다.
- 임시 실행용 프로필은 사용자 상태에 저장하지 않는다.



### 반환값 구조

**AgentTurn**

| 필드명      | 자료형        | 설명                                 |
| ----------- | ------------- | ------------------------------------ |
| text        | str           | 최종 응답 및 추천 이유               |
| response_id | str 또는 None | OpenAI 응답 ID                       |
| artifacts   | dict          | 추천 결과, 곡 분석 결과 및 검색 출처 |
| tool_calls  | list[str]     | 실행한 Tool 이름 목록                |


**AgentContext**

| 필드명   | 자료형                          | 설명                  |
| -------- | ------------------------------- | --------------------- |
| profile  | RecommendationProfile 또는 None | 현재 추천 목표 프로필 |
| liked    | set[str]                        | 좋아요 곡 정보        |
| disliked | set[str]                        | 싫어요 곡 정보        |



### 주요 처리 방식

- 사용자 입력값 검증 및 기존 사용자 상태 초기화
- analyze_intent()를 활용한 사용자 의도 분석
- 사용자 의도 유형에 따른 기능 분기
- 플레이리스트 및 유사 음악 추천 요청 시 build_profile()을 활용한 추천 목표 프로필 생성
- 사용자 의도 유형과 Custom Tool 이름을 동일하게 정의하여 별도의 이름 매핑 없이 Tool 지정
- tool_choice를 활용하여 사용자 의도에 해당하는 Custom Tool 호출 강제
- process_tool_calls()를 활용한 실제 추천 엔진 호출 및 실행 결과 처리
- previous_response_id를 활용한 Function Calling 응답과 Tool 실행 결과 연결
- FINAL_RESPONSE_PROMPT 기반 최종 응답 및 추천 이유 생성
- 음악 정보 검색 요청 시 search_music()을 통한 Web Search 단독 실행
- 의도가 불분명한 경우 추가 입력 안내 메시지 반환
- AgentTurn, AgentContext 객체를 생성하여 프론트엔드에 전달


#### 음악 추천 서비스 실행 구조

```text
D파트 사용자 입력
        ↓
C파트 사용자 의도 분석
        ↓
C파트 추천 목표 프로필 생성
        ↓
C파트 Custom Tool 호출
        ↓
B파트 추천 엔진 ↔ A파트 데이터 및 ML 모델
        ↓
실제 추천곡 선정
        ↓
C파트 개인화된 추천 이유 생성
        ↓
C파트 음악 정보 Web Search (필요시)
        ↓
D파트 최종 결과 화면
```

#### 연동 원칙

- 실제 추천곡은 B파트 추천 엔진의 반환 결과만 사용한다.
- GPT가 임의로 음악을 선정하지 않는다.
- 추천 이유는 사용자 프로필과 실제 추천 결과를 기반으로 생성한다.
- Web Search는 음악 정보 검색에만 활용한다.
- 추천 이유와 Web Search 결과는 별도로 관리한다.
- Web Search 결과를 통해 추천곡을 추가, 삭제 또는 교체하지 않는다.
- 음악 정보 질문은 추천 엔진 호출 없이 Web Search를 실행할 수 있다.
- 추천 실패 시 임시 추천 엔진이나 더미 데이터를 사용하지 않는다.
- 전체 및 개별 곡 추천 이유와 추가 음악 정보를 D파트에 전달한다.
- 최종 데이터 전달 형식은 D파트와 협의 후 확정한다.



### 추후 보완 및 검증 사항

- 실제 OpenAI API 및 B파트 추천 엔진 연동 테스트
- 의도 유형별 Custom Tool 호출 검증
- 실제 추천 결과 기반 개인화된 추천 이유 생성 기능 연동
- 이전 대화 응답 ID를 활용한 대화 맥락 유지
- 좋아요 및 싫어요 기반 추천 조건 반영
- 후속 요청에 따른 기존 추천 프로필 수정
- API 및 Custom Tool 실행 예외 처리
- D파트 프론트엔드 연동 및 반환 데이터 검증





### 5-6. 팀별 협의 사항

#### B파트

- 상황 참고 프로필 적용 방식
- 선호 및 제외 장르 처리 방식
- 선호 아티스트 처리 방식
- 좋아요 및 싫어요 기반 추천 조건 반영
- 유사곡 추천 시 Explicit 제외 조건 적용
- 플레이리스트 분위기 변화 및 정렬 옵션 활용

#### C파트

- IntentAnalysis 스키마 및 프롬프트 확정
- 사용자 의도 분석 결과와 Custom Tool 연결
- 기준 곡 제목 및 아티스트 정보 추출
- classify_track 의도와 analyze_track Tool 연결 여부
- 후속 대화에 따른 기존 프로필 수정
- Function Calling 예외 처리 및 반복 호출 제어
- Agent 서비스 통합
- 추천 이유 생성 함수와 service.py 연동
- 실제 추천곡 목록 및 순서 유지
- 추천 이유 생성과 Web Search 결과의 독립적인 처리
- Web Search 음악 추천 방지 및 실행 조건 설정
- File Search 구현 여부 및 활용 범위 결정

#### D파트

- RecommendationProfile 구조 호환성
- 추천 결과 dict 및 DataFrame 변환 방식
- 플레이리스트 및 유사곡 추천 결과 전달 규격
- 프로필 표시 및 사용자 조건 수정 방식
- 사용자 피드백 전달 및 반영 방식
- 추천 실패 및 오류 메시지 표시
- 전체 플레이리스트 추천 이유 전달 방식
- track_id 기반 개별 곡 추천 이유 연결 방식
- 추가 음악 정보 및 검색 출처 표시 방식

### 5-7. 추후 보완 및 검증

- 실제 B파트 추천 엔진 연동 테스트
- 추천 목표 프로필 생성 동작 검증
- 실제 OpenAI API Function Calling 테스트
- 추천 결과 JSON 변환 검증
- 추천 실패 및 기준 곡 검색 실패 처리
- 실제 추천곡 기반 전체 및 개별 곡 추천 이유 생성 API 테스트
- 추천 이유 반환 JSON 형식 검증
- 추천곡 ID, 개수 및 순서 일치 여부 검증
- 수정된 Web Search 프롬프트 기반 실제 API 테스트
- Web Search 음악 추천 금지 동작 검증
- 추천 이유 및 Web Search 결과의 독립적인 처리 검증
- File Search 구현 여부 협의
- service.py 전체 기능 통합
- D파트 프론트엔드 연동 및 전체 기능 테스트

### 5-8. 실제 추천 결과 기반 추천 이유 생성

- 구현 파일: `agent/reason_generator.py`
- 구현 상태: 기본 구현 완료
- 테스트 상태: 문법, import 및 빈 추천 결과 처리 검사 통과
- 실제 추천곡 기반 OpenAI API 테스트는 추후 진행

#### 구현 내용

| 함수명 및 변수명         | 역할                                  |
| ------------------------ | ------------------------------------- |
| REASON_GENERATION_PROMPT | 개인화된 추천 이유 생성 전용 프롬프트 |
| validate_reasons()       | 추천 이유 반환 형식 및 추천곡 ID 검증 |
| generate_reasons()       | 실제 추천 결과 기반 추천 이유 생성    |

#### 호출 방식

```python
reasons = generate_reasons(
    profile=profile,
    recommendation_result=result
)
```

#### 입력값 구조

| 필드명                | 자료형                | 설명                                  |
| --------------------- | --------------------- | ------------------------------------- |
| profile               | RecommendationProfile | 사용자 감정, 상황 및 추천 목표 프로필 |
| recommendation_result | dict                  | B파트 추천 엔진의 실제 추천 결과      |

#### 반환값 구조

| 필드명        | 자료형     | 설명                        |
| ------------- | ---------- | --------------------------- |
| summary       | str        | 전체 플레이리스트 추천 이유 |
| track_reasons | list[dict] | 개별 곡 추천 이유 목록      |
| track_id      | str        | 실제 추천곡 고유 ID         |
| why           | str        | 개별 곡 추천 이유           |

#### 주요 분석 기준

- 사용자의 현재 감정 및 목표 감정
- 음악을 듣는 상황
- 사용자의 음악 선호 조건
- 추천 엔진의 목표 오디오 피처
- 실제 추천곡의 8개 오디오 피처
- 음악 분위기 군집
- 추천 점수 및 유사도
- 조건 충족도
- 플레이리스트 재생 순서

#### 주요 처리 방식

- 사용자 추천 프로필을 dict 형태로 변환한다.
- 실제 추천 엔진 반환 결과와 사용자 프로필을 JSON 형태로 구성한다.
- OpenAI API를 활용하여 개인화된 추천 이유를 생성한다.
- 전체 추천 이유와 개별 곡 추천 이유를 JSON 형태로 반환받는다.
- 실제 추천곡 ID와 생성된 추천 이유의 ID를 비교한다.
- 추천곡 누락, 추가 및 순서 불일치 여부를 검증한다.
- 추천 이유가 누락되거나 반환 형식이 잘못된 경우 예외를 발생시킨다.
- 추천곡이 없는 경우 OpenAI API를 호출하지 않는다.

#### 활용 원칙

- 실제 추천곡 선정은 B파트 추천 엔진에서만 수행한다.
- 추천 이유 생성 과정에서 새로운 음악을 선정하지 않는다.
- 기존 추천곡 목록 및 순서를 변경하지 않는다.
- 오디오 피처 및 추천 점수를 임의로 생성하지 않는다.
- 제공된 데이터에서 확인할 수 있는 특징만 설명한다.
- 확인되지 않은 음악 정보 및 외부 연구 결과를 생성하지 않는다.
- Web Search 결과는 추천 이유 생성에 사용하지 않는다.
- 추천 이유 생성과 음악 정보 검색은 독립적인 기능으로 관리한다.
- service.py에서 실제 추천 결과와 추천 이유를 연결한다.

#### 기본 테스트 결과

| 테스트 항목                   | 결과      |
| ----------------------------- | --------- |
| Python 문법 검사              | 통과      |
| 함수 import 검사              | 통과      |
| 빈 추천 결과 처리             | 통과      |
| 실제 추천곡 기반 API 테스트   | 진행 예정 |
| 추천곡 ID 및 순서 검증 테스트 | 진행 예정 |
| Agent 서비스 통합 테스트      | 진행 예정 |

# 작업 기록

| 작업일자 | 담당자 | 기록                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| -------- | ------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 11.29    | 정은지 | • OpenAI API 환경 설정 및 연동<br />• 테스트A파트 산출물 분석 및 OpenAI Agent 설계<br />• 사용자 의도 분석 기준 정의 및 프롬프트 구현·테스트 (초안)<br />• 목표 프로필 JSON 입출력 명세 작성<br />• Pydantic 기반 데이터 스키마 정의 (진행 중)                                                                                                                                                                                                                                                                                                                                                                                                           |
| 11.29    | 박석진 | • A파트 산출물 및 D파트 연동 요구사항 분석<br />• B파트 추천 엔진 및 D파트 AI Agent 연동 규격 설계<br />• 추천 목표 프로필 클래스 구현<br />• 오디오 피처 수치 변환 및 상황 참고 프로필 결합<br />• profile_builder.py 구현 및 문법·import 검사 완료                                                                                                                                                                                                                                                                                                                                                                                                     |
| 11.30    | 박석진 | • Custom Tool 정의 및 추천 엔진 호출 로직 구현<br />• Function Calling 응답 처리 및 추천 결과 JSON 변환 구현<br />• B파트 추천 엔진 코드 분석 및 연동 구조 개선<br />• profile_builder.py 및 tools.py 수정<br />• Web Search 구현 및 실제 API 테스트<br />• 음악 정보 검색 전용 Web Search 프롬프트 개선<br />• 실제 추천 결과 기반 개인화된 추천 이유 생성 기능 구현<br />• 전체 및 개별 곡 추천 이유 생성 프롬프트 작성<br />• 추천곡 ID 및 순서 검증 로직 구현<br />• Web Search와 추천 이유 생성 역할 분리<br />• 문법·import 및 Tool 등록 검사 완료<br />• 빈 추천 결과 처리 검사 완료<br />• AI Agent 구현 명세 및 전체 실행 흐름 업데이트 |
| 정은지   | 11.30  | - 사용자 의도 분석 프롬프트 및 데이터 스키마 수정<br />- 사용자 의도 유형과 Custom Tool 명칭 통일 (`classify_track` → `analyze_track`)  <br />- 사용자 의도 유형별 기능 분기 처리 구현<br />- AI I Agent 전체 실행 흐름 설계 및 `<span>service.py</span>` 구현<br />- 추천 목표 프로필 생성 및 Custom Tool 연동<br />- Function Calling 및 Web Search 실행 흐름 통합<br />- Agent 서비스 통합 테스트 코드 `(test_service.py) 작성`<br />- 실제 OpenAI API 기반 Web Search 및 Function Calling 동작 확인<br />- AI Agent 구현 명세 및 테스트 결과 업데이트                                                                                 |
