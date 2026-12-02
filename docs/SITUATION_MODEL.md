# 상황 분류 모델 (`machine_learning/situation_model.py`)

## 1. 무엇을 하나

곡의 8개 특성으로 **sleep·study·party·chill 플레이리스트에 어울릴 확률**을 예측하는 지도학습 분류 모델.
"공부할 때 들을 노래"처럼 상황이 있는 요청에서 이 확률을 추천 점수에 섞는다.

| | 내용 |
|---|---|
| 입력 | 표준화한 8개 특성 (danceability, energy, valence, acousticness, instrumentalness, speechiness, tempo, loudness) |
| 정답 | 데이터셋의 상황 태그 (sleep 364곡, study 994곡, party 790곡, chill 932곡 / 78,671곡) |
| 모델 | 상황마다 이진 분류기 1개, `HistGradientBoostingClassifier(max_iter=200, class_weight="balanced")` |
| 출력 | 카탈로그의 `p_sleep`, `p_study`, `p_party`, `p_chill` 칸 (0~1) |
| 학습 | `python -m machine_learning.train` 안에서 함께 (약 10초 추가) → `models/situation_model.pkl` |

- 태그 곡이 전체의 0.4~1.1%뿐이라 `class_weight="balanced"`로 태그 곡의 오답을 더 크게 본다
- ReccoBeats로 추가한 곡(K-pop·트로트 등, 상황 태그 없음)도 8개 특성으로 확률을 예측해 붙인다
- 곡 1개 예측: `situation_probs(track)` → `{"sleep": 0.03, "study": 0.82, …}`

## 2. 왜 태그 필터가 아니라 분류 모델인가

`study` 태그 곡만 골라 주는 방법도 있지만:

| 문제 | 수치 |
|---|---|
| 곡이 적고 대부분 비인기곡 | study 994곡 중 인기도 50 이상 16곡, party 790곡 중 18곡 |
| 한 플레이리스트 스타일에 쏠림 | study 곡의 31%가 가수 5명 |
| 한국·일본 곡이 없음 | 추가 곡 9,217곡 중 study 태그 0곡 → "공부할 때 듣는 K-pop"이 0곡 |
| 태그 안에서 순위가 없음 | 예/아니오뿐 |

분류 모델은 태그를 **학습 재료**로 쓰고, 학습한 특성 패턴으로 87,888곡 전체에 확률을 매긴다.
예: study 태그가 없는 lofi 리믹스·애니메이션 연주곡 P(study) 0.99, 추가 곡 중 P(study) ≥ 0.5가 80곡.
학습된 모델이 가장 중요하게 본 특성은 instrumentalness (공부용 곡 평균 0.79, 전체 0.18).

## 3. 추천 점수 연결 (B: `recommendation/scoring.py`)

```
score = (1 - SITUATION_WEIGHT) × 기존 점수 + SITUATION_WEIGHT × p_<상황>      SITUATION_WEIGHT = 0.3
```
- `profile["situation"]`이 있고 후보에 `p_<상황>` 칸이 있을 때만 적용. 없으면 기존 점수 그대로
- 상황 전달: C `agent/tools.py`(`profile.reference_situation`) → B `safe.py` → `feedback.py` → `scoring.py`
- `situation_weight=0`(호출별) 또는 `SITUATION_WEIGHT = 0`(전체)이면 기존과 같다

## 3-1. 곡 분석 도구에서 직접 사용 (OpenAI Custom Tool `analyze_track`)

추천 점수(간접)뿐 아니라, AI 에이전트가 곡 분석 도구를 부를 때 분류 모델 결과를 직접 받는다.

```
사용자: "Save Your Tears 파티에서 틀기 좋아?"
→ C: 의도 analyze_track → OpenAI가 analyze_track 도구 호출
→ B: recommendation/tools.analyze_track → A: track_situations(곡)
→ 결과: "best_situation": "party", "best_situation_name": "파티"
        summary 끝에 "파티에서 듣기 좋은 곡입니다."
→ OpenAI가 이 상황으로 답변 (확률·퍼센트는 말하지 않음)
```
- `track_situations(track)`: 카탈로그의 `p_*` 칸을 쓰고, 없으면(ReccoBeats 곡 등) 모델로 바로 예측
- `best_situation`은 가장 높은 확률이 0.5(`FIT_THRESHOLD`) 이상일 때만. 아니면 None이고 요약에도 넣지 않는다
- 확률 숫자는 도구 결과에 넣지 않는다. "파티 80%"처럼 답하면 정확한 수치로 오해하기 쉬워서, 상황 이름만 준다
- 예: Steps into a dream → 수면 / Intro : JANE with FKJ → 공부·집중 / Perfect(Ed Sheeran) → 없음 (내부 확률 0.95 / 0.88 / 모두 0.5 미만)

## 3-2. 데이터셋에 없는 곡: 그 자리에서 예측

"분석해줘", "비슷한 곡 찾아줘"에서 곡이 카탈로그에 없으면 두 모델이 **실행 중에 새로 예측**한다.

```
"Night Piano 분석해줘" (카탈로그에 없는 곡)
→ OpenAI: analyze_track 도구 호출
→ B analyze_track: 카탈로그에 없음 → A lookup_track
→ ReccoBeats: 8개 특성값
→ K-means.predict → cluster_name "고요한 연주곡"            (군집 예측)
→ 상황 분류 모델.predict_proba → 가장 어울리는 상황 "수면"    (상황 분류 예측)
→ 결과 source: "reccobeats", summary "… 잠들기 전에 듣기 좋은 곡입니다."
```
- `analyze_track`: 카탈로그에 없으면 `lookup_track`(ReccoBeats)으로 이어서 분석. 결과에 `source` 추가
- `find_similar_tracks`: 결과 `query`에 기준 곡의 `best_situation`, `best_situation_name` 추가 (새 곡이면 그 자리에서 예측)
- ReccoBeats에도 없으면 `found: False`와 안내 문구 (`status`: not_found / ambiguous / error)
- ReccoBeats 조회는 요청당 약 0.7초. 장르 정보가 없어서 `genres`는 빈 목록

## 4. 효과 (`python -m machine_learning.eval_situation`, 약 30초)

상황 태그 곡을 반으로 나눠 **정답 절반은 학습에서 완전히 빼고** 나머지로 학습한 뒤,
정답 절반이 상위 50곡에 몇 곡 들어오는지 쟀다 (3회 평균). 모델이 본 적 없는 곡을 맞혀야 한다.

**[모델] 카탈로그 전체 순위**

| 방식 | sleep | study | party | chill | 평균 |
|---|---|---|---|---|---|
| 중앙값과의 거리 (기존 방식) | 30.7% | 37.3% | 2.7% | 0.7% | 17.8% |
| 로지스틱 회귀 | 60.0% | 43.3% | 14.7% | 5.3% | 30.8% |
| **Gradient Boosting (채택)** | **82.7%** | **56.0%** | **68.0%** | **19.3%** | **56.5%** |
| 무작위 | 0.2% | 0.6% | 0.4% | 0.5% | |

**[추천] 실제 추천 경로 (필터 → 점수 → 다양성), 6개 특성 요청**

| 상황 확률 비율 | sleep | study | party | chill | 평균 | 유사도 |
|---|---|---|---|---|---|---|
| 0 (지금 앱) | 8.0% | 16.0% | 1.3% | 2.7% | 7.0% | 0.610 |
| 0.1 | 14.0% | 16.7% | 0.7% | 4.7% | 9.0% | 0.601 |
| 0.2 | 30.0% | 20.7% | 2.0% | 7.3% | 15.0% | 0.575 |
| **0.3 (기본)** | **44.7%** | **28.7%** | 2.7% | 6.7% | **20.7%** | 0.553 |
| 0.5 | 58.7% | 38.7% | 3.3% | 8.7% | 27.3% | 0.522 |

3개 특성만 정한 요청도 4.5% → 19.0% (0.3). 인기도 평균은 50으로 변화 없음.

- 0.3을 고른 이유: 적중률이 3배가 되면서 요청 수치와의 유사도 하락(0.61 → 0.55)이 크지 않은 지점.
  0.5는 적중률이 더 높지만 사용자가 지정한 분위기 조건에서 더 멀어진다
- party가 추천 경로에서 낮은 이유: 후보를 먼저 단계 범위로 거르는데(`filter_candidates`),
  party 태그 곡의 상당수가 그 범위 밖이라 후보에 들어오지 못한다. 모델 자체(68%)의 문제가 아님

## 5. 한계

- 정답은 "그 Spotify 플레이리스트에 실렸는지"다. 같은 상황에 맞아도 다른 플레이리스트 곡은 오답으로 세므로
  적중률은 실제 품질보다 낮게 나오고, 모델이 그 플레이리스트의 스타일을 배웠을 수 있다
- 다룰 수 있는 상황은 태그가 있는 4가지뿐 (운동·출퇴근 등은 태그가 없다)
- 확률만으로 고르면 엉뚱한 곡이 나올 수 있다 (예: 애국가 P(study) 0.99). 그래서 단독으로 쓰지 않고
  기존 점수(요청 분위기와의 거리 + 인기도)에 섞는다
- 원본 데이터의 k-pop 태그에 인도 영화음악 일부가 섞여 있어, "공부할 때 듣는 K-pop"에 나올 수 있다 (데이터 문제)

## 6. 참고: K-means 군집을 점수에 쓰는 방법은 왜 뺐나

같은 목적으로 K-means 군집 가산점을 먼저 시험했지만 효과가 없었다.

| 방법 | 결과 | 원인 |
|---|---|---|
| 목표값이 속한 군집에 가산점 | 적중률 7.4% → 7.4% | 군집도 같은 8개 특성·같은 거리로 만들어져 새 정보가 없음 |
| 👍/👎 곡의 군집에 가감점 | 10.0% → 6.5~9.0% (악화) | 한 번의 추천 곡 90%가 같은 군집이라 👍·👎가 같은 군집에서 상쇄 |

상황 분류 모델은 거리에 없는 정보(사람들이 상황 플레이리스트에 넣은 곡이라는 **라벨**)를 학습해서 효과가 난다.
K-means는 분위기 이름표(`cluster_name`)로 계속 쓴다.

## 7. 테스트

```
python -m pytest tests/test_situation_model.py -q
```
태그 → 라벨 변환, 상황 확률이 높은 곡이 앞으로 옴, 상황 없음·비율 0·확률 칸 없음이면 기존과 같음,
카탈로그 확률이 0~1이고 태그 곡 확률이 더 높음, 태그 없는 곡도 예측됨, 실제 추천에서 공부 확률이 오름,
곡 분석 결과에 상황 적합도와 요약 문장이 들어감, 카탈로그에 없는 곡도 분석·유사곡에서 군집과 상황 확률이 예측됨
(ReccoBeats 네트워크 호출만 가짜로 바꾸고 K-means·분류 모델은 실제로 실행).
