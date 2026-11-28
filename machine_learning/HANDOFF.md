# 데이터·ML 파트 인수인계 (HANDOFF)

> 같은 파트(데이터 정제 ~ ML 모델)를 이어서 작업하는 사람용. 작업하고 나면 **이 파일의 "현재 상태"와 "다음 할 일"을 갱신**해 주세요.
> 정제 규칙의 이유·수치 등 자세한 설명은 [`docs/데이터정제_모델계획.md`](../docs/데이터정제_모델계획.md)에 있음.

## 1. 바로 시작하기

```bash
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requrirements.txt
python -m machine_learning.train       # 모델 생성 (약 30초) → models/, catalog.csv
pytest -q                              # 23개 통과하면 OK
```

- **models/와 catalog.csv는 git에 안 올라감** → 받은 뒤 위 `train` 명령을 꼭 한 번 실행 (같은 결과가 나오도록 시드·군집 번호를 고정해 둠)

- Windows 콘솔에서 한글·독일어 아티스트명이 깨지거나 오류가 나면: PowerShell은 `$env:PYTHONUTF8=1`, bash는 `export PYTHONUTF8=1` 후 실행
- **정제 결과 `datasets/processed/clean.csv`는 저장소에 들어 있음** → 원본 없이 바로 사용 가능
- 정제를 다시 돌리고 싶을 때만: Kaggle [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)의 `dataset.csv`를 `datasets/raw/dataset.csv`에 두고 `python -m machine_learning.data` (원본은 git 제외)

## 2. 현재 상태

| 항목 | 상태 | 파일 |
|---|---|---|
| 데이터 정제 | ✅ 완료 (114,000행 → **78,671곡**) | `machine_learning/data.py`, `datasets/processed/clean.csv`, `clean_steps.json` |
| 정제 테스트 | ✅ 15개 | `tests/test_data.py` |
| 스케일링 (features.py) | ✅ 완료 | `machine_learning/features.py` |
| k 탐색 (4~10) | ✅ 완료 → **k=6** | `machine_learning/k_search.py`, `models/k_search.json` |
| K-means · 최근접 이웃 · 상황 프로필 · catalog | ✅ 완료 | `machine_learning/train.py` |
| 피처·모델 테스트 | ✅ 8개 추가 (전체 23개) | `tests/test_features.py`, `tests/test_train.py` |
| ReccoBeats (최신곡, 선택) | ⬜ 계획만 있음 | `docs/데이터정제_모델계획.md` 2-3 |

## 3. clean.csv 사용법 (꼭 지킬 것)

```python
from machine_learning.data import load_clean, AUDIO_FEATURES
df = load_clean()          # 78,671행 × 16컬럼
```

- **`pd.read_csv`로 직접 읽지 말고 `load_clean()` 사용.** CSV에는 리스트를 못 넣어서 `genres`를 `"dance;pop"`처럼 `;`로 이어 저장했음. `load_clean()`이 리스트로 되돌리고, `explicit`을 bool로, `track_id` 등을 문자열로 맞춰 줌
- 인코딩은 `utf-8-sig` (엑셀에서 열어도 안 깨지게)
- 컬럼: `track_id, track_name, artists, album_name, genres, popularity, duration_ms, explicit` + 피처 8개
- **모델 피처 8개** (`AUDIO_FEATURES`): danceability, energy, valence, acousticness, instrumentalness, speechiness, tempo, loudness
  - 뺀 것: liveness(분위기와 무관), key·mode·time_signature(범주형, 거리 계산에 부적합)
- `artists`는 여러 명이면 `;`로 구분된 문자열 (원본 그대로)

## 4. 정제 요약 (왜 이렇게 했는지는 docs 1-6)

| 단계 | 남은 곡 |
|---|---|
| 원본 | 114,000 |
| 1. 곡명·아티스트 결측 제거 | 113,999 |
| 2. track_id 중복 제거 (여러 장르는 `genres` 목록으로 보존) | 89,740 |
| 3. 곡명+아티스트 중복 제거 (인기도 높은 버전 남김) | 81,343 |
| 4. tempo=0 제거 | 81,198 |
| 5. 1분 미만·10분 초과 제거 | 79,921 |
| 6. speechiness > 0.66 제거 (낭독·팟캐스트) | 79,108 |
| 7. 백색소음·자연음 제거 | **78,671** |
| 8. loudness < -35dB는 -35로 clip (행 수 유지, 139곡) | 78,671 |

주의할 함정:
- 백색소음은 'noise' 키워드만으로 거르면 Kill The Noise 같은 실제 밴드가 걸림 → 소리 이름 구절 + 연주곡 조건 + **sleep 장르 안에서만** 특성 규칙(energy>0.5 & valence<0.05)을 함께 씀
- sleep 장르는 정제 후 364곡만 남고 캐럴·자장가가 많음 → 상황 프로필 만들 때 확인 필요

## 5. 모델 사용법 (추천 엔진·화면 담당에게 넘길 것)

```python
import joblib
from machine_learning.data import load_catalog
from machine_learning.features import scale, level_to_value, level_range, load_scaler
from machine_learning.train import CLUSTER_NAMES, KMEANS_PATH, NN_PATH

cat = load_catalog()                        # 78,671곡 + cluster_id, cluster_name, source
level_to_value("energy", "low")             # 0.432  (단계 → 값, tempo는 slow/mid/fast도 OK)
level_range("energy", "low")                # (lo, hi) 조건 충족률 계산용

target = {"danceability": .5, "energy": .43, "valence": .3, "acousticness": .7,
          "instrumentalness": .1, "speechiness": .04, "tempo": 100, "loudness": -9}
nn = joblib.load(NN_PATH)
dist, idx = nn.kneighbors(scale(target), n_neighbors=50)   # idx = cat의 행 번호
cat.iloc[idx[0]]

kmeans = joblib.load(KMEANS_PATH)
kmeans.predict(scale(new_tracks_df))        # 새 곡의 군집 번호 → CLUSTER_NAMES[번호]
```

| 파일 | 내용 |
|---|---|
| `models/cluster_names.json` | 군집 0~5의 이름·설명·곡 수·평균 특성 (OpenAI 스키마의 군집 enum으로 사용) |
| `models/situation_profiles.json` | sleep·study·party·chill 곡들의 특성 중앙값 → 상황 언급 시 목표 벡터 출발점 |
| `models/feature_levels.json` | 피처별 단계(very_low~very_high)의 목표값·구간 |
| `models/model_report.json`, `k_search.json` | 평가 수치 (모델 리포트 페이지용) |

**k=6 군집**: 0 고요한 연주곡 · 1 잔잔한 어쿠스틱 · 2 밝고 신나는 댄스 · 3 리듬·랩 섞인 댄스 · 4 비트 있는 연주곡 · 5 강렬하고 어두운
- 평가: 실루엣 0.211, Davies-Bouldin 1.387, 안정성 ARI 0.998
- 외부 검증: sleep 90%→고요한 연주곡, party 70%→밝고 신나는 댄스, study 56%→비트 있는 연주곡, chill 44%→잔잔한 어쿠스틱
- 사전 실험의 k=7에서 바꾼 이유는 docs 2-2

주의:
- `scale()`은 저장된 scaler로 transform만 함. **scaler를 다시 fit하는 코드를 만들지 말 것** (`fit_scaler`는 train.py 전용)
- `NearestNeighbors`는 유클리드 거리. 추천 점수식(코사인 유사도 등)은 추천 엔진 쪽에서 계산
- K-means 라벨을 정답 삼아 지도학습 모델을 다시 학습하는 건 **금지** (순환 구조라 의미 없음)
- `train.py`의 `assign_names()`가 군집 평균 특성으로 이름을 찾아 번호를 고정함. 데이터가 바뀌어 규칙이 안 맞으면 assert로 멈춤

## 6. 다음 할 일

1. **모델 리포트 페이지·탐색 페이지 (우리 파트)**: `k_search.json`(엘보우·실루엣 그래프), `model_report.json`(외부 검증 교차표), PCA 2D 분위기 지도
2. **(선택) ReccoBeats로 최신 K-pop 추가**: 자세한 단계는 docs 2-3. 카탈로그 100곡으로 값이 Spotify와 맞는지 먼저 검증 → 통과하면 scaler·kmeans **재학습 없이** `kmeans.predict`로 군집만 붙이고 NN 인덱스만 다시 만듦. 캐시는 `datasets/cache/`(git 제외), 호출 사이 0.5~1초 대기, 429면 `Retry-After`. 실패하면 화면에 "2022년까지 발매된 곡 기준" 표시
3. 강사님이 지도학습 모델을 요구하면: 상황 분류(LightGBM, 정답=상황 장르, 아티스트 기준 분할 평가). 사전 실험 macro-F1 0.891

## 7. 규칙
- API 키는 `.env`에만. 절대 커밋 금지, 채팅에 평문 공유 금지
- 음원은 사용자가 직접 올린 파일만 분석 (유튜브 등 다운로드 금지)
- 작업은 브랜치에서 하고 PR로 main에 합치기

## 8. 작업 기록
| 날짜 | 누가 | 한 일 |
|---|---|---|
| 11/27~28 | 현명준 | 정제 구현·테스트, clean.csv 생성, 팀 저장소 구조로 이동 |
| 11/28 | 현명준 | features.py, k 탐색(k=6 결정), train.py(K-means·NN·상황 프로필·catalog), 테스트 8개 |
