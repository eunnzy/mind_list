# 데이터·ML 파트 인수인계 (HANDOFF)

> 같은 파트(데이터 정제 ~ ML 모델)를 이어서 작업하는 사람용. 작업하고 나면 **이 파일의 "현재 상태"와 "다음 할 일"을 갱신**해 주세요.
> 정제 규칙의 이유·수치 등 자세한 설명은 [`docs/데이터정제_모델계획.md`](../docs/데이터정제_모델계획.md)에 있음.

## 1. 바로 시작하기

```bash
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requrirements.txt
pytest -q                              # 15개 통과하면 OK
```

- Windows 콘솔에서 한글·독일어 아티스트명이 깨지거나 오류가 나면: PowerShell은 `$env:PYTHONUTF8=1`, bash는 `export PYTHONUTF8=1` 후 실행
- **정제 결과 `datasets/processed/clean.csv`는 저장소에 들어 있음** → 원본 없이 바로 사용 가능
- 정제를 다시 돌리고 싶을 때만: Kaggle [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)의 `dataset.csv`를 `datasets/raw/dataset.csv`에 두고 `python -m machine_learning.data` (원본은 git 제외)

## 2. 현재 상태

| 항목 | 상태 | 파일 |
|---|---|---|
| 데이터 정제 | ✅ 완료 (114,000행 → **78,671곡**) | `machine_learning/data.py`, `datasets/processed/clean.csv`, `clean_steps.json` |
| 정제 테스트 | ✅ 15개 통과 | `tests/test_data.py` |
| 스케일링 (features.py) | ⬜ 시작 전 | — |
| K-means · 최근접 이웃 (train.py) | ⬜ 시작 전 | — |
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

## 5. 다음 할 일 (순서대로)

### ① `machine_learning/features.py` — 스케일링
- `FEATURES` = 위 8개, `to_feature_frame(df)` → 8개 피처만 순서 고정해서 반환
- `StandardScaler`는 **clean.csv 전체로 딱 1번만 fit** → `models/scaler.pkl` 저장. 이후(추천·새 곡 추가)는 `load_scaler()` 후 **transform만** (다시 fit 금지)
- `level_to_value(feature, level)`: OpenAI가 고른 단계를 실제 값으로 바꿈. 분위수 구간 0-10 / 10-35 / 35-65 / 65-90 / 90-100의 **구간 중앙값** 사용 → `models/feature_levels.json`

### ② `machine_learning/train.py` — K-means + 최근접 이웃
- k를 4~10 사이에서 탐색: 실루엣, Davies-Bouldin, 여러 시드 ARI(안정성), 상황 장르로 외부 검증. (사전 실험은 k=7, 실루엣 0.195)
- 군집별 평균 특성을 보고 사람이 이름 붙이기 → `models/cluster_names.json`
- `NearestNeighbors`(유클리드, 스케일된 8차원 전체) → `models/nn_index.pkl`
- 상황 장르별 특성 중앙값 → `models/situation_profiles.json`
- 군집 번호를 붙인 곡 목록 → `datasets/processed/catalog.csv` (clean.csv처럼 CSV로 통일)
- ⚠️ K-means 라벨을 정답 삼아 지도학습 모델을 다시 학습하는 건 **금지** (순환 구조라 의미 없음)
- ⚠️ `models/*`, `*.pkl`은 팀 .gitignore에서 제외됨 → 모델 파일을 공유할지, 각자 `train.py`로 생성할지 팀과 정하기

### ③ (선택) ReccoBeats로 최신 K-pop 추가
- 자세한 단계는 docs 2-3. 핵심: 카탈로그 100곡으로 값이 Spotify와 맞는지 먼저 검증 → 통과하면 scaler·kmeans **재학습 없이** NN 인덱스만 다시 만듦
- 응답 캐시는 `datasets/cache/` (git 제외), 호출 사이 0.5~1초 대기, 429면 `Retry-After` 따르기
- 실패하면 화면에 "2022년까지 발매된 곡 기준" 표시

## 6. 규칙
- API 키는 `.env`에만. 절대 커밋 금지, 채팅에 평문 공유 금지
- 음원은 사용자가 직접 올린 파일만 분석 (유튜브 등 다운로드 금지)
- 작업은 브랜치에서 하고 PR로 main에 합치기

## 7. 작업 기록
| 날짜 | 누가 | 한 일 |
|---|---|---|
| 11/27~28 | 현명준 | 정제 구현·테스트, clean.csv 생성, 팀 저장소 구조로 이동 |
