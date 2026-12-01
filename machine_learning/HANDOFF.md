# 데이터·ML 파트 인수인계 (HANDOFF)

> 데이터 정제 ~ ML 모델 파트를 이어서 작업하는 사람용. **이 파일 하나로 지금까지 한 일, 이유, 사용법, 다음 할 일을 다 볼 수 있게** 정리함.
> 작업하고 나면 **"2. 현재 상태", "10. 다음 할 일", "13. 작업 기록"을 갱신**해 주세요.

---

## 0. 한눈에 보기

```
dataset.csv (Kaggle, 114,000행)
   │  machine_learning/data.py        정제 8단계
   ▼
clean.csv (78,671곡 × 16컬럼)          ← 저장소에 포함
   │  machine_learning/features.py    피처 8개 고정 + StandardScaler(1회 fit)
   ▼
표준화된 8차원 벡터
   │  machine_learning/k_search.py    k 4~10 비교 → k=6 결정
   │  machine_learning/train.py       K-means(k=6) + 최근접 이웃 + 상황 프로필(중앙값 + 대표점 3개)
   │        ▲
   │        └ extra_kpop.csv (ReccoBeats 최신 K-pop 3,908곡) → 저장된 모델로 군집만 판정해서 합침
   ▼
catalog.csv (86,324곡) + models/*      ← git 제외, train.py로 각자 생성
   │
   ├─ track_lookup.py  예시 곡 찾기: 카탈로그 → ReccoBeats 실시간 → 없으면 안내 → 비슷한 곡
   ▼  (다른 파트) 추천 엔진이 목표 벡터와 가까운 곡을 찾아 플레이리스트 구성
```

- **우리 파트의 역할**: 곡 데이터를 깨끗하게 만들고, 곡을 분위기 군집으로 나누고, "목표 특성값과 가까운 곡"을 찾을 수 있는 도구를 만드는 것
- **추천 점수, OpenAI 연결, 화면**은 다른 파트 담당

---

## 1. 바로 시작하기

```bash
git clone https://github.com/eunnzy/mind_list.git
cd mind_list
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt        # 버전 고정됨 (Python 3.12 기준)
python -m machine_learning.train       # 모델 생성 (약 10초) → models/, datasets/processed/catalog.csv
pytest -q                              # ML 파트 테스트 37개 통과하면 OK
```

- **`models/`와 `catalog.csv`는 git에 안 올라감** → 받은 뒤 `train` 명령을 꼭 한 번 실행. 시드와 군집 번호를 고정해 둬서 누가 돌려도 같은 결과가 나옴
- **`clean.csv`는 저장소에 들어 있음** → 원본 없이 바로 사용 가능
- **꼭 프로젝트 폴더(`mind_list`) 안에서 실행.** 다른 폴더에서 치면 `requirements.txt`·`machine_learning`을 못 찾음
- `activate`가 안 되거나(PowerShell 실행 정책) 헷갈리면 가상환경 Python을 직접 지정: `.venv\Scripts\python.exe -m machine_learning.train` (다른 명령도 `python` 자리에 `.venv\Scripts\python.exe`)
- Windows 콘솔에서 한글·독일어 아티스트명 때문에 오류가 나면: PowerShell은 `$env:PYTHONUTF8=1`, bash는 `export PYTHONUTF8=1` 후 실행
- 정제를 처음부터 다시 돌리고 싶을 때만: Kaggle [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)의 `dataset.csv`를 `datasets/raw/dataset.csv`에 두고 `python -m machine_learning.data` (원본은 git 제외)

**내 결과와 같은지 확인하는 법**: `train` 출력이 아래와 같으면 정상
```
k=6  실루엣 0.2106  DB 1.3868  ARI 0.9975
  0 고요한 연주곡     5,685곡 ...
  ...
  sleep   364곡 → 고요한 연주곡 90%   상위50 적중 32% → 대표점3개 51% (무작위 0.2%)
```

---

## 2. 현재 상태

| 항목 | 상태 | 파일 |
|---|---|---|
| 데이터 정제 | ✅ 완료 (114,000행 → **78,671곡**) | `machine_learning/data.py`, `datasets/processed/clean.csv`, `clean_steps.json` |
| 스케일링·단계값 | ✅ 완료 | `machine_learning/features.py` |
| k 탐색 (4~10) | ✅ 완료 → **k=6** | `machine_learning/k_search.py` |
| K-means · 최근접 이웃 · 상황 프로필 · catalog | ✅ 완료 | `machine_learning/train.py` |
| 상황 대표점 3개 (추천 적중률 개선) | ✅ 완료 (5-7) | `machine_learning/train.py` |
| 예시 곡 찾기 → 비슷한 곡 추천 | ✅ 카탈로그 → ReccoBeats 실시간 → 없으면 안내 (6장) | `machine_learning/track_lookup.py` |
| 테스트 | ✅ ML 파트 37개 (정제 15, 피처 10, 모델 5, 곡 추가 3, 예시 곡 4) | `tests/` |
| 단계 일부만 있을 때 목표값 채우기 | ✅ `fill_target()` 조건부 중앙값 (6장, 12/1) | `machine_learning/features.py` |
| 모델 평가 수치 | ✅ `train` 실행 시 자동 저장 (실루엣·DB·ARI·외부 검증·상황 적중률) | `models/model_report.json` |
| ReccoBeats 최신 곡 추가 | ✅ **7,653곡**: K-pop 3,908 + J-pop 1,422 + 한국 인디 1,567 + 한국 발라드 1,421 (12/1 장르 보강, 10장 ②) → catalog 86,324곡 | `machine_learning/reccobeats.py`, `add_kpop.py`, `datasets/processed/extra_kpop.csv` |
| main 반영 | 정제·모델 기본은 PR #1로 반영. 11/29~30 작업(위 개선·K-pop·예시 곡)은 `feature/model-improvements` 브랜치 → **PR 올려 merge 예정** | — |
| 조현 님 정제 규칙 통합 | ⏳ 위 브랜치 merge 후 따로 진행 (10장 ④) | — |

### 2-1. 팀 전체 진행 상황 (11/30 16시 기준)

| 파트 | 브랜치 | 상태 |
|---|---|---|
| 데이터·ML (우리) | `feature/model-improvements` | 작업 끝, PR 대기. 최신 main과 충돌 없음 |
| 추천 엔진 | `feature/recommendation` (PR #3) | 리뷰 대기. `load_catalog()`·`scale()` 사용 ✅. 우리 브랜치와 합쳐서 테스트 101개 통과 확인 |
| AI 에이전트 | `feature/agent-integration`, `feature/agent-service` | 작업 중, PR 없음. agent-service는 우리와 `requirements.txt`만 충돌(`pydantic` 한 줄) |
| 화면 | `feature/ui` (PR #2) | 더미 데이터 버전 main 반영. 실제 catalog·추천 엔진 연결 전 |

- merge 순서: **우리 → 추천 엔진(PR #3) → 에이전트 → 화면 연결**
- 화면은 `models/feature_levels.json`·`cluster_names`·`catalog.df`를 받는 형식(`docs/FRONTEND.md`)으로 만들어 둠 → 우리 출력과 맞는 것 확인

---

## 3. 협업 방법 (Git)

- **main에 바로 push하지 않기.** 브랜치를 따서 작업 → push → PR → 다른 사람이 확인하고 merge
  ```bash
  git checkout main && git pull           # 최신 main 받기
  git checkout -b feature/할일이름          # 기능: feature/... , 수정: fix/...
  # 작업 → 테스트
  git add . && git commit -m "무엇을 왜 바꿨는지"
  git push -u origin feature/할일이름       # GitHub에서 PR 만들기
  ```
- PR을 확인받는 중에 고칠 게 생기면 **같은 브랜치에 커밋을 더 push** (PR에 자동 반영, PR을 새로 만들 필요 없음)
- merge된 뒤 발견한 문제는 새 브랜치 → 새 PR
- 같은 파일을 두 사람이 동시에 고치면 충돌 → 시작 전에 단톡방에 "○○ 고칠게" 한 줄
- PR 올리기 전에 `pytest -q` 통과 확인

---

## 4. 데이터 정제 과정 (`machine_learning/data.py`)

### 4-1. 원본
- Kaggle **Spotify Tracks Dataset** (maharshipandya, BSD 라이선스), **114,000행 × 21컬럼**, 장르 114개 × 장르당 약 1,000곡, 2022년 10월까지
- 기분·상황을 알려주는 정답 컬럼은 없음. 라벨처럼 쓸 수 있는 건 `track_genre`뿐

### 4-2. 사용하는 오디오 피처 8개
스포티파이가 음원을 분석해 계산한 값. tempo·loudness 외에는 0~1.

| 피처 | 뜻 | 높으면 / 낮으면 |
|---|---|---|
| danceability | 춤추기 좋은 정도 (박자가 일정한지, 비트가 뚜렷한지) | 댄스·힙합·로파이 / 클래식·앰비언트 |
| energy | 강렬하고 활동적인 느낌 | 메탈·EDM / 발라드·피아노 |
| valence | 밝기 (행복 ↔ 슬픔·어두움) | 신나는 팝 / 슬픈 곡 |
| acousticness | 어쿠스틱 악기로 연주했을 가능성 | 통기타·피아노 / 전자음 |
| instrumentalness | 보컬이 없을 가능성 (0.5 넘으면 연주곡) | 연주곡·로파이 / 노래 |
| speechiness | 말소리 비율 (0.33~0.66 랩, 0.66 이상 말 위주) | 랩 / 일반 노래 |
| tempo | 빠르기 (BPM, 30~243) | 빠른 곡 / 느린 곡 |
| loudness | 평균 음량 (dB, -35~4.5) | 0 근처: 팝·록 / -20 이하: 잔잔한 연주곡 |

헷갈리기 쉬운 점
- **energy ≠ 기분 좋음.** 밝기는 valence. 메탈은 energy 높고 valence 낮음. 백색소음도 energy 0.9 이상
- **danceability ≠ 신남.** 박자가 일정하면 높음 → 공부용 로파이도 높음
- energy와 loudness는 같이 움직이고(상관 0.76), energy와 acousticness는 반대(-0.75)

### 4-3. 드롭한 컬럼과 이유
| 컬럼 | 이유 |
|---|---|
| `Unnamed: 0` | CSV 행 번호, 의미 없음 |
| `liveness` | 라이브 녹음 여부라 분위기와 무관. 넣으면 '라이브 곡' 군집이 따로 생김 |
| `key` | 조성. 분위기와 직접 관계가 적고 ReccoBeats에 없음 |
| `mode` | 장조/단조. 넣으면 실루엣이 0.191→0.180으로 떨어짐. ReccoBeats에 없음 |
| `time_signature` | 거의 다 4/4라 정보 없음 |
| `track_genre` | **삭제가 아니라 변환.** 같은 곡이 여러 장르에 중복 등록 → 곡당 장르 목록 `genres`로 합침 |

`popularity`, `explicit`, `duration_ms`는 남기지만 모델 입력이 아니라 필터·점수 보정용.

### 4-4. 결측
- 결측은 **1행뿐** (곡명·아티스트·앨범이 동시에 빔) → **행 삭제**. 화면에 띄울 수 없고 채울 근거도 없음

### 4-5. 이상치
| 대상 | 처리 | 이유 | 수 |
|---|---|---|---|
| tempo = 0 | 제거 | 측정 실패값 | 145 |
| 1분 미만·10분 초과 | 제거 | 효과음·인트로·1시간 믹스 | 1,277 |
| speechiness > 0.66 | 제거 | 낭독·코미디·팟캐스트 | 813 |
| 백색소음·자연음 | 제거 | 음악이 아님. 두면 '잠잘 때' 추천에 고에너지 소음이 섞임 | 437 |
| loudness < -35dB | -35로 clip (행 유지) | 극단값이 표준화를 왜곡하지 않게 | 139곡 수정 |

그대로 둔 것: popularity=0(실제로 덜 알려진 곡), instrumentalness 쏠림(보컬곡이 많은 진짜 분포, 로그 변환은 실루엣을 0.191→0.174로 떨어뜨림), 0.66 이하 speechiness(랩의 실제 특성), 넓은 tempo 범위, loudness 0dB 초과(크게 마스터링된 곡)

**백색소음 판정 (시행착오 있었음)**
- 처음엔 'noise' 키워드 → Kill The Noise, Extreme Noise Terror 같은 **실제 밴드 717행**이 걸림
- 그래서 3가지 규칙 조합으로 변경
  1. 아티스트 이름에 '소리 이름' 구절 (white noise, rain sounds, rauschen, ocean waves 등). 아티스트를 `;`로 나눠 한 명씩 검사
  2. 곡명 키워드(white noise, loopable 등)는 **연주곡(instrumentalness > 0.5)일 때만** → 'Brown Noise'라는 데스메탈 노래 보호
  3. **sleep 장르 안에서만** energy > 0.5 & valence < 0.05 → 빗소리·벽난로 소리. 전체 장르에 걸면 메탈·테크노 1,468곡이 잘못 걸림

### 4-6. 단계별 결과
| 단계 | 내용 | 남은 곡 |
|---|---|---|
| 원본 | | 114,000 |
| 1 | 곡명·아티스트 결측 제거 | 113,999 |
| 2 | 인기도 순 정렬 후 track_id 중복 제거 (장르는 `genres` 목록으로 보존) | 89,740 |
| 3 | 곡명+아티스트가 같은 다른 버전은 인기도 최고만 | 81,343 |
| 4 | tempo = 0 제거 | 81,198 |
| 5 | 1~10분만 | 79,921 |
| 6 | speechiness > 0.66 제거 | 79,108 |
| 7 | 백색소음·자연음 제거 | **78,671** |
| 8 | loudness -35 clip | 78,671 |

- 가장 많이 줄어든 건 **중복**(2·3단계 32,656행). 같은 곡이 여러 장르, 싱글·앨범·리마스터 버전으로 따로 있었음
- 정제 후 상황 장르 곡 수: sleep **364** / study 994 / party 790 / chill 932. sleep은 소음을 걷어내니 자장가·크리스마스 캐럴 비중이 큼
- 데이터가 2022년까지라 최신곡이 없고 한글 곡명은 16곡 정도

### 4-7. clean.csv 읽는 법 (꼭 지킬 것)
```python
from machine_learning.data import load_clean
df = load_clean()          # 78,671행 × 16컬럼
```
- **`pd.read_csv`로 직접 읽지 말 것.** CSV에는 리스트를 못 넣어서 `genres`를 `"dance;pop"`처럼 `;`로 이어 저장함. `load_clean()`이 리스트로 되돌리고 `explicit`을 bool로, `track_id` 등을 문자열로 맞춤
- 컬럼: `track_id, track_name, artists, album_name, genres, popularity, explicit, duration_ms` + 피처 8개
- 인코딩 `utf-8-sig` (엑셀에서 열어도 안 깨짐). `artists`는 여러 명이면 `;`로 구분된 문자열

---

## 5. 모델 구현 과정

### 5-1. 스케일링 (`features.py`)
- **왜**: 피처 단위가 다름. 대부분 0~1인데 tempo는 30~243이라 그대로 두면 거리 계산이 tempo에 끌려감
- **방법**: `StandardScaler` (평균 0, 표준편차 1). 로그 변환·energy+loudness 병합도 사전 실험했지만 개선이 없어 안 씀
- **원칙**: `clean.csv` 78,671곡으로 **딱 1번만 fit** → `models/scaler.pkl`. 이후 데이터셋 곡·새 곡·목표 벡터 모두 **저장된 scaler로 transform만**. 다시 fit하면 기준 공간이 바뀌어서 저장된 K-means·NN과 안 맞음
- 모든 입력은 `to_feature_frame()`을 거침: 피처 8개만, 순서 고정, float, 빠지거나 빈 값이면 에러

### 5-2. 단계 → 값 (`features.py`, `models/feature_levels.json`)
- OpenAI는 숫자를 지어내지 않고 **단계만** 고름 (very_low / low / mid / high / very_high, tempo는 slow·mid·fast도 가능)
- 우리 코드가 카탈로그 분위수로 숫자로 바꿈. 목표값은 구간의 중앙 분위수(= 그 구간 곡들의 중앙값)

| 단계 | very_low | low | mid | high | very_high |
|---|---|---|---|---|---|
| 분위수 구간 | 0~10% | 10~35% | 35~65% | 65~90% | 90~100% |
| energy | 0.145 | 0.432 | 0.679 | 0.871 | 0.971 |
| valence | 0.069 | 0.228 | 0.454 | 0.703 | 0.910 |
| tempo (BPM) | 77.8 | 97.4 | 122.9 | 144.0 | 175.0 |

- `level_range()`는 구간(lo~hi)을 돌려줌 → "조건 충족률(목표 범위를 만족하는 곡 비율)" 계산용
- **instrumentalness는 따로 처리**: 곡의 67%가 0.01 미만이라 위 구간으로 자르면 very_low·low·mid가 전부 0이 됨 (OpenAI가 low를 고르든 mid를 고르든 결과가 같아지는 문제)
  → very_low = 0.01 미만(보컬곡), 나머지 4단계는 0.01 이상인 곡만 4등분 (`ZERO_HEAVY`)
  → 값: **0 / 0.038 / 0.383 / 0.818 / 0.919** (전에는 0 / 0 / 0.0001 / 0.253 / 0.91)

### 5-3. k 정하기 (`k_search.py` → `models/k_search.json`)
- k를 4~10으로 모두 학습해서 4가지 지표로 비교. `python -m machine_learning.k_search` (약 1분)
  - **실루엣**(↑): 군집이 잘 나뉘었는지 (-1~1)
  - **Davies-Bouldin**(↓): 군집끼리 겹치는 정도
  - **안정성 ARI**(↑): 시드를 바꿔 다시 학습해도 같은 군집이 나오는지 (1이면 동일)
  - **상황 NMI**(↑): 상황 장르(sleep·study·party·chill)와 군집이 얼마나 겹치는지. 장르는 학습에 안 쓰고 검증에만 사용

| k | 4 | 5 | **6** | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|
| 실루엣 | 0.193 | 0.200 | **0.211** | 0.194 | 0.178 | 0.181 | 0.178 |
| Davies-Bouldin | 1.562 | 1.482 | **1.387** | 1.390 | 1.469 | 1.494 | 1.479 |
| 안정성 ARI | 0.989 | 0.995 | **0.998** | 0.993 | 0.986 | 0.987 | 0.647 |
| 상황 NMI | 0.211 | 0.260 | 0.396 | 0.377 | 0.384 | 0.423 | 0.414 |

**k=6으로 결정 (원래 계획은 사전 실험 기준 k=7 → 변경)**
1. 실루엣·DB·안정성 세 지표 모두 k=6이 최고, 상황 NMI도 k=7보다 높음
2. k=6과 k=7의 군집 평균을 직접 비교 → k=7은 '강렬한 곡'을 **템포(108 vs 162 BPM)로만** 둘로 쪼갬. 분위기 차이가 아니라 해석 이점이 없음
3. k=9·10은 NMI가 조금 높지만 실루엣이 낮고, k=10은 안정성이 0.647로 무너짐
- 실루엣 0.2대는 낮은 편이지만, 음악 특성은 경계 없이 연속적이라 생기는 자연스러운 현상 (발표 때 설명 필요)

### 5-4. K-means 학습과 군집 이름 (`train.py`)
- 표준화된 8개 피처로 `KMeans(n_clusters=6, n_init=10, random_state=42)`. `genres`는 입력에 넣지 않음
- **군집 번호 고정**: K-means 번호는 실행 환경에 따라 바뀔 수 있음. 그래서 군집 평균(원래 단위)을 보고 특징이 뚜렷한 순서로 이름을 찾고(`assign_names()`), 번호를 아래 표 순서로 바꿔 저장(`reorder_kmeans()`). 저장된 모델의 `predict()`도 이 번호를 돌려줌
  - 에너지 최저 → 고요한 연주곡 / 연주곡 비중 최고 → 비트 있는 연주곡 / 말소리 최고 → 리듬·랩 / 밝기 최고 → 밝고 신나는 댄스 / 어쿠스틱 최고 → 잔잔한 어쿠스틱 / 나머지 → 강렬하고 어두운

| 번호 | 이름 | 곡 수 | energy | valence | acoustic | instr | speech | 대표 장르 |
|---|---|---|---|---|---|---|---|---|
| 0 | 고요한 연주곡 | 5,685 | 0.16 | 0.19 | 0.88 | 0.78 | 0.05 | new-age, ambient, piano, classical |
| 1 | 잔잔한 어쿠스틱 | 16,310 | 0.38 | 0.39 | 0.68 | 0.03 | 0.05 | tango, cantopop, romance, acoustic |
| 2 | 밝고 신나는 댄스 | 22,876 | 0.73 | 0.71 | 0.23 | 0.02 | 0.06 | forro, salsa, samba, party |
| 3 | 리듬·랩 섞인 댄스 | 5,780 | 0.68 | 0.55 | 0.27 | 0.04 | 0.31 | j-dance, dancehall, funk |
| 4 | 비트 있는 연주곡 | 9,538 | 0.74 | 0.35 | 0.11 | 0.79 | 0.07 | minimal-techno, techno, study |
| 5 | 강렬하고 어두운 | 18,482 | 0.82 | 0.36 | 0.07 | 0.04 | 0.07 | metalcore, heavy-metal, grunge |

### 5-5. 평가 (`models/model_report.json`)
- 실루엣 **0.211**, Davies-Bouldin **1.387**, 안정성 ARI **0.998**
- **외부 검증**: 학습에 안 쓴 상황 장르가 어느 군집에 몰리는지 (상황 장르가 하나뿐인 곡만)

| 상황 장르 | 가장 많이 간 군집 | 비율 | 사전 실험(k=7) |
|---|---|---|---|
| sleep | 고요한 연주곡 | **90%** | 80% |
| party | 밝고 신나는 댄스 | **70%** | 66% |
| study | 비트 있는 연주곡 | 56% | 57% |
| chill | 잔잔한 어쿠스틱 | 44% | 38% |

- chill이 약한 건 chill 장르 자체가 여러 분위기를 섞고 있어서 (밝은 댄스 20%, 리듬·랩 12%, 고요한 연주곡 12%)

### 5-6. 최근접 이웃 (`models/nn_index.pkl`)
- `NearestNeighbors(metric="euclidean")`, 표준화 8차원 **전체에서** 검색. 군집 안으로 제한하지 않음 (경계 근처의 비슷한 곡을 놓치지 않게). 군집은 필터·추천 이유 설명에 사용
- 결과 인덱스 = `catalog.csv`의 행 번호
- 확인: "Someone Like You" → Let Her Go(0.33), 陀飛輪(0.37), Iris(0.38), 命運(0.39), Two(0.41) — 사전 실험과 같음
- ⚠️ 언어가 섞임 (영어 곡에 중국어 곡). 장르 필터·인기도 가중·아티스트 제한은 추천 엔진 파트에서 처리

### 5-7. 상황 참고 프로필 (`models/situation_profiles.json`)
- 모델이 아니라 통계. 상황 장르가 붙은 곡들의 특성 **중앙값**(`median`) + **대표점 3개**(`prototypes`)
- 사용자가 상황을 말하면 목표 벡터의 출발점으로 씀 (LLM 상식을 데이터로 보정)

| 상황 | 곡 수 | energy | valence | danceability | acoustic | instr | tempo |
|---|---|---|---|---|---|---|---|
| sleep | 364 | 0.04 | 0.06 | 0.17 | 0.97 | 0.86 | 79 |
| study | 994 | 0.40 | 0.38 | **0.70** | 0.57 | 0.87 | 92 |
| party | 790 | 0.91 | 0.71 | 0.68 | 0.05 | 0.00 | 132 |
| chill | 932 | 0.41 | 0.36 | 0.67 | 0.57 | 0.00 | 115 |

- 재밌는 점: study의 danceability가 높음 (로파이 비트). "공부 = 조용한 곡"이라는 상식과 다름 → 데이터로 보정하는 이유

**개선: 중앙값 1개 → 대표점 3개 (11/29)**
- 문제: 중앙값 하나로 가까운 곡 50개를 찾아보니 chill은 실제 chill 곡이 1%뿐 (무작위 0.6%와 비슷)
- 원인: 한 상황 안에 결이 다른 곡이 섞여 있음 (sleep = 피아노 + 자장가 + 앰비언트). 그 가운데 점은 어느 쪽과도 안 닮음
- 방법: 상황 곡들을 K-means(3개)로 다시 나눠 소군집별 중앙값을 대표점으로 저장. 추천할 때 소군집 비율만큼 나눠 뽑음 (`retrieve()`)
- 비교한 방법: 평균(중앙값보다 훨씬 나쁨), 피처 가중 거리(sleep만 오르고 party·chill 떨어짐), 대표점 2·3·4개 → **3개가 전체적으로 가장 좋음**
- 평가: 상황 곡을 반으로 나눠 절반으로 프로필을 만들고 나머지 절반을 맞히는지 (프로필 만든 곡은 후보에서 뺌, 5회 평균). `model_report.json`의 `situation_retrieval`

| 상위 50곡 중 실제 그 상황 곡 | sleep | study | party | chill |
|---|---|---|---|---|
| 무작위 | 0.2% | 0.6% | 0.5% | 0.6% |
| 중앙값 1개 | 32% | 38% | 11% | 1% |
| **대표점 3개** | **51%** | **44%** | **16%** | **4%** |

- chill은 R&B·팝 위주라 오디오 특성만으로는 일반 팝과 거의 구별이 안 됨 → 모델로 더 올리기 어려움. 대화형 피드백·장르 필터로 보완 (추천 엔진 파트)
- 사용법: `profiles["sleep"]["prototypes"]` = `[{"share": 0.45, "values": {...8개 피처}}, ...]` (share 큰 순)

### 5-8. catalog.csv
- `clean.csv` + `cluster_id`, `cluster_name`, `source`, `release_date`. **반드시 `load_catalog()`로 읽기** (직접 `read_csv`하면 제목이 "NA"인 곡이 빈 값으로 바뀜)
- 데이터셋 곡 78,671곡 `source="dataset"`(`release_date` 없음) + K-pop 추가곡 3,908곡 `source="reccobeats"`

### 5-9. 하지 않은 것 (발표 질문 대비)
- **K-means 라벨을 정답 삼아 분류 모델 학습 X.** 사전 실험에서 정확도 98.4%가 나왔지만 자기 결과를 다시 맞히는 순환 구조라 의미 없음
- **`genres`는 어떤 모델에도 입력으로 넣지 않음** (K-means: 사후 검증용 / 추천: 필터·표시용)
- 지도학습 상황 분류 모델은 제외 (라벨 4종뿐, 추천 구조상 필수 아님)

---

## 6. 모델 사용법 (다른 파트에 넘길 내용)

```python
import joblib
from machine_learning.data import load_catalog
from machine_learning.features import scale, level_to_value, level_range
from machine_learning.train import CLUSTER_NAMES, KMEANS_PATH, NN_PATH

cat = load_catalog()                        # 78,671곡 + cluster_id, cluster_name, source
level_to_value("energy", "low")             # 0.432
level_range("energy", "low")                # (0.256, 0.554)

target = {"danceability": .5, "energy": .43, "valence": .3, "acousticness": .7,
          "instrumentalness": .1, "speechiness": .04, "tempo": 100, "loudness": -9}
nn = joblib.load(NN_PATH)
dist, idx = nn.kneighbors(scale(target), n_neighbors=50)   # idx = cat의 행 번호
cat.iloc[idx[0]]

kmeans = joblib.load(KMEANS_PATH)
kmeans.predict(scale(new_tracks_df))        # 새 곡의 군집 번호 → CLUSTER_NAMES[번호]

# 상황 대표점으로 찾기 (중앙값 1개보다 적중률 높음)
import json, numpy as np, pandas as pd
from machine_learning.train import PROFILES_PATH, retrieve
p = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))["study"]["prototypes"]
X = scale(cat)                                # 앱에서는 한 번만 계산해 두기
protos = scale(pd.DataFrame([q["values"] for q in p]))
rows = retrieve(X, np.arange(len(cat)), protos, np.array([q["share"] for q in p]), n=50)
cat.iloc[rows]
```

### 단계가 일부만 있을 때 목표값 채우기 — `fill_target()` (12/1 추가)
AI는 사용자가 말한 피처만 단계를 고른다 ("잔잔한 노래" → `{"energy": "low"}` 하나). 나머지 7개를 **전체 곡 중앙값**으로 채우면 목표가 "에너지만 낮은 평범한 팝"(acousticness 0.18, loudness -7dB)이 돼서 댄스곡이 섞여 나온다.
`fill_target()`은 나머지를 **주어진 단계에 맞는 곡들의 중앙값**으로 채운다 (잔잔한 곡들은 실제로 acousticness↑·loudness↓).
```python
from machine_learning.features import fill_target
fill_target({"energy": "low"})
# {'danceability': 0.58, 'energy': 0.43, 'valence': 0.40, 'acousticness': 0.57,
#  'instrumentalness': 0.0, 'speechiness': 0.04, 'tempo': 117.0, 'loudness': -9.8}
```
- 준 단계는 `level_to_value()` 값 그대로, 단계 없으면 전체 중앙값, `None` 값은 무시, `slow`/`fast` 별칭 지원
- 조건을 동시에 만족하는 곡이 300곡 미만이면(예: energy very_high + acousticness very_high) 주어진 피처 기준 가장 가까운 300곡의 중앙값으로 대신
- 기준 곡은 `clean.csv`(scaler·단계값과 같은 기준), 처음 한 번 약 0.1초 이후 수 ms
- **추천 엔진 적용**: `recommendation/profile.py`의 `build_target_profile()`에서 `target = dict(_catalog_medians())` → `target = fill_target(levels)` 한 줄 (10장 ⑥)

추천 엔진(통합 브랜치)으로 같은 단계를 넣어 비교한 결과 (8곡):

| 단계 | 지금 (전체 중앙값) | `fill_target` |
|---|---|---|
| energy low ("잔잔한") | 밝고 신나는 댄스 6, 잔잔한 어쿠스틱 2 (Die For You, Lose Control…) | **잔잔한 어쿠스틱 8** |
| instrumentalness very_high ("가사 없는") | 비트 있는 연주곡 8 | **고요한 연주곡 7** (Nuvole Bianche, Novo Amor…) |
| tempo low + valence low ("느리고 어두운") | 강렬하고 어두운 7 (Good For You, Bleeding Love…) | **잔잔한 어쿠스틱 8** |
| energy very_high + valence high ("신나는") | 밝고 신나는 댄스 7 | 밝고 신나는 댄스 4, 강렬하고 어두운 4 (팝펑크·록 쪽) → 개선 없음, 파티는 상황 프로필(`situation="party"`)이 더 적합

### 예시 곡으로 추천 ("○○ 같은 곡") — `track_lookup.py`
```python
from machine_learning.track_lookup import lookup_track, similar_to_example

out = similar_to_example("Espresso", "Sabrina Carpenter", n=10)
out["lookup"]["status"]    # catalog / reccobeats / ambiguous / not_found / error
out["lookup"]["message"]   # 화면에 그대로 보여 줄 문구 (예: "...ReccoBeats에서 새로 분석한 값을 사용했어요.")
out["lookup"]["candidates"]  # ambiguous일 때 "이 곡 맞나요?" 후보 (아티스트를 안 준 경우)
out["tracks"]              # 비슷한 곡 (distance 순, 예시 곡 자신·다른 버전 제외). 못 찾으면 빈 표
```
- 순서: ① 카탈로그(데이터셋 + K-pop 추가곡, 제목 괄호 부분·대소문자 무시) → ② ReccoBeats 검색(흔한 제목이면 아티스트 곡 목록에서 재검색) → 특성값 → 저장된 K-means로 군집 판정 → ③ 없으면 `not_found`, 네트워크 오류면 `error` (둘 다 안내 문구 포함, 추천은 멈추지 않음)
- 속도: 카탈로그 0.1초 미만 / ReccoBeats 처음 2~8초, 같은 곡 두 번째부터 즉시 (캐시)
- ReccoBeats로 찾은 곡은 catalog에 저장하지 않음 (NN 인덱스를 다시 만들어야 해서)
- 아티스트 표기가 다르면 못 찾을 수 있음 (예: 'HUNTR/X'는 되지만 'Huntrix'는 안 됨) → not_found 안내로 사용자가 다시 입력

주의
- `scale()`은 저장된 scaler로 transform만 함 (scaler는 처음 한 번만 읽고 메모리에 둠). **scaler를 다시 fit하는 코드 금지** (`fit_scaler`는 train.py 전용)
- NN은 유클리드 거리. 추천 점수식(코사인 유사도·인기도 가중 등)은 추천 엔진에서 계산
- `train.py`의 `assign_names()`는 데이터가 바뀌어 이름 규칙이 안 맞으면 assert로 멈춤 → 군집 평균을 다시 보고 규칙 조정

---

## 7. 파일 지도

| 경로 | 내용 | git |
|---|---|---|
| `machine_learning/data.py` | 정제 규칙, `load_clean()`, `load_catalog()` | ✅ |
| `machine_learning/features.py` | `FEATURES`, `to_feature_frame()`, scaler, 단계→값 | ✅ |
| `machine_learning/k_search.py` | k 4~10 비교 실험 | ✅ |
| `machine_learning/train.py` | 모델·catalog 생성 | ✅ |
| `machine_learning/reccobeats.py` | ReccoBeats 호출 (캐시·재시도·429 대기) | ✅ |
| `machine_learning/add_kpop.py` | K-pop 아티스트 71명 수집·정제 → `extra_kpop.csv` | ✅ |
| `datasets/processed/extra_kpop.csv` | 추가곡 (API 다시 안 불러도 되게 저장소에 포함) | ✅ |
| `datasets/cache/reccobeats/` | API 응답 캐시 | ❌ |
| `machine_learning/track_lookup.py` | 예시 곡 찾기(`lookup_track`)·비슷한 곡(`similar_to_example`) | ✅ |
| `tests/` | ML 파트 테스트 37개 | ✅ |
| `datasets/processed/clean.csv`, `clean_steps.json` | 정제 결과, 단계별 곡 수 | ✅ |
| `datasets/raw/dataset.csv` | Kaggle 원본 | ❌ |
| `datasets/processed/catalog.csv` | clean + 군집 | ❌ (train으로 생성) |
| `models/scaler.pkl`, `kmeans.pkl`, `nn_index.pkl` | 모델 | ❌ (train으로 생성) |
| `models/cluster_names.json` | 군집 번호·이름·설명·평균 특성 | ❌ |
| `models/feature_levels.json` | 단계 → 값 표 | ❌ |
| `models/situation_profiles.json` | 상황별 특성 중앙값 + 대표점 3개 | ❌ |
| `models/model_report.json`, `k_search.json` | 평가 수치 (보고서·발표 자료용) | ❌ |
| `docs/데이터정제_모델계획.md` | 같은 내용의 발표·보고서용 정리본 | ✅ |

---

## 8. 아는 한계

- 실루엣 0.21 → 음악 특성은 연속적이라 군집 경계가 뚜렷하지 않음
- chill은 한 군집으로 44%만 모이고, 대표점으로 찾아도 적중률 4% (오디오 특성만으로는 일반 팝과 구별이 어려움)
- 비슷한 곡 검색에 언어가 섞임 (추천 엔진에서 필터)
- 데이터셋은 2022년 10월까지 → K-pop 3,908곡을 ReccoBeats로 보완. 추가곡 값은 스포티파이 원본과 완전한 검증 불가 (10장 ②)
- 추가곡은 K-pop·J-pop·한국 인디·한국 발라드만 → 최신 해외 팝은 여전히 2022년까지
- 같은 곡의 한글·영문 제목 버전이 따로 남은 경우가 있음 (예: 자우림 '스물다섯, 스물하나' / 'Twenty-five, twenty-one')
- Python 3.12가 아니면 고정한 버전이 설치 안 될 수 있음

---

## 9. 남은 결정

- [x] requirements 버전 고정 (11/29)
- [x] 파일명 오타 수정: `requrirements.txt` → `requirements.txt`, `.env .example` → `.env.example` (README에 적힌 이름에 맞춤, 11/29)
- [x] ReccoBeats 값 사용 여부: 데이터셋 곡은 원본 일치, 이후 곡은 검증 한계를 명시하고 사용 (11/30)
- [ ] 조현 님 정제 규칙 통합 시점: **현재 브랜치 먼저 merge → 이후 통합 PR**로 제안 (단톡방 합의 대기, 11/30)
- [ ] 강사님 확인: 비지도 K-means를 "ML 모델"로 인정하는지

---

## 10. 다음 할 일

### ① 모델 평가 (조현 님 노션의 "모델 평가" 단계와 합칠 부분)
- 이미 있는 것: `models/model_report.json` (실루엣·DB·안정성 ARI·상황 장르 → 군집 외부 검증·상황 적중률), `k_search.json`
- 그래프는 화면 파트 소관이 아니라 우리 확인용이라 저장소에 안 올림 (보고서·발표용 그림은 이 json으로 그리면 됨)
- 추가하면 좋은 것: 정제 전후 분포·상관 비교, 장르별 보존율 (조현 님 노션에 있음)

### ② ReccoBeats로 최신 K-pop 추가 — ✅ 완료 (11/30)
**API 확인 결과** (무료·키 불필요, 개인·상업 이용 허용, 저장 금지 조항 없음, 한도 수치 비공개)
- `GET /v1/audio-features?ids=<스포티파이 ID 쉼표>` → 스포티파이 ID 그대로 특성값 (20개씩 묶음)
- `/v1/artist/search`(3자 이상) → `/v1/artist/{id}/album`(releaseDate) → `/v1/album/{id}/track`
- 1초 미만 간격으로 수천 번 호출했는데 429 없음. 그래도 0.7초 대기·캐시 유지

**값 검증**
| 발매 시기 | 결과 |
|---|---|
| ~2022-10 (데이터셋 곡) | 100곡 비교 → 8개 피처 상관 1.000, 99% 일치 → 스포티파이 원본. **보정 불필요** |
| 2022-11~2023 | 공개 데이터(Most Streamed Spotify Songs 2023) 162곡과 비교 → 56% 일치. 나머지는 비교 데이터에 곡 ID가 없어 같은 이름의 다른 버전인지 확인 불가 |
| 2024-11 이후 | 스포티파이가 신규 앱에 오디오 특성 API 제공을 중단 → 원본을 확보할 수 없어 검증 불가 (ReccoBeats 자체 분석값) |

**수집** (`python -m machine_learning.add_kpop`, 처음 약 1시간, 이후 캐시로 수십 초)
- 아티스트 71명 (아이돌 2~5세대, 솔로, 발라드·밴드, 힙합·R&B), 아티스트당 최신 앨범 40개, 컴필레이션 제외
- 동명이인은 앨범이 가장 많은 쪽, 'IU'·'V'처럼 3자 미만 이름은 대표곡으로 검색
- 정제: 6,812 → 리믹스·인스트·다른 버전 제외 4,988 → 기존 데이터셋 곡 제외 4,773 → 중복 제거 3,971 → 길이·tempo·speechiness 기준(기존 정제와 동일) **3,908곡**, loudness -35 clip
- `genres=["k-pop"]`, `source="reccobeats"`, `release_date` 추가, explicit은 API에 없어 False

**모델과 합치기** (`train.py`)
- scaler·K-means는 데이터셋 곡으로만 학습 (그대로). 추가곡은 저장된 모델로 군집만 판정하고 catalog·NN 인덱스에 넣음 → 모델 지표는 안 바뀜
- 타당성 확인: 추가곡 군집 분포(밝고 신나는 댄스 52%, 강렬 21%, 잔잔 16%, 리듬·랩 8%)가 데이터셋 k-pop 장르 분포(52/14/24/9%)와 비슷
- 화면 배지: `source=="reccobeats"` → "🆕 ReccoBeats 분석"

**남은 것**: 배지·"최신곡 포함" 토글(UI). 예시 곡 실시간 조회는 `track_lookup.py`로 완료 (6장)

**장르 보강 (12/1)** — 사람들이 많이 찾는 장르 추가. 같은 스크립트(`add_kpop.py`의 `GENRE_GROUPS`), 같은 정제 기준
| 장르 | 아티스트 | 곡 | 붙는 genres | 군집 분포 상위 |
|---|---|---|---|---|
| J-pop | 34명 (YOASOBI, Kenshi Yonezu, Ado, Vaundy, King Gnu, Mrs. GREEN APPLE, ヨルシカ, back number…) | 1,422 | `j-pop` | 밝고 신나는 댄스 40%, 강렬하고 어두운 38% |
| 한국 인디 | 31명 (Silica Gel, SE SO NEON, The Black Skirts, ADOY, wave to earth, Lee Seung Yoon, Jaurim, Nell…) | 1,567 | `k-indie`, `indie` | 강렬 31%, 잔잔한 어쿠스틱 29%, 댄스 29% |
| 한국 발라드 | 27명 (Sung Si Kyung, Park Hyo Shin, Naul, Davichi, MeloMance, SG WANNABE, Kim Kwang Seok, Lee Moon Sae…) | 1,421 | `k-ballad` | **잔잔한 어쿠스틱 62%** |

- 한 아티스트가 여러 목록에 있으면 장르를 모두 붙임 (HYUKOH·Jannabi 등 → `k-pop`, `k-indie`, `indie`)
- `indie`는 기존 데이터셋 장르 이름과 같아서 추천 엔진의 "인디" 필터에 바로 걸림. **`k-ballad`는 엔진 장르 사전(`recommendation/preferences.py`)의 `"발라드": []`를 `["k-ballad"]`로 바꿔야 걸림** (추천 엔진 담당에게 전달)
- 이름 주의: 요루시카는 `ヨルシカ`, 이무진 `Lee Mujin`, 김범수 `Kim Bumsoo`로 검색해야 찾음. YB는 2글자라 검색 불가로 제외
- 아티스트당 최신 앨범 25개(K-pop은 40개). 처음 수집 약 1시간, 캐시가 있으면 수십 초
- 새 아티스트 전원 대표곡 확인: 아티스트 매칭 오류 없음 (동명이인은 앨범 수 많은 쪽)

### ③ PR 올리고 main에 merge (지금 할 일)
- 제목: "모델 개선 + 최신 K-pop 3,908곡 추가 + 예시 곡 찾기(ReccoBeats)", base `main` ← `feature/model-improvements`
- merge 후 팀원 전부 `pip install -r requirements.txt` → `python -m machine_learning.train` 한 번 실행 (catalog 86,324곡 확인)
- agent-service가 merge될 때 `requirements.txt` 충돌 → 우리 고정 목록에 `pydantic==<버전>` 한 줄 추가로 해결

### ④ 조현 님 정제 규칙 통합 (③ 이후, 새 브랜치 → 새 PR)
- 조현 님 노션: 78,022곡, 같은 곡 다른 버전 통합, 장르 합치기, 길이 30초 기준 등 → 우리 규칙(78,671곡, 1분~10분)과 차이 비교 후 넣을 규칙 합의
- 바꾸면 `data.py` → `python -m machine_learning.data` → `train` 순서로 다시 생성. **함수 이름·파일 형식은 그대로**라 다른 파트 코드 수정 불필요
- 다시 확인할 것: k 탐색 결과(k=6 유지 여부), 군집 이름, 대표점 적중률, `add_kpop.py` 정제 기준도 같은 규칙으로 맞추기, 테스트 수치

### ⑤ 추천 엔진에 예시 곡 찾기 연결 (추천 엔진 담당에게 전달)
- 지금 PR #3의 `recommendation/tools.py` `find_track()`은 카탈로그 안에서만 찾고 없으면 `None` → 데이터셋에 없는 곡은 추천 불가
- `machine_learning.track_lookup.lookup_track(title, artist)`을 쓰면 ReccoBeats까지 찾고, 못 찾으면 화면에 보여 줄 `message`를 돌려줌 (6장)
- 곡명·가수는 스포티파이 표기(영문)여야 찾음 → AI 파트가 "밤편지 / 아이유"를 "Through the Night / IU"로 바꿔 넘기는 방식 협의 필요
- 12/1 통합 브랜치 확인: gpt-5.5는 "밤편지 같은 곡"을 `find_similar_tracks`로 잘 보내지만 `{"track_name": "밤편지", "artist": "아이유"}` 한글로 넘겨서 0곡 → 영문 표기 변환 필요 (영문으로 넣으면 카탈로그에서 바로 찾음)

### ⑥ 통합 앱 테스트에서 찾은 연결 문제 (12/1, 다른 파트에 전달)
| 문제 | 원인 | 고칠 곳 |
|---|---|---|
| "잔잔한" 요청에 댄스곡 섞임 | AI가 energy만 주고 엔진이 나머지를 전체 중앙값으로 채움 | `recommendation/profile.py` → `fill_target(levels)` 사용 (6장) |
| 상황(study 등)을 말해도 반영 안 됨 | `agent/tools.py`가 `reference_situation`을 엔진에 안 넘김 | `recommendation.safe.recommend_playlist(levels, situation=profile.reference_situation)`로 호출 → 공부 요청이 로파이 연주곡 6/6으로 바뀌는 것 확인 |
| gpt-4o-mini에서 "추천 이유 JSON 형식 아님" 오류 | `reason_generator.py`가 JSON 형식을 강제하지 않음 | `text={"format": {"type": "json_object"}}` + 입력에 "JSON" 단어 → 3/3 성공 확인. gpt-4.1-mini·gpt-5.5는 그대로도 정상 |
| "추천곡 ID 또는 순서가 일치하지 않습니다" | 모델이 곡별 이유 순서를 섞거나 중복 (4.1-mini에서 밤편지 요청 4/4 실패) | `validate_reasons`를 track_id 매칭 + 빠진 곡 기본 문구로. gpt-5.5는 순서 지킴 |

---

## 11. 규칙
- API 키는 `.env`에만. 절대 커밋 금지, 채팅에 평문 공유 금지
- 음원은 사용자가 직접 올린 파일만 분석
- 작업은 브랜치 → PR → 확인 후 merge (3장)

## 12. 참고
- 정리본(노션): https://clammy-manatee-598.notion.site/4261d13a3f7e81208c48e4104d9b2ad4
- 첫 PR: https://github.com/eunnzy/mind_list/pull/1
- 현재 작업 브랜치: https://github.com/eunnzy/mind_list/tree/feature/model-improvements
- 추천 엔진 PR: https://github.com/eunnzy/mind_list/pull/3
- ReccoBeats API: https://api.reccobeats.com/v1 (사이트 https://reccobeats.com)

## 13. 작업 기록
| 날짜 | 누가 | 한 일 |
|---|---|---|
| 11/27 | 현명준 | 정제 구현·테스트 15개, 백색소음 판정 규칙 확정 |
| 11/28 | 현명준 | clean.csv 형식으로 변경, 팀 저장소 구조로 이동, PR #1 |
| 11/28 | 현명준 | features.py, k 탐색(k=7 → k=6 변경), train.py(K-means·NN·상황 프로필·catalog), 테스트 8개, HANDOFF 단일 문서화 |
| 11/29 | 현명준 | requirements 버전 고정·파일명 수정, instrumentalness 단계값 수정, 상황 대표점 3개(적중률 개선), scaler 캐시, 테스트 3개 |
| 11/30 | 현명준 | ReccoBeats API 검증(원본 일치·2023년 56%), K-pop 3,908곡 추가(reccobeats.py·add_kpop.py), train에 추가곡 합치기, 예시 곡 조회(track_lookup.py), 'NA' 제목 곡 읽기 오류 수정, 테스트 5개 |
| 11/30 | 현명준 | 최신 main 충돌 확인(없음), 팀 브랜치 점검(추천 엔진과 합쳐 테스트 101개 통과, agent-service와 requirements 충돌), merge 후 조현 님 정제 통합 순서 제안, HANDOFF 갱신 |
| 12/1 | 현명준 | 통합 브랜치 실제 실행 점검(모델별 비교, 연결 문제 4개 정리 → 10장 ⑥), `fill_target()` 조건부 중앙값 추가(잔잔한 요청 댄스 6/8 → 어쿠스틱 8/8), 테스트 4개 |
| 12/1 | 현명준 | 장르 보강: J-pop 1,422·한국 인디 1,567·한국 발라드 1,421곡 추가 (`add_kpop.py` 장르 그룹화, 곡별 genres), catalog 86,324곡, 테스트 2개 |
