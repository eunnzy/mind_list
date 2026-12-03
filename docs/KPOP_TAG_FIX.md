# 원본 k-pop 태그 정리 (`machine_learning/genre_fix.py`)

## 1. 문제

Kaggle 원본 데이터의 `k-pop` 플레이리스트에 **인도 영화음악(타밀·칸나다·힌디 등)이 대량으로 섞여 있다.**
원본에서 k-pop 태그가 붙은 899곡 중 약 450곡이 인도 곡이다
(Yuvan Shankar Raja, Arijit Singh, Jubin Nautiyal, Ilaiyaraaja 등).

그대로 두면:
- "K-pop 추천해줘", "공부할 때 듣는 K-pop"에 인도 곡이 나온다 (앱에서 확인: Jubin Nautiyal "Shri Krishna Govind Hare Murari")
- 음악권 판정에서 인도 가수가 '한국'으로 잡혀, 유사곡의 같은 음악권 가산점이 틀어진다

## 2. 규칙

데이터셋 곡 중 k-pop 태그가 있는 곡을 하나씩 본다.

| 순서 | 조건 | 결과 |
|---|---|---|
| 1 | 제목·가수·앨범에 한글 / 가수가 ReccoBeats로 직접 모은 한국 장르 곡(`extra_*.csv`)의 가수 | **유지** |
| 2 | 제목이 인도 영화음악 형식 `(From "영화")` / k-pop을 뺀 장르(그 가수의 다른 곡 포함)의 절반 이상이 한 비한국 음악권(인도·라틴 …) | **k-pop 태그 제거** |
| 3 | 2에서 태그를 뗀 곡의 가수와 함께 부른 곡 (더 늘지 않을 때까지 반복) | **k-pop 태그 제거** |
| 4 | 그 밖 (근거 없음) | **유지** |

- 근거가 없으면 떼지 않는다. 진짜 K-pop(Kep1er, iKON, LOONA …)이 원본에서 k-pop 태그만 있는 경우가 많아서다
- 다른 장르는 그대로 둔다. k-pop만 있던 곡은 장르가 빈 목록이 된다 (음악권은 판정하지 않음 → 가산점 없음)
- `clean.csv`는 바꾸지 않는다. `train.py`가 카탈로그를 만들 때 적용한다 → **pull 후 `python -m machine_learning.train`만 다시 실행**

## 3. 결과

| | 전 | 후 |
|---|---|---|
| 원본 데이터셋의 k-pop 태그 곡 | 899 | 447 (452곡 제거) |
| 카탈로그 전체 k-pop 태그 곡 | 4,807 | 4,355 |
| 음악권: Jubin Nautiyal, Arijit Singh, Yuvan Shankar Raja | 한국 | 인도 |

제거된 곡의 가수 상위: Yuvan Shankar Raja 157곡, Alka Yagnik 63, Jubin Nautiyal 53, Ilaiyaraaja 40, Anuradha Paudwal 38.

## 4. 남은 한계

- **근거가 없어 남은 비한국 곡 약 20곡**: 다른 장르 정보도, 함께 부른 가수도 없는 인도 가수(All Ok, Raghu Dixit,
  Anupam Roy, T. M. Soundararajan 등)와 일부 외국 곡(Izzamuzzic, Tech N9ne 등). 가수 이름만으로는 구분할 근거가 없다
- **ReccoBeats로 모은 K-pop의 협업곡**: K-pop 가수의 곡 목록에서 모았기 때문에 외국 가수와의 협업곡이
  k-pop으로 들어가 있고, 그 외국 가수가 '한국'으로 판정될 수 있다 (예: Jack Harlow). 이번 정리 대상(원본 데이터셋)이 아니다

## 5. 테스트

```
python -m pytest tests/test_genre_fix.py -q
```
인도 영화음악 제목·다른 음악권 장르면 제거, 한글·한국 가수면 유지, 근거 없으면 유지, 함께 부른 가수로 여러 단계 전파,
원본 표는 바뀌지 않음, 장르가 빈 곡도 CSV 저장·읽기 후 빈 목록.
