# 음악권(언어·지역) 판정 (`machine_learning/music_region.py`) 사용법

> 유사곡 추천에서 **기준 곡과 같은 음악권(한국·일본·라틴 …)의 곡을 우선**하기 위한 함수 (A파트 제공).
> 추천 엔진(B파트) `find_similar_tracks`에 가산점 몇 줄을 넣으면 적용된다.

## 1. 왜 필요한가

유사곡은 특성값 8개의 거리만 본다. 그래서 분위기 숫자가 비슷하면 언어·지역이 전혀 다른 곡이 섞인다.

`Lady Gaga · Bruno Mars - Die With A Smile 같은 노래` → 말레이시아 성가, 대만 밴드, 칸토팝, 일본 애니송 … (같은 음악권 3/10)

### 장르가 아니라 음악권인 이유

| 확인한 사실                                                                                                               | 결론                                                                  |
| ------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| ReccoBeats API에는 장르 항목이 없다 (아티스트 = `id`, `name`, `href`뿐)                                             | 카탈로그에서 빌려 와야 한다                                           |
| 데이터셋 장르는 곡 스타일이 아니라 **수집한 스포티파이 장르 플레이리스트 이름**이다 (Bruno Mars 발라드도 `dance`) | 곡 스타일 판단에는 부정확 → 스타일은 특성값 8개에 맡긴다             |
| 장르 태그는 음악권은 잘 구분한다 (`k-pop`, `j-pop`, `brazil`, `indian` …)                                        | **음악권**으로 묶어서 쓴다                                      |
| 가수가 여러 장르를 해도 음악권은 거의 바뀌지 않는다 (Lady Gaga 댄스·재즈 → 영미, 임영웅 트로트·발라드 → 한국)         | ReccoBeats 곡은 **같은 가수의 카탈로그 곡**에서 음악권을 빌린다 |

## 2. 음악권

| 음악권                    | 장르                                                                                          | 카탈로그 비율 |
| ------------------------- | --------------------------------------------------------------------------------------------- | ------------- |
| `korean` 한국           | k-pop, k-indie, k-ballad, trot                                                                | 8.2%          |
| `japanese` 일본         | j-pop, j-rock, j-idol, j-dance, anime                                                         | 6.2%          |
| `chinese` 중화권        | cantopop, mandopop                                                                            | 2.1%          |
| `indian` 인도           | indian, pop-film                                                                              | 2.1%          |
| `latin` 라틴·브라질    | latin, latino, reggaeton, salsa, tango, spanish, brazil, mpb, sertanejo, pagode, samba, forro | 10.2%         |
| `european` 유럽(비영어) | french, german, swedish, romance(러시아 로망스)                                               | 3.9%          |
| `world` 기타 세계       | turkish, iranian, malay, world-music, afrobeat                                                | 5.4%          |
| `global` 영미·글로벌   | 그 밖의 모든 장르 (pop, rock, dance, jazz, classical …)                                      | 61.9%         |

- 곡: 지역 장르가 하나라도 있으면 그 음악권 (`k-pop` + `pop` → 한국)
- 가수: 그 가수 곡의 **절반 이상**이 같은 음악권이면 그 음악권, 아니면 global
  (Lady Gaga: 영미 20곡 · german 태그 8곡 → global)

## 3. 함수

```python
from machine_learning.music_region import seed_region, regions_of, REGION_NAMES

seed_region({"genres": [], "artists": "Lady Gaga;Bruno Mars"})   # ("global", "artist")  ReccoBeats 곡
seed_region({"genres": ["k-pop"], "artists": "IU"})              # ("korean", "genres")  카탈로그 곡
seed_region({"genres": [], "artists": "Nobody"})                 # (None, "unknown")     정할 수 없음
regions_of(catalog_df)                                           # 곡마다 음악권 (Series)
```

| 함수                     | 내용                                                                                                       |
| ------------------------ | ---------------------------------------------------------------------------------------------------------- |
| `seed_region(track)`   | 기준 곡의 `(음악권, 출처)`. 출처 `genres`(곡 장르) / `artist`(같은 가수의 카탈로그 곡) / `unknown` |
| `regions_of(df)`       | 곡 표의 곡마다 음악권. 후보 곡에 쓴다                                                                      |
| `track_region(genres)` | 장르 목록 → 음악권                                                                                        |
| `artist_region(name)`  | 가수 → 음악권 (카탈로그에 없으면 None)                                                                    |

`seed_region`은 카탈로그 곡(`pandas.Series`)과 `lookup_track` 결과(dict) 모두 받는다. 협업곡은 참여 가수 중 한 명이라도 지역 음악권이면 그쪽(ROSÉ · Bruno Mars → 한국).

## 4. B파트 연결 방법 (`recommendation/tools.py` `find_similar_tracks`)

```python
from machine_learning.music_region import regions_of, seed_region

REGION_BONUS = 0.05   # 같은 음악권 곡 가산점 (근거: models/region_eval.json)

    # 기준 곡(seed_row)을 정한 뒤
    seed_reg, _ = seed_region(seed_row)

    # 1) NN 검색 후 similarity 계산 바로 다음
    neighbors["similarity"] = 1.0 / (1.0 + neighbors["distance"])
    if seed_reg is not None and REGION_BONUS:
        bonus = REGION_BONUS * (regions_of(neighbors) == seed_reg)
        neighbors = (neighbors.assign(_score=neighbors["similarity"] + bonus)
                     .sort_values("_score", ascending=False, kind="stable"))
```

- 결과의 `similarity` 값은 그대로 두고 **순서만** 바뀐다 (화면·추천 이유에 쓰는 값 변화 없음)
- 음악권을 정할 수 없으면(`None`) 기존과 똑같이 동작한다
- `REGION_BONUS = 0`이면 기존과 같다

## 5. 효과

- 확인 : `python -m machine_learning.eval_region`

카탈로그 곡 1,000곡을 기준 곡으로, `find_similar_tracks`와 같은 순서(이웃 200곡 → 같은 곡 제외 → 점수 정렬 → 아티스트당 2곡)로 유사곡 10곡을 골랐다.

| 가산점                | 같은 음악권     | 분위기 차이 (작을수록 좋음) | 평균 유사도 |
| --------------------- | --------------- | --------------------------- | ----------- |
| 0 (지금)              | 49.7%           | 0.041                       | 0.660       |
| **0.05 (추천)** | **69.5%** | **0.041**             | 0.655       |
| 0.1                   | 84.3%           | 0.044                       | 0.644       |
| 0.2                   | 95.3%           | 0.047                       | 0.630       |

- 0.05: 같은 음악권이 **1.4배**, 분위기 차이는 **그대로**, 유사도는 0.8%만 낮아진다
- 지역 음악권에서 효과가 크다 (가산점 0 → 0.05): 한국 24% → 50%, 일본 15% → 34%, 라틴 34% → 56%, 중화권 10% → 27%
- **ReccoBeats 곡처럼** 장르를 지우고 가수로만 음악권을 정해도 거의 같다: 49.7% → 67.5%
  (기준 곡의 94%가 같은 가수의 다른 카탈로그 곡으로 음악권을 정할 수 있었음)

위 4번 코드를 실제 `find_similar_tracks`에 넣어 확인한 예 (유사곡 10곡 중 같은 음악권 곡):

| 기준 곡                                                    | 음악권                     | 가산점 0 → 0.05 |
| ---------------------------------------------------------- | -------------------------- | ---------------- |
| IU - Blueming                                              | 한국                       | 4 → **9** |
| Luis Fonsi - Despacito                                     | 라틴                       | 4 → **8** |
| Coldplay - Yellow                                          | 영미·글로벌               | 6 → 8           |
| Lady Gaga · Bruno Mars - Die With A Smile (ReccoBeats 곡) | 영미·글로벌 (가수로 추정) | 3 → **9** |

0.1부터는 분위기 차이가 커지기 시작해서 0.05를 추천한다. 다른 언어의 곡이 완전히 빠지지 않을 정도의 약한 가산점이다.

## 6. 한계

- **일반 장르만 붙은 곡의 언어는 알 수 없다.** 인도 영화음악인데 `pop`만 붙은 곡, 아르헨티나 밴드인데 `alt-rock`만 붙은 곡은 global로 본다
  (Die With A Smile 결과의 "Shiddat Title Track", "Cicatriz"). global은 "영어"가 아니라 "언어를 알 수 없는 일반 장르"에 가깝다
- 카탈로그에 곡이 하나도 없는 가수(신인 등)의 ReccoBeats 곡은 음악권을 정할 수 없다 → 가산점 없이 기존 동작
- 같은 음악권이 사용자가 원하는 결과라는 보장은 없다 (일부러 다른 나라 음악을 찾는 경우). 그래서 약한 가산점으로 둔다
- 평가 지표의 "같은 음악권"도 장르 태그로 판정하므로 위의 첫 번째 한계를 그대로 갖는다

## 7. 테스트

```
python -m pytest tests/test_music_region.py -q
```

음악권 규칙(지역 장르 우선, 가수 절반 기준, 협업곡), 실제 가수(Lady Gaga · Bruno Mars → global, IU → 한국, Ado → 일본, Bad Bunny → 라틴),
알 수 없는 가수, 평가의 "기준 곡 자신 제외" 처리.
