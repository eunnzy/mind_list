# 아티스트 이름 오인 버그 수정

## 증상
`lookup_track("NO RETURN", "I.N")`이 I.N의 곡이 아니라 다른 아티스트의 연주곡(Kostas Christides · Minos Matsas)을 찾아
"고요한 연주곡"으로 판정했다. 유사곡 추천에서 기준 곡을 잘못 잡으면 전혀 다른 분위기의 곡이 추천된다.

## 원인
아티스트를 **부분 문자열**로 비교했다. `norm()`이 기호·띄어쓰기를 지우면 `I.N` → `"in"`이 되고, `"in"`이 들어간 이름이 모두 통과한다.

## 1차 수정 → 재검토에서 남은 문제
1차 수정은 "3자 이하 이름은 정확히 일치, 4자 이상은 부분 일치 허용"이었다. 카탈로그 실제 이름으로 재검토한 결과
4자 이상에서도 오인이 남았다.

| 찾는 이름 | 1차 수정에서도 걸린 다른 아티스트 |
|---|---|
| cold | Coldplay (반대로 Coldplay로 찾으면 Cold) |
| Play | Coldplay |
| LISA | Ali Sasha, Annalisa, Mona Lisa Twins 등 30명 |
| Rain | Animal Trainer, Babe Rainbow, Brainwave… 등 61명 |
| SUGA | Milk & Sugar, Sugar Candy Mountain 등 12명 |

글자 수 기준으로는 길이와 상관없이 겹치는 이름(Coldplay ↔ Cold Cave)을 막을 수 없다.

협업 표기(`&`, `x`, `,`)로 나눠 비교하는 방법도 검토했지만, 구분자가 들어간 이름 553개 중 대부분이
**하나의 그룹 이름**(Above & Beyond, Simon & Garfunkel)이라 나누면 "Beyond", "Simon"이 새로 오인된다.
Spotify 데이터는 협업곡 아티스트를 이미 나눠 준다(카탈로그 `;`, ReccoBeats 목록).

## 2차 수정
**목록의 각 아티스트와 정확히 같을 때만 일치. 부분 일치 없음.**
예전 부분 일치가 우연히 잡아 주던 표기 차이 두 가지는 비교 키에서 처리한다.

| 표기 차이 | 처리 |
|---|---|
| The Beatles ↔ Beatles | 앞의 "The " 무시 |
| Beyoncé ↔ Beyonce | 악센트 무시 |

표기가 완전히 다른 같은 사람(아이유 ↔ IU, Jennie ↔ Jennie Kim)은 이 함수가 아니라 **별칭 표**에서 처리한다.

## 2차 수정 → 재검토에서 남은 문제
표기를 정리하는 비교 키(`artist_key`)가 **서로 다른 아티스트를 같은 키로 합치는** 경우가 있었다.

| 같은 키가 된 표기 | 실제 |
|---|---|
| ROSÉ ↔ The Rose | BLACKPINK 로제 ↔ K-밴드 더 로즈 (다른 아티스트) |
| HIM ↔ The Him | 핀란드 록밴드 ↔ 네덜란드 DJ (다른 아티스트) |
| A\*M\*E ↔ Âme | 영국 가수 ↔ 독일 DJ 듀오 (다른 아티스트) |

카탈로그에서 이렇게 합쳐지는 표기 묶음은 33개, 그중 같은 제목 곡까지 있는 경우는 3건(같은 악단의 Tipica/Típica 표기)뿐이라
카탈로그 안의 실제 위험은 작다. 검색 범위가 넓은 **ReccoBeats 조회**에서 생길 수 있다.

## 3차 수정 (최종): 표기가 정확히 같은 곡 우선
일치를 두 단계로 나누고, 같은 제목 후보가 여럿이면 **더 정확한 단계의 후보만** 남긴다.

| 단계 | 기준 | 예 |
|---|---|---|
| 2 (표기 일치) | 대소문자·띄어쓰기·기호만 무시 | ROSÉ = Rosé, HEIZE = Heize |
| 1 (느슨한 일치) | 악센트·앞의 The까지 무시 | Beatles = The Beatles, Beyonce = Beyoncé |
| 0 (불일치) | 부분 일치는 여전히 없음 | I.N ≠ Minos, cold ≠ Coldplay |

- "ROSÉ"로 찾으면 ROSÉ 곡(2단계)이 있으니 The Rose 곡(1단계)은 후보에서 빠진다
- "Beatles"로 찾으면 2단계 후보가 없으니 1단계로 The Beatles를 찾는다
- "Rose"로 찾으면 둘 다 1단계 → 두 곡 모두 후보 → `lookup_track`은 "어떤 곡인지" 되묻는다(ambiguous)

## 고친 곳

### `machine_learning/track_lookup.py`
```python
def artist_key(name) -> str:
    """아티스트 비교용 키: 악센트(é→e)·앞의 The·기호·대소문자·띄어쓰기 무시."""
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"^\s*the\s+", "", s, flags=re.IGNORECASE)
    return norm(s)


def artist_match_level(names, artist) -> int:      # 3차: 2 표기 일치 / 1 느슨한 일치 / 0 불일치
    if not artist or not artist_key(artist):
        return 2
    if any(norm(x) == norm(artist) for x in names):
        return 2
    if any(artist_key(x) == artist_key(artist) for x in names):
        return 1
    return 0


def artist_matches(names, artist) -> bool:
    return artist_match_level(names, artist) > 0


def keep_best_artist_matches(items, names_of, artist) -> list:   # 3차: 가장 정확한 단계의 후보만
    levels = [artist_match_level(names_of(item), artist) for item in items]
    best = max(levels, default=0)
    return [item for item, level in zip(items, levels) if best and level == best]
```
- `_from_catalog`, `_from_reccobeats`가 `keep_best_artist_matches`로 후보를 고른다 (3차)
- 유사곡의 "같은 곡 제외" 판정은 `artist_key` 사용 (넓게 제외해도 문제없음)
- 미리 계산한 `_artists`도 `artist_key` 사용 (미리 `norm`으로 바꿔 두면 띄어쓰기가 사라져 "The " 제거가 안 됨)

### `recommendation/tools.py` — `find_track`
유사곡 추천의 카탈로그 검색도 `keep_best_artist_matches` 사용 (인기도가 더 높아도 표기가 다른 아티스트 곡은 고르지 않음).

### `tests/test_artist_match.py`
- 일치: 기호·대소문자, 협업곡(목록으로 나뉜 경우), The Beatles ↔ Beatles, Beyoncé ↔ Beyonce, 그룹 이름 전체
- 불일치: I.N ↔ Minos/Cousins/Inside Tracks, IU ↔ Fiumara, V ↔ Vaundy, **cold ↔ Coldplay (양방향), Play ↔ Coldplay,
  LISA ↔ Ali Sasha, Rain ↔ Animal Trainer, Beyond ↔ Above & Beyond, Simon ↔ Simon & Garfunkel**
- ReccoBeats 검색: 다른 아티스트만 있으면 아무것도 고르지 않음 / Coldplay로 찾을 때 Cold·Cold War Kids 제외
- 카탈로그: "Beatles"로 Hey Jude(The Beatles) 찾기
- 유사곡 카탈로그 검색: IU로 찾을 때 Pietro Fiumara 제외
- (3차) 일치 단계: ROSÉ=Rosé(2), The Rose↔ROSÉ(1), Coldplay↔cold(0)
- (3차) ReccoBeats: 같은 제목의 ROSÉ·The Rose 곡 중 입력한 표기만 / "Rose"는 둘 다 후보
- (3차) 유사곡 기준 곡: 인기도가 더 높은 The Rose 곡보다 ROSÉ 곡
- (3차) 카탈로그 실제 사례: Orquesta Tipica/Típica Porteña 각 표기 그대로 선택

## 남은 한계
- 이름 일부만으로는 찾을 수 없다. 예: "Jennie"로 "Jennie Kim", "Childish Gambino"로 "Childish Gambino & Kali Uchis"(한 칸 표기)
  → 별칭 표로 보완
- 같은 사람의 다른 표기: 비 ↔ Rain, 태양 ↔ TAEYANG(카탈로그에 따로 등록), 지민 솔로 ↔ BTS → 별칭 표 몫
- 이름이 완전히 같은 다른 아티스트는 구별할 수 없다 (인기도가 높은 곡 선택)
- 표기가 정확히 같은 후보가 없을 때는 1단계(느슨한 일치)로 찾으므로, ROSÉ 곡이 아예 없고 The Rose에만 같은 제목이 있으면
  "ROSÉ"로 찾아도 The Rose 곡이 잡힌다
- 협업이 한 칸에 합쳐진 표기(예: `현식(BTOB) & 승연(UNIQ)`)는 멤버 이름으로 찾을 수 없다 (드묾)
- 실제 카탈로그 조회 확인: Adele, IU, BTS, NewJeans, Coldplay, Beatles(→ The Beatles) 모두 정상

## 확인
```
python -m pytest tests/test_artist_match.py tests/test_track_lookup.py tests/test_tools.py -q
```
OpenAI 호출 테스트를 뺀 전체 175개 통과 (3차 수정 기준).
