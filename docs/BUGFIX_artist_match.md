# 아티스트 이름 오인 버그 수정

## 증상

`lookup_track("NO RETURN", "I.N")`이 I.N의 곡이 아니라 다른 아티스트의 연주곡(Kostas Christides · Minos Matsas)을 찾아
"고요한 연주곡"으로 판정했다. 특정 아티스트 곡을 추천하는 과정에서 잘못 검색될 수 있고, 유사곡 추천에서 기준 곡을 잘못 잡으면 전혀 다른 분위기의 곡이 추천되는 문제가 있다.

## 원인

아티스트를 **부분 문자열**로 비교했다. `norm()`함수의 동작에서 기호 · 띄어쓰기를 지워서 `I.N` → `"in"`이 되고, `"in"`이 들어간 이름이 모두 통과한다.

## 1차 수정

1차 수정은 "3자 이하 이름은 정확히 일치, 4자 이상은 부분 일치 허용"이었다. 카탈로그 실제 이름으로 재검토한 결과
4자 이상에서도 오인이 남았다.

| 찾는 이름 | 1차 수정에서도 걸린 다른 아티스트                 |
| --------- | ------------------------------------------------- |
| cold      | Coldplay (반대로 Coldplay로 찾으면 Cold)          |
| Play      | Coldplay                                          |
| LISA      | Ali Sasha, Annalisa, Mona Lisa Twins 등 30명      |
| Rain      | Animal Trainer, Babe Rainbow, Brainwave… 등 61명 |
| SUGA      | Milk & Sugar, Sugar Candy Mountain 등 12명        |

글자 수 기준으로는 길이와 상관없이 겹치는 이름(Coldplay ↔ Cold Cave)을 막을 수 없다.

협업 표기(`&`, `x`, `,`)로 나눠 비교하는 방법도 검토했지만, 구분자가 들어간 이름 553개 중 대부분이
**하나의 그룹 이름**(Above & Beyond, Simon & Garfunkel)이라 나누면 "Beyond", "Simon"이 새로 오인된다.
한국으로 따지면 **장기하와 아이들**이 **장기하**, **아이들**로 분리된 것이다.
Spotify 데이터는 협업곡 아티스트를 이미 나눠 준다(카탈로그 `;`, ReccoBeats 목록).

## 2차 수정 (현재)

**목록의 각 아티스트와 정확히 같을 때만 일치. 부분 일치 없음.**
예전 부분 일치가 우연히 잡아 주던 표기 차이 두 가지는 비교 키에서 처리한다.
다만, 앞에 The를 붙이거나 특수한 악센트 글자는 함수에서 처리하도록 했다.

| 표기 차이              | 처리             |
| ---------------------- | ---------------- |
| The Beatles ↔ Beatles | 앞의 "The " 무시 |
| Beyoncé ↔ Beyonce    | 악센트 무시      |

표기가 완전히 다른 같은 사람(아이유 ↔ IU, Jennie ↔ Jennie Kim)은 이 함수가 아니라 **별칭 표**에서 처리한다.

## 고친 곳

### `machine_learning/track_lookup.py`

```python
def artist_key(name) -> str:
    """아티스트 비교용 키: 악센트(é→e)·앞의 The·기호·대소문자·띄어쓰기 무시."""
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"^\s*the\s+", "", s, flags=re.IGNORECASE)
    return norm(s)


def artist_matches(names, artist) -> bool:
    if not artist:
        return True
    a = artist_key(artist)
    return not a or any(a == artist_key(x) for x in names)
```

- `_catalog()`의 미리 계산한 `_artists`, `_from_reccobeats`, `similar_tracks`의 같은 곡 판정도 `norm` 대신 `artist_key` 사용
  (미리 `norm`으로 바꿔 두면 띄어쓰기가 사라져 "The " 제거가 적용되지 않음)

### `recommendation/tools.py` — `find_track`

유사곡 추천의 카탈로그 검색도 `artist_matches` 사용 (1차 수정과 같음).

### `tests/test_artist_match.py`

- 일치: 기호·대소문자, 협업곡(목록으로 나뉜 경우), The Beatles ↔ Beatles, Beyoncé ↔ Beyonce, 그룹 이름 전체
- 불일치: I.N ↔ Minos/Cousins/Inside Tracks, IU ↔ Fiumara, V ↔ Vaundy, **cold ↔ Coldplay (양방향), Play ↔ Coldplay,
  LISA ↔ Ali Sasha, Rain ↔ Animal Trainer, Beyond ↔ Above & Beyond, Simon ↔ Simon & Garfunkel**
- ReccoBeats 검색: 다른 아티스트만 있으면 아무것도 고르지 않음 / Coldplay로 찾을 때 Cold·Cold War Kids 제외
- 카탈로그: "Beatles"로 Hey Jude(The Beatles) 찾기
- 유사곡 카탈로그 검색: IU로 찾을 때 Pietro Fiumara 제외

## 바뀌는 동작

- 이름 일부만으로는 찾을 수 없다. 예: "Jennie"로 "Jennie Kim", "Childish Gambino"로 "Childish Gambino & Kali Uchis"(한 칸 표기)
  → 별칭 표로 보완
- 실제 카탈로그 조회 확인: Adele, IU, BTS, NewJeans, Coldplay, Beatles(→ The Beatles) 모두 정상

## 확인

```
python -m pytest tests/test_artist_match.py tests/test_track_lookup.py tests/test_tools.py -q
```

OpenAI 호출 테스트를 뺀 전체 152개 통과.
