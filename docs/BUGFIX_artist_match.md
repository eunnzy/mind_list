# 아티스트 이름 오인 버그 수정

## 증상

`lookup_track("NO RETURN", "I.N")`이 I.N의 곡이 아니라 다른 아티스트의 연주곡(Kostas Christides · Minos Matsas)을 찾아
"고요한 연주곡"으로 판정했다. 유사곡 추천에서 기준 곡을 잘못 잡으면 전혀 다른 분위기의 곡이 추천된다.

## 원인

아티스트를 **부분 문자열**로 비교했다. 기호를 지우면 `I.N` → `"in"`이 되고, `"in"`이 들어간 이름이 모두 통과한다.

| 찾는 이름    | 잘못 일치한 이름                                                        |
| ------------ | ----------------------------------------------------------------------- |
| I.N (`in`) | M**in**os Matsas, Mark Cous**in**s, **In**side Tracks |
| IU (`iu`)  | Pietro F**iu**mara                                                |
| V (`v`)    | **V**aundy (반대로 Vaundy를 찾으면 V도 일치)                      |

## 고친 곳

### 1. `machine_learning/track_lookup.py` — `_artist_ok` (약 69행)

카탈로그 조회(`_from_catalog`)와 ReccoBeats 조회(`_from_reccobeats`)가 모두 이 함수를 쓴다.

```python
# 기존
def _artist_ok(artists, artist):
    if not artist:
        return True
    a = norm(artist)
    return any(a == x or a in x or x in a for x in artists)
```

```python
# 수정
MIN_PARTIAL_LEN = 4

def artist_matches(names, artist):
    if not artist:
        return True
    a = norm(artist)
    if not a:
        return True
    for x in map(norm, names):
        if a == x:                                    # 정확히 같으면 일치
            return True
        if min(len(a), len(x)) >= MIN_PARTIAL_LEN and (a in x or x in a):
            return True                               # 부분 일치는 양쪽 다 4자 이상일 때만
    return False

def _artist_ok(artists, artist):
    return artist_matches(artists, artist)
```

### 2. `recommendation/tools.py` — `find_track` (약 46행)

유사곡 추천(`find_similar_tracks`)이 가장 먼저 부르는 카탈로그 검색. 같은 방식의 부분 일치를 쓰고 있었다.

```python
# 기존
if artist:
    a = str(artist).strip().lower()
    matched = matched[artists[matched.index].str.contains(a, regex=False)]
```

```python
# 수정: 위와 같은 규칙 사용 (아티스트를 ;로 나눠 한 명씩 비교)
if artist:
    from machine_learning.track_lookup import artist_matches
    ok = artists[matched.index].map(lambda s: artist_matches(str(s).split(";"), artist))
    matched = matched[ok.to_numpy(dtype=bool)]
```

### 3. `tests/test_artist_match.py` (새 파일)

- 정확히 같은 이름, 대소문자, 4자 이상 부분 일치는 통과
- 실제 오인 사례(I.N–Minos, IU–Fiumara, V–Vaundy 양방향)는 불일치
- ReccoBeats 검색 결과에 다른 아티스트만 있으면 아무것도 고르지 않고, 진짜 I.N 곡이 섞이면 그것만 고름
- 유사곡 카탈로그 검색(`find_track`)도 같은 규칙

## 바뀌는 동작

- 3자 이하 이름(IU, V, I.N, BTS, DK)은 **정확히 같은 이름만** 인정한다.
  예: "BTS"로 찾을 때 "Coldplay X BTS"처럼 한 칸에 합쳐 표기된 곡은 더 이상 걸리지 않는다.
  카탈로그는 아티스트를 `;`로 나눠 저장하므로 대부분의 협업곡은 영향이 없다.
- 4자 이상 이름의 부분 일치("Coldplay" ⊂ "Coldplay X BTS")는 기존과 같다.

## 확인

위에 기술한 검색 문제가 버그 픽스 이후 발견되는지 테스트 합니다.

정상: `29 passed`

```
python -m pytest tests/test_artist_match.py tests/test_track_lookup.py tests/test_tools.py -q
```

관련 테스트 포함 142개 통과 (OpenAI 호출 테스트 제외).
