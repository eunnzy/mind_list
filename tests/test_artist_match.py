"""아티스트 이름 비교 버그 수정 확인 (짧은 이름이 다른 아티스트에 부분 일치하던 문제)."""
import pandas as pd
import pytest

from machine_learning.data import CATALOG_PATH
from machine_learning.track_lookup import artist_matches
from machine_learning.train import KMEANS_PATH, NN_PATH


@pytest.mark.parametrize("names, artist", [
    (["I.N"], "I.N"),                         # 기호 무시하고 정확히 같음
    (["IU"], "iu"),                           # 대소문자 무시
    (["Lady Gaga", "Bruno Mars"], "Bruno Mars"),
    (["Coldplay X BTS"], "Coldplay"),         # 4자 이상은 부분 일치 허용
    (["Adele"], None),                        # 아티스트를 안 주면 통과
])
def test_matches(names, artist):
    assert artist_matches(names, artist)


@pytest.mark.parametrize("names, artist", [
    (["Kostas Christides", "Minos Matsas"], "I.N"),   # 실제 오인 사례: "in" ⊂ "minos"
    (["Mark Stephen Cousins"], "I.N"),
    (["Inside Tracks"], "I.N"),
    (["Pietro Fiumara"], "IU"),                        # "iu" ⊂ "fiumara"
    (["Vaundy"], "V"),
    (["V"], "Vaundy"),                                 # 반대 방향도 막음
    (["Adele"], "Ed Sheeran"),
])
def test_no_false_match(names, artist):
    assert not artist_matches(names, artist)


needs_models = pytest.mark.skipif(
    not (CATALOG_PATH.exists() and KMEANS_PATH.exists() and NN_PATH.exists()),
    reason="python -m machine_learning.train 먼저 실행",
)


@needs_models
def test_reccobeats_search_ignores_wrong_artists(monkeypatch):
    """'NO RETURN - I.N' 검색 결과에 다른 아티스트 곡만 있으면 아무것도 고르지 않는다."""
    from machine_learning import track_lookup as tl

    def song(title, artist, sid):
        return {"trackTitle": title, "artists": [{"name": a} for a in artist.split(";")],
                "href": f"https://open.spotify.com/track/{sid}", "popularity": 50}

    wrong = [song("NO RETURN", "Kostas Christides;Minos Matsas", "a"),
             song("NO RETURN", "Mark Stephen Cousins", "b"),
             song("NO RETURN", "Inside Tracks", "c")]
    monkeypatch.setattr(tl.rb, "get", lambda path, **p: {"content": search} if path == "track/search" else None)
    monkeypatch.setattr(tl.rb, "find_artist", lambda *a, **k: None)

    search = wrong
    assert tl._from_reccobeats("NO RETURN", "I.N") == []

    search = wrong + [song("NO RETURN", "I.N", "real")]
    assert [h["track_id"] for h in tl._from_reccobeats("NO RETURN", "I.N")] == ["real"]


def test_find_track_short_artist_name():
    """유사곡 추천의 카탈로그 검색도 같은 규칙: 'IU'가 'Pietro Fiumara'에 걸리지 않는다."""
    from recommendation.tools import find_track

    cat = pd.DataFrame({
        "track_name": ["Love Poem", "Love Poem"],
        "artists": ["Pietro Fiumara", "IU"],
        "popularity": [90, 40],
    }, index=[10, 20])
    assert find_track("Love Poem", "IU", catalog=cat) == 20
    assert find_track("Love Poem", "V", catalog=cat) is None
    assert find_track("Love Poem", catalog=cat) == 10      # 아티스트 없으면 인기도 순 (기존 동작)
