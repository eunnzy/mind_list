"""아티스트 이름 비교 버그 수정 확인 (짧은 이름이 다른 아티스트에 부분 일치하던 문제)."""
import pandas as pd
import pytest

from machine_learning.data import CATALOG_PATH
from machine_learning.track_lookup import artist_match_level, artist_matches, keep_best_artist_matches
from machine_learning.train import KMEANS_PATH, NN_PATH


@pytest.mark.parametrize("names, artist", [
    (["I.N"], "I.N"),                         # 기호 무시
    (["IU"], "iu"),                           # 대소문자 무시
    (["Lady Gaga", "Bruno Mars"], "Bruno Mars"),  # 협업곡은 데이터가 이미 나눠 줌
    (["The Beatles"], "Beatles"),             # 앞의 The 무시
    (["Beyoncé"], "Beyonce"),                 # 악센트 무시
    (["Earth, Wind & Fire"], "Earth, Wind & Fire"),  # 그룹 이름 전체는 일치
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
    (["V"], "Vaundy"),                                 # 반대 방향
    (["Coldplay"], "cold"),                            # 4자 이상 부분 일치도 막음
    (["Cold"], "Coldplay"),
    (["Coldplay"], "Play"),
    (["Ali Sasha"], "LISA"),                           # 띄어쓰기를 넘는 부분 일치
    (["Animal Trainer"], "Rain"),
    (["Above & Beyond"], "Beyond"),                    # 그룹 이름의 일부
    (["Simon & Garfunkel"], "Simon"),
    (["Theo Katzman"], "The"),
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


@needs_models
def test_catalog_lookup_ignores_leading_the():
    """정확 비교로 바꿔도 'Beatles'로 The Beatles 곡을 찾는다 (예전 부분 일치가 잡아 주던 경우)."""
    from machine_learning.track_lookup import lookup_track
    res = lookup_track("Hey Jude", "Beatles")
    assert res["status"] == "catalog" and res["track"]["artists"] == "The Beatles"


@needs_models
def test_reccobeats_search_needs_exact_artist(monkeypatch):
    """'Coldplay'로 찾을 때 같은 제목의 Cold·Cold War Kids 곡은 고르지 않는다."""
    from machine_learning import track_lookup as tl

    def song(artist, sid):
        return {"trackTitle": "Zzq Same Title", "artists": [{"name": artist}],
                "href": f"https://open.spotify.com/track/{sid}", "popularity": 50}

    results = [song("Cold", "a"), song("Cold War Kids", "b"), song("Coldplay", "real")]
    monkeypatch.setattr(tl.rb, "get", lambda path, **p: {"content": results} if path == "track/search" else None)
    monkeypatch.setattr(tl.rb, "find_artist", lambda *a, **k: None)
    assert [h["track_id"] for h in tl._from_reccobeats("Zzq Same Title", "Coldplay")] == ["real"]
    assert [h["track_id"] for h in tl._from_reccobeats("Zzq Same Title", "Cold")] == ["a"]



# ── 3차 수정: 표기가 정확히 같은 곡 우선 (ROSÉ ≠ The Rose) ────────────────

@pytest.mark.parametrize("names, artist, level", [
    (["ROSÉ"], "Rosé", 2),            # 대소문자만 다름 → 같은 표기
    (["HEIZE"], "Heize", 2),
    (["The Rose"], "ROSÉ", 1),        # 악센트·The까지 무시해야 같음 → 느슨한 일치
    (["The Beatles"], "Beatles", 1),
    (["Coldplay"], "cold", 0),
    (["IU"], None, 2),                # 아티스트를 안 주면 통과
])
def test_match_level(names, artist, level):
    assert artist_match_level(names, artist) == level


def test_keep_best_prefers_exact_spelling():
    items = [["The Rose"], ["ROSÉ"], ["HIM"], ["The Him"]]
    assert keep_best_artist_matches(items, lambda x: x, "ROSÉ") == [["ROSÉ"]]
    assert keep_best_artist_matches(items, lambda x: x, "The Rose") == [["The Rose"]]
    assert keep_best_artist_matches(items, lambda x: x, "HIM") == [["HIM"]]
    assert keep_best_artist_matches([["The Beatles"]], lambda x: x, "Beatles") == [["The Beatles"]]   # 느슨한 일치만 있으면 그것
    assert keep_best_artist_matches(items, lambda x: x, "Coldplay") == []


@needs_models
def test_reccobeats_prefers_exact_artist(monkeypatch):
    """같은 제목을 ROSÉ와 The Rose가 모두 냈을 때, 입력한 표기의 아티스트만 고른다."""
    from machine_learning import track_lookup as tl

    def song(artist, sid, pop):
        return {"trackTitle": "Zzq Gone", "artists": [{"name": artist}],
                "href": f"https://open.spotify.com/track/{sid}", "popularity": pop}

    results = [song("The Rose", "rose_band", 90), song("ROSÉ", "rose_solo", 60)]
    monkeypatch.setattr(tl.rb, "get", lambda path, **p: {"content": results} if path == "track/search" else None)
    monkeypatch.setattr(tl.rb, "find_artist", lambda *a, **k: None)
    assert [h["track_id"] for h in tl._from_reccobeats("Zzq Gone", "ROSÉ")] == ["rose_solo"]
    assert [h["track_id"] for h in tl._from_reccobeats("Zzq Gone", "The Rose")] == ["rose_band"]
    # 'Rose'는 둘 다 느슨하게만 일치 → 둘 다 후보 (lookup_track은 '어떤 곡인지' 되묻는다)
    assert {h["track_id"] for h in tl._from_reccobeats("Zzq Gone", "Rose")} == {"rose_band", "rose_solo"}


def test_find_track_prefers_exact_artist():
    """유사곡 기준 곡: 인기도가 더 높아도 표기가 다른 The Rose 곡을 고르지 않는다."""
    from recommendation.tools import find_track

    cat = pd.DataFrame({"track_name": ["Gone", "Gone"], "artists": ["The Rose", "ROSÉ"],
                        "popularity": [90, 60]}, index=[1, 2])
    assert find_track("Gone", "ROSÉ", catalog=cat) == 2
    assert find_track("Gone", "The Rose", catalog=cat) == 1


@needs_models
def test_catalog_accent_variant_picks_exact_spelling():
    """카탈로그에 실제로 있는 사례: 같은 악단이 Tipica/Típica 두 표기로 등록됨."""
    from machine_learning.track_lookup import lookup_track
    for spelling in ["Orquesta Tipica Porteña", "Orquesta Típica Porteña"]:
        res = lookup_track("Cambalache", spelling)
        assert res["status"] == "catalog" and spelling in res["track"]["artists"].split(";")
