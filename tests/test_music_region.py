"""음악권 판정 (machine_learning/music_region.py)."""
from collections import Counter

import pandas as pd
import pytest

from machine_learning.data import CATALOG_PATH
from machine_learning.music_region import (
    GLOBAL, REGION_GENRES, artist_region_counts, region_from_counts, seed_region, track_region,
)


def test_each_genre_belongs_to_one_region():
    genres = [g for gs in REGION_GENRES.values() for g in gs]
    assert len(genres) == len(set(genres))


@pytest.mark.parametrize("genres, region", [
    (["k-pop", "pop"], "korean"),            # 지역 장르가 있으면 그 음악권
    (["j-pop", "anime"], "japanese"),
    (["romance"], "european"),               # 데이터셋 romance = 러시아 로망스
    (["pop", "dance"], GLOBAL),
    ([], None),                              # 장르 없음 (ReccoBeats 곡)
])
def test_track_region(genres, region):
    assert track_region(genres) == region


def test_region_from_counts_majority():
    assert region_from_counts(Counter({GLOBAL: 20, "european": 8})) == GLOBAL       # Lady Gaga 사례 (german 태그 8곡)
    assert region_from_counts(Counter({"korean": 57})) == "korean"
    assert region_from_counts(Counter({"latin": 3, GLOBAL: 2})) == "latin"
    assert region_from_counts(Counter({"latin": 2, "european": 2, GLOBAL: 1})) == GLOBAL   # 절반이 안 되면 global
    assert region_from_counts(Counter()) is None


def test_artist_counts_include_every_collaborator():
    cat = pd.DataFrame({"genres": [["k-pop"], ["pop"]], "artists": ["ROSÉ;Bruno Mars", "Bruno Mars"]})
    counts = artist_region_counts(cat)
    assert counts["rosé"] == Counter({"korean": 1})
    assert counts["brunomars"] == Counter({"korean": 1, GLOBAL: 1})


needs_catalog = pytest.mark.skipif(not CATALOG_PATH.exists(), reason="python -m machine_learning.train 먼저 실행")


@needs_catalog
@pytest.mark.parametrize("artists, region", [
    ("Lady Gaga;Bruno Mars", GLOBAL),        # Die With A Smile (ReccoBeats 곡, 장르 없음)
    ("IU", "korean"),
    ("Ado", "japanese"),
    ("Bad Bunny", "latin"),
    ("ROSÉ;Bruno Mars", "korean"),           # 한 명이라도 지역 음악권이면 그쪽
])
def test_seed_region_from_artist(artists, region):
    assert seed_region({"genres": [], "artists": artists}) == (region, "artist")


@needs_catalog
def test_seed_region_prefers_track_genres_and_unknown_artist():
    assert seed_region({"genres": ["k-pop"], "artists": "Lady Gaga"}) == ("korean", "genres")
    assert seed_region({"genres": [], "artists": "Nobody Zzq"}) == (None, "unknown")


@needs_catalog
def test_eval_leave_one_out_ignores_seed_itself():
    from machine_learning.eval_region import leave_one_out_region
    counts = {"solo": Counter({"latin": 1})}             # 기준 곡 자신만 있는 가수 → 알 수 없음
    assert leave_one_out_region(counts, "Solo", "latin") is None
    counts = {"duo": Counter({"latin": 3, GLOBAL: 1})}
    assert leave_one_out_region(counts, "Duo", "latin") == "latin"
