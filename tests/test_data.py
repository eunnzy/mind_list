import pandas as pd
import pytest

from machine_learning.data import (
    AUDIO_FEATURES, CLEAN_PATH, LOUDNESS_FLOOR, OUTPUT_COLUMNS, RAW_PATH,
    clean, load_clean, noise_mask,
)


def row(track_id, name="Song", artists="Artist", genre="pop", popularity=50, **kw):
    base = dict(
        track_id=track_id, artists=artists, album_name="Album", track_name=name,
        popularity=popularity, duration_ms=200_000, explicit=False,
        danceability=0.5, energy=0.5, key=0, loudness=-7.0, mode=1, speechiness=0.05,
        acousticness=0.2, instrumentalness=0.0, liveness=0.1, valence=0.5,
        tempo=120.0, time_signature=4, track_genre=genre,
    )
    base.update(kw)
    return base


def run(rows, **kw):
    return clean(pd.DataFrame(rows), **kw)


def test_same_track_in_two_genres_keeps_one_row_with_both_genres():
    df, _ = run([row("a", genre="pop"), row("a", genre="dance")])
    assert len(df) == 1
    assert df.loc[0, "genres"] == ["dance", "pop"]


def test_name_artist_duplicate_keeps_most_popular_version():
    df, _ = run([row("a", popularity=10), row("b", popularity=80)])
    assert df["track_id"].tolist() == ["b"]


@pytest.mark.parametrize("bad", [
    dict(track_name=None),
    dict(artists=None),
    dict(tempo=0.0),
    dict(duration_ms=59_999),
    dict(duration_ms=600_001),
    dict(speechiness=0.67),
])
def test_rules_drop_bad_rows(bad):
    df, _ = run([row("keep", name="Keep"), row("drop", name="Drop", **bad)])
    assert df["track_id"].tolist() == ["keep"]


def test_noise_keywords_hit_sound_names_but_not_real_bands():
    raw = pd.DataFrame([
        row("n1", artists="Weißes Rauschen HD", genre="sleep"),
        row("n2", artists="Rain Sounds;Nature Sounds", genre="sleep"),
        row("n3", name="White Noise Calm and Quiet", artists="The Wiggles", genre="children", instrumentalness=0.97),
        row("m1", artists="Kill The Noise;Feed Me", genre="dubstep"),
        row("m2", artists="Extreme Noise Terror", genre="grindcore"),
        row("m3", name="Brown Noise", artists="The Acacia Strain", genre="death-metal", instrumentalness=0.05),
        row("m4", name="November Rain", artists="Guns N' Roses", genre="rock"),
    ])
    assert noise_mask(raw).tolist() == [True, True, True, False, False, False, False]


def test_sleep_feature_rule_only_applies_inside_sleep_genre():
    raw = pd.DataFrame([
        row("rain", artists="Rainfall", genre="sleep", energy=0.95, valence=0.0),
        row("metal", artists="Some Band", genre="black-metal", energy=0.95, valence=0.0),
        row("lullaby", artists="Baby Lullaby", genre="sleep", energy=0.1, valence=0.03),
    ])
    assert noise_mask(raw).tolist() == [True, False, False]


def test_noise_in_any_genre_row_removes_the_track():
    # 같은 곡이 sleep(소음 판정)과 ambient 두 장르에 있으면 곡 자체를 뺀다
    df, _ = run([
        row("x", artists="Rainfall", genre="ambient", energy=0.95, valence=0.0, popularity=90),
        row("x", artists="Rainfall", genre="sleep", energy=0.95, valence=0.0, popularity=90),
        row("ok", name="Ok"),
    ])
    assert df["track_id"].tolist() == ["ok"]


def test_loudness_clip_and_output_schema():
    df, steps = run([row("a", loudness=-40.0)])
    assert df.loc[0, "loudness"] == LOUDNESS_FLOOR
    assert steps[-1]["clipped"] == 1
    assert list(df.columns) == OUTPUT_COLUMNS
    assert df["explicit"].dtype == bool

    df, _ = run([row("a", loudness=-40.0)], clip_loudness=False)
    assert df.loc[0, "loudness"] == -40.0


def test_steps_are_monotonic():
    _, steps = run([row("a"), row("a", genre="dance"), row("b", name="B", tempo=0.0)])
    rows = [s["rows"] for s in steps]
    assert rows == sorted(rows, reverse=True)


@pytest.mark.skipif(not CLEAN_PATH.exists(), reason="python -m machine_learning.data 먼저 실행")
def test_saved_clean_file_contract():
    df = load_clean()
    assert list(df.columns) == OUTPUT_COLUMNS
    assert df["track_id"].is_unique
    assert not df[AUDIO_FEATURES].isna().any().any()
    assert df["tempo"].gt(0).all() and df["speechiness"].le(0.66).all()
    assert df["duration_ms"].between(60_000, 600_000).all()
    assert df["loudness"].ge(LOUDNESS_FLOOR).all()
    assert all(isinstance(g, list) and g for g in df["genres"])


@pytest.mark.skipif(not RAW_PATH.exists(), reason="datasets/raw/dataset.csv 없음")
def test_real_data_matches_measured_counts():
    # 원본 실측값과 대조
    from machine_learning.data import load_raw
    raw = load_raw()
    assert raw.shape == (114_000, 20)
    _, steps = clean(raw)
    by_name = {s["step"][:2]: s["rows"] for s in steps}
    assert by_name["2."] == 89_740       # 고유 track_id 89,741 − 결측 1행
    assert by_name["3."] == 89_740 - 8_397
