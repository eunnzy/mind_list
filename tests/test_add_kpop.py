import pandas as pd

from machine_learning import add_kpop
from machine_learning.data import AUDIO_FEATURES


def feats(**over):
    base = dict(danceability=.6, energy=.7, valence=.5, acousticness=.2, instrumentalness=0.0,
                speechiness=.05, tempo=120.0, loudness=-5.0)
    return {**base, **over}


def test_clean_extra_keeps_only_new_original_tracks(monkeypatch):
    raw = pd.DataFrame([
        dict(track_id="new1", track_name="Super Shy", artists="NewJeans", album_name="A", popularity=70,
             duration_ms=150_000, release_date="2023-07-07", main_artist="NewJeans"),
        dict(track_id="rmx", track_name="Super Shy (Remix)", artists="NewJeans", album_name="B", popularity=50,
             duration_ms=150_000, release_date="2023-08-01", main_artist="NewJeans"),
        dict(track_id="old", track_name="Old Song", artists="X", album_name="C", popularity=40,
             duration_ms=150_000, release_date="2020-01-01", main_artist="X"),
        dict(track_id="dup2", track_name="Super Shy", artists="NewJeans", album_name="D", popularity=30,
             duration_ms=150_000, release_date="2023-09-01", main_artist="NewJeans"),
        dict(track_id="quiet", track_name="Quiet", artists="Y", album_name="E", popularity=10,
             duration_ms=150_000, release_date="2024-01-01", main_artist="Y"),
    ])
    existing = pd.DataFrame({"track_id": ["zzz"], "track_name": ["old song"], "artists": ["x"]})
    monkeypatch.setattr(add_kpop.rb, "audio_features",
                        lambda ids: {i: {**feats(loudness=-50.0 if i == "quiet" else -5.0), "href": i} for i in ids})
    out, _ = add_kpop.clean_extra(raw, existing)
    assert list(out["track_id"]) == ["new1", "quiet"]          # 리믹스·기존곡·중복 버전 제외
    assert out.loc[out.track_id == "quiet", "loudness"].item() == -35.0   # 기존 정제와 같은 clip
    assert (out["source"] == "reccobeats").all() and out["genres"].map(lambda g: g == ["k-pop"]).all()
    assert set(AUDIO_FEATURES) <= set(out.columns)


def test_artist_plan_merges_genres_across_groups():
    plan = add_kpop.artist_plan()
    assert plan["YOASOBI"][0] == ["j-pop"]
    assert plan["HYUKOH"][0] == ["k-pop", "k-indie", "indie"]       # K-pop 목록 + 인디 목록
    assert plan["HYUKOH"][1] == add_kpop.MAX_ALBUMS_PER_ARTIST     # 앨범 수는 큰 쪽
    assert plan["Sung Si Kyung"] == (["k-ballad"], add_kpop.MAX_ALBUMS_OTHER)


def test_clean_extra_uses_per_track_genres(monkeypatch):
    raw = pd.DataFrame([dict(track_id="j1", track_name="Idol", artists="YOASOBI", album_name="A", popularity=80,
                             duration_ms=200_000, release_date="2023-04-12", main_artist="YOASOBI",
                             genre_list=["j-pop"])])
    monkeypatch.setattr(add_kpop.rb, "audio_features", lambda ids: {i: {**feats(), "href": i} for i in ids})
    out, _ = add_kpop.clean_extra(raw, pd.DataFrame({"track_id": ["x"], "track_name": ["zz"], "artists": ["zz"]}))
    assert out["genres"].tolist() == [["j-pop"]]
