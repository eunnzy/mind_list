"""트로트 수집(add_trot.py)과 추가곡 파일 합치기(add_kpop.load_extra / merge_extra)."""
import pandas as pd
import pytest

from machine_learning import add_kpop, add_trot
from machine_learning.data import read_tracks, write_tracks


def feats(**over):
    base = dict(danceability=.6, energy=.7, valence=.5, acousticness=.2, instrumentalness=0.0,
                speechiness=.05, tempo=120.0, loudness=-5.0)
    return {**base, **over}


def song(track_id, name, artists, genres, **over):
    row = dict(track_id=track_id, track_name=name, artists=artists, album_name="A", genres=genres,
               popularity=50, explicit=False, duration_ms=180_000, release_date="2024-01-01", source="reccobeats")
    return {**row, **feats(), **over}


# ── 계획 ─────────────────────────────────────────

def test_trot_plan_labels_every_artist_trot():
    plan = add_trot.trot_plan()
    assert set(plan) == set(add_trot.TROT_ARTISTS)
    assert all(v == (["trot"], add_kpop.MAX_ALBUMS_OTHER) for v in plan.values())
    assert "Lim Young Woong" in plan                     # extra_kpop에도 있는 가수 → 장르 합치기 대상


def test_add_kpop_default_plan_unchanged():
    """collect()에 계획을 넘길 수 있게 바꿨지만, 기본 계획(K-pop·J-pop·인디·발라드)은 그대로다."""
    plan = add_kpop.artist_plan()
    assert "Song Ga In" not in plan and plan["Lim Young Woong"][0] == ["k-pop"]


# ── 파일 합치기 ──────────────────────────────────

def test_merge_same_track_id_unions_genres():
    kpop = pd.DataFrame([song("id1", "Love Always Runs Away", "Lim Young Woong", ["k-pop"], popularity=80)])
    trot = pd.DataFrame([song("id1", "Love Always Runs Away", "Lim Young Woong", ["trot"], popularity=10)])
    out = add_kpop.merge_extra([kpop, trot])
    assert len(out) == 1
    assert out.at[0, "genres"] == ["k-pop", "trot"]
    assert out.at[0, "popularity"] == 80                  # 다른 열은 앞 파일 값


def test_merge_same_song_different_track_id():
    """같은 곡이 다른 앨범(다른 track_id)으로 들어온 경우도 한 곡으로 본다."""
    kpop = pd.DataFrame([song("a", "Hero", "Lim Young Woong", ["k-pop"])])
    trot = pd.DataFrame([song("b", "HERO", "Lim Young Woong", ["trot"])])
    out = add_kpop.merge_extra([kpop, trot])
    assert list(out["track_id"]) == ["a"] and out.at[0, "genres"] == ["k-pop", "trot"]


def test_merge_keeps_new_songs_and_rows_inside_one_file():
    kpop = pd.DataFrame([song("a", "Song", "X", ["k-pop"]), song("a2", "SONG", "X", ["k-pop"])])  # 파일 안 표기 차이
    trot = pd.DataFrame([song("t", "Tears", "Song Ga In", ["trot"])])
    out = add_kpop.merge_extra([kpop, trot])
    assert list(out["track_id"]) == ["a", "a2", "t"]      # 한 파일 안의 곡은 건드리지 않음 (팀 데이터 보존)


def test_load_extra_reads_all_files(tmp_path, monkeypatch):
    monkeypatch.setattr(add_kpop, "PROCESSED_DIR", tmp_path)
    assert add_kpop.load_extra() is None                  # 파일이 없으면 None
    write_tracks(pd.DataFrame([song("id1", "Hero", "Lim Young Woong", ["k-pop"])]), tmp_path / "extra_kpop.csv")
    write_tracks(pd.DataFrame([song("id1", "Hero", "Lim Young Woong", ["trot"]),
                               song("t1", "Tears", "Song Ga In", ["trot"])]), tmp_path / "extra_trot.csv")
    out = add_kpop.load_extra()
    assert list(out["track_id"]) == ["id1", "t1"]
    assert out["genres"].tolist() == [["k-pop", "trot"], ["trot"]]


def test_load_extra_kpop_only_is_unchanged():
    """실제 extra_kpop.csv만 있을 때 결과가 파일 그대로다 (팀 데이터·catalog 곡 수 변화 없음)."""
    if not add_kpop.EXTRA_PATH.exists():
        pytest.skip("extra_kpop.csv 없음")
    if (add_kpop.PROCESSED_DIR / "extra_trot.csv").exists():
        pytest.skip("extra_trot.csv가 있으면 합쳐지므로 이 비교는 건너뜀")
    assert add_kpop.load_extra().equals(read_tracks(add_kpop.EXTRA_PATH))


# ── 수집 → 정제 → 저장 (ReccoBeats 흉내) ─────────────

def test_main_collects_only_trot_artists(tmp_path, monkeypatch, capsys):
    called = []

    def find_artist(name, seed=None, max_candidates=None):
        called.append(name)
        return {"id": name, "name": name} if name in ("Song Ga In", "Lim Young Woong") else None

    def album_tracks(album_id):
        artist = album_id.split(":")[0]
        title = "Tears" if artist == "Song Ga In" else "Hero"
        return [{"trackTitle": title, "artists": [{"name": artist}], "href": f"https://open.spotify.com/track/{artist}1",
                 "popularity": 60, "durationMs": 200_000}]

    monkeypatch.setattr(add_trot, "TROT_ARTISTS", ["Song Ga In", "Lim Young Woong", "Nobody Zzq"])
    monkeypatch.setattr(add_trot, "TROT_PATH", tmp_path / "extra_trot.csv")
    monkeypatch.setattr(add_kpop.rb, "find_artist", find_artist)
    monkeypatch.setattr(add_kpop.rb, "artist_albums", lambda aid: [{"id": f"{aid}:1", "name": "Album", "releaseDate": "2024-05-01"}])
    monkeypatch.setattr(add_kpop.rb, "album_tracks", album_tracks)
    monkeypatch.setattr(add_kpop.rb, "audio_features", lambda ids: {i: {**feats(), "href": i} for i in ids})
    monkeypatch.setattr(add_trot, "load_clean",
                        lambda: pd.DataFrame({"track_id": ["x"], "track_name": ["zz"], "artists": ["zz"]}))
    monkeypatch.setattr(add_trot, "PROCESSED_DIR", tmp_path)
    write_tracks(pd.DataFrame([song("Lim Young Woong1", "Hero", "Lim Young Woong", ["k-pop"])]),
                 tmp_path / "extra_kpop.csv")

    add_trot.main()
    printed = capsys.readouterr().out
    assert "이미 있던 곡 1곡" in printed                          # 자기 파일(extra_trot)은 빼고 셈
    assert "Song Ga In 1" in printed and "Lim Young Woong 1" in printed

    assert called == ["Song Ga In", "Lim Young Woong", "Nobody Zzq"]     # 트로트 가수만 조회 (K-pop 재수집 없음)
    out = read_tracks(tmp_path / "extra_trot.csv")
    assert sorted(out["track_name"]) == ["Hero", "Tears"]
    assert out["genres"].map(lambda g: g == ["trot"]).all()
    assert (out["source"] == "reccobeats").all()


# ── 이름 확인 (--check) ───────────────────────────

def fake_lookup(albums_by_name):
    def lookup(name):
        n = albums_by_name.get(name)
        return None if not n else ({"id": name, "name": name}, [{"id": f"{name}:{i}"} for i in range(n)])
    return lookup


def test_pick_name_skips_artist_without_albums():
    """김연자 사례: 두 번째 표기가 앨범 0개 계정이면 못 찾은 것으로 보고 다음 표기를 쓴다."""
    lookup = fake_lookup({"Kim Yon Ja": 0, "Kim Yeonja": 12})
    assert add_trot.pick_name(["Kim Yeon Ja", "Kim Yon Ja", "Kim Yeonja"], lookup)[0] == "Kim Yeonja"


def test_pick_name_prefers_account_with_more_albums():
    """이찬원 사례: 처음 찾은 계정의 앨범이 적으면 다른 표기도 보고 앨범이 많은 쪽을 고른다."""
    lookup = fake_lookup({"Lee Chan Won": 2, "Lee Chanwon": 9})
    assert add_trot.pick_name(["Lee Chan Won", "Lee Chanwon"], lookup)[0] == "Lee Chanwon"
    assert add_trot.pick_name(["Lee Chan Won", "Lee Chan-won"], fake_lookup({"Lee Chan Won": 2}))[0] == "Lee Chan Won"
    assert add_trot.pick_name(["Nobody"], fake_lookup({})) is None



def test_limit_per_artist_keeps_most_popular():
    df = pd.DataFrame({"track_id": list("abcde"), "popularity": [10, 50, 30, 5, 40]})
    main = pd.Series(["Nam Jin", "Nam Jin", "Nam Jin", "Song Ga In", "Song Ga In"])
    out = add_trot.limit_per_artist(df, main, 2)
    assert sorted(out["track_id"]) == ["b", "c", "d", "e"]          # 남진은 인기 상위 2곡, 송가인은 그대로
    assert add_trot.limit_per_artist(df, main, None).equals(df)     # 기본값: 제한 없음
