"""원본 k-pop 태그 정리 (machine_learning/genre_fix.py)."""
import pandas as pd

from machine_learning.data import read_tracks, write_tracks
from machine_learning.genre_fix import fix_kpop_tags


def song(name, artists, genres, album=""):
    return {"track_name": name, "artists": artists, "genres": genres, "album_name": album}


def table(rows):
    return pd.DataFrame(rows)


def kpop(df):
    return df["genres"].map(lambda gs: "k-pop" in gs)


def test_indian_film_title_and_region_removed():
    df = table([
        song('Megham (From "Movie")', "Indian Composer", ["k-pop"]),        # 인도 영화음악 제목 형식
        song("Film Song", "Film Singer", ["k-pop", "pop-film"]),             # 다른 장르가 인도
        song("Other", "Film Singer", ["pop-film"]),
    ])
    fixed, removed = fix_kpop_tags(df)
    assert removed == [0, 1] and not kpop(fixed).any()
    assert fixed.loc[0, "genres"] == [] and fixed.loc[1, "genres"] == ["pop-film"]


def test_korean_evidence_kept():
    extra = table([song("Ditto", "NewJeans", ["k-pop"])])
    df = table([
        song("사랑", "Some Artist", ["k-pop", "pop-film"]),                  # 한글 제목
        song("OMG", "NewJeans", ["k-pop", "pop-film"]),                      # ReccoBeats로 모은 한국 가수
        song("Song", "Artist", ["k-pop", "pop-film"], album="한글 앨범"),     # 한글 앨범
    ])
    fixed, removed = fix_kpop_tags(df, extra)
    assert removed == [] and kpop(fixed).all()


def test_no_evidence_kept():
    """근거가 없으면 그대로 (진짜 K-pop 태그를 잘못 떼지 않도록)."""
    df = table([song("WA DA DA", "Kep1er", ["k-pop"]), song("Remix", "DJ", ["k-pop", "edm"])])
    fixed, removed = fix_kpop_tags(df)
    assert removed == [] and kpop(fixed).all()


def test_collaborators_propagate():
    """뗀 곡의 가수와 함께 부른 곡도 뗀다 (여러 단계로 이어져도)."""
    df = table([
        song('A (From "Movie")', "Composer;Singer B", ["k-pop"]),
        song("B", "Singer B;Singer C", ["k-pop"]),
        song("C", "Singer C", ["k-pop"]),
        song("Kpop", "Kep1er", ["k-pop"]),
    ])
    fixed, removed = fix_kpop_tags(df)
    assert sorted(removed) == [0, 1, 2] and kpop(fixed).tolist() == [False, False, False, True]


def test_original_not_modified():
    df = table([song('A (From "Movie")', "Composer", ["k-pop"])])
    fix_kpop_tags(df)
    assert df.loc[0, "genres"] == ["k-pop"]


def test_empty_genres_roundtrip(tmp_path):
    """장르가 모두 떼어진 곡도 CSV로 저장·읽기 후 빈 목록이다."""
    df = table([{**song("A", "B", []), "track_id": "1", "explicit": False},
                {**song("C", "D", ["pop", "k-pop"]), "track_id": "2", "explicit": False}])
    path = tmp_path / "t.csv"
    write_tracks(df, path)
    back = read_tracks(path)
    assert back.loc[0, "genres"] == [] and back.loc[1, "genres"] == ["pop", "k-pop"]
