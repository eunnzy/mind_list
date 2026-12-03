"""상황 분류 모델 (machine_learning/situation_model.py)과 추천 점수 연결 (recommendation/scoring.py)."""
import numpy as np
import pandas as pd
import pytest

from machine_learning.data import CATALOG_PATH
from machine_learning.situation_model import (
    PROB_COLUMNS, SITUATION_MODEL_PATH, SITUATIONS, situation_labels, situation_probs,
)
from recommendation.scoring import score_candidates

need_models = pytest.mark.skipif(not (CATALOG_PATH.exists() and SITUATION_MODEL_PATH.exists()),
                                 reason="python -m machine_learning.train 먼저 실행")

TARGET = {"danceability": 0.5, "energy": 0.5, "valence": 0.5, "acousticness": 0.5,
          "instrumentalness": 0.1, "speechiness": 0.05, "tempo": 120.0, "loudness": -8.0}


def two_songs(p_a: float, p_b: float) -> pd.DataFrame:
    """특성·인기도가 같고 상황 확률만 다른 두 곡."""
    row = {**TARGET, "popularity": 50, "p_study": 0.0}
    return pd.DataFrame([{**row, "track_id": "a", "p_study": p_a}, {**row, "track_id": "b", "p_study": p_b}])


def test_labels_from_genres():
    df = pd.DataFrame({"genres": [["study", "chill"], ["k-pop"], []]})
    labels = situation_labels(df)
    assert list(labels.columns) == list(SITUATIONS)
    assert labels.loc[0, "study"] and labels.loc[0, "chill"] and not labels.loc[1].any()


def test_situation_raises_high_prob_song():
    ranked = score_candidates(two_songs(0.1, 0.9), {"target": TARGET, "situation": "study"})
    assert list(ranked["track_id"]) == ["b", "a"]
    assert ranked["score"].between(0, 1).all() and "situation_prob" in ranked


def test_no_situation_or_zero_weight_is_unchanged():
    base = score_candidates(two_songs(0.1, 0.9), {"target": TARGET})
    off = score_candidates(two_songs(0.1, 0.9), {"target": TARGET, "situation": "study"}, situation_weight=0)
    assert np.allclose(base["score"], off["score"]) and "situation_prob" not in base


def test_missing_prob_column_is_unchanged():
    """확률 칸이 없는 곡(웹 검색 곡 등)이나 다른 상황이면 기존 점수 그대로."""
    df = two_songs(0.1, 0.9).drop(columns="p_study")
    a = score_candidates(df, {"target": TARGET})
    b = score_candidates(df, {"target": TARGET, "situation": "study"})
    assert np.allclose(a["score"], b["score"])


def test_bad_weight():
    with pytest.raises(ValueError):
        score_candidates(two_songs(0.1, 0.9), {"target": TARGET, "situation": "study"}, situation_weight=1.5)


@need_models
def test_catalog_has_probabilities():
    from machine_learning.data import load_catalog
    cat = load_catalog()
    probs = cat[list(PROB_COLUMNS.values())]
    assert probs.notna().all().all() and probs.ge(0).all().all() and probs.le(1).all().all()
    # 태그 곡의 평균 확률이 다른 곡보다 높아야 함 (모델이 태그를 구별)
    labels = situation_labels(cat)
    for s in SITUATIONS:
        assert cat.loc[labels[s], PROB_COLUMNS[s]].mean() > cat.loc[~labels[s], PROB_COLUMNS[s]].mean() + 0.3


@need_models
def test_predicts_song_without_tags():
    """장르 정보가 없는 ReccoBeats 곡도 8개 특성만으로 확률이 나온다."""
    piano = {**TARGET, "energy": 0.1, "acousticness": 0.95, "instrumentalness": 0.9, "loudness": -22.0, "tempo": 70.0}
    dance = {**TARGET, "energy": 0.9, "danceability": 0.85, "valence": 0.8, "instrumentalness": 0.0, "loudness": -4.0}
    p, d = situation_probs(piano), situation_probs(dance)
    assert set(p) == set(SITUATIONS) and all(0 <= v <= 1 for v in p.values())
    assert p["sleep"] > d["sleep"] and d["party"] > p["party"]


@need_models
def test_recommend_with_situation():
    """상황을 주면 같은 조건에서 공부 확률이 높은 곡들로 바뀐다."""
    from recommendation.feedback import get_catalog, recommend_with_feedback
    levels = {"energy": "low", "instrumentalness": "high"}
    p = get_catalog().set_index("track_id")["p_study"]
    mean_p = lambda r: p.loc[[t["track_id"] for t in r["tracks"]]].mean()
    before = recommend_with_feedback(levels, n=10)
    after = recommend_with_feedback(levels, n=10, situation="study")
    assert after["count"] == 10 and mean_p(after) > mean_p(before)


@need_models
def test_analyze_track_has_situation_fit():
    """곡 분석 결과에 상황 적합도가 들어가고, 0.5 이상인 상황이 있으면 요약에도 나온다."""
    from recommendation.tools import analyze_track
    sleepy = analyze_track("Steps into a dream", "Caelando")
    assert sleepy["best_situation"] == "sleep" and sleepy["best_situation_name"] == "수면"
    assert "잠들기 전에 듣기 좋은 곡입니다" in sleepy["summary"]
    assert "situations" not in sleepy                              # 확률은 답변용 결과에 넣지 않음
    pop = analyze_track("Perfect", "Ed Sheeran")
    assert pop["best_situation"] is None and pop["best_situation_name"] is None
    assert "듣기 좋은 곡입니다" not in pop["summary"]


@need_models
def test_track_situations_without_prob_columns():
    """p_* 칸이 없는 곡(가짜 카탈로그, ReccoBeats 곡)은 모델로 바로 예측한다."""
    from machine_learning.situation_model import track_situations
    fit = track_situations({**TARGET, "energy": 0.05, "instrumentalness": 0.9, "acousticness": 0.95,
                            "loudness": -25.0, "tempo": 70.0})
    assert set(fit["probs"]) == set(SITUATIONS) and fit["best"] in (None, *SITUATIONS)


PIANO = {**TARGET, "energy": 0.05, "danceability": 0.3, "valence": 0.1, "instrumentalness": 0.92,
         "acousticness": 0.97, "loudness": -26.0, "tempo": 68.0}


def fake_reccobeats(monkeypatch):
    """네트워크 대신: ReccoBeats 검색·특성값만 가짜로. K-means 예측은 실제 lookup_track 코드가 한다."""
    import machine_learning.track_lookup as tl
    hit = {"track_id": "zzq_new", "track_name": "Zzq Night Piano", "artists": "Zzq Artist", "popularity": 40}
    monkeypatch.setattr(tl, "_from_reccobeats", lambda title, artist: [hit])
    monkeypatch.setattr(tl.rb, "audio_features", lambda ids: {"zzq_new": PIANO})


@need_models
def test_analyze_new_track_predicts_on_the_fly(monkeypatch):
    """데이터셋에 없는 곡: ReccoBeats 특성값으로 K-means 군집과 상황 확률을 그 자리에서 예측해 분석한다."""
    from machine_learning.train import CLUSTER_NAMES
    from recommendation.tools import analyze_track
    fake_reccobeats(monkeypatch)
    r = analyze_track("Zzq Night Piano", "Zzq Artist")
    assert r["found"] and r["source"] == "reccobeats"
    assert r["cluster_name"] in CLUSTER_NAMES                      # K-means가 새 곡의 군집을 예측
    assert r["best_situation"] == "sleep" and r["best_situation_name"] == "수면"   # 상황 분류 모델이 새 곡을 예측
    assert r["track"]["album_name"] == "" and r["track"]["genres"] == []


@need_models
def test_similar_to_new_track_has_predictions(monkeypatch):
    """데이터셋에 없는 곡과 비슷한 곡: 기준 곡의 군집·상황 확률이 예측돼 결과에 들어간다."""
    from recommendation.tools import find_similar_tracks
    fake_reccobeats(monkeypatch)
    r = find_similar_tracks("Zzq Night Piano", "Zzq Artist", n=5)
    q = r["query"]
    assert r["found"] and q["source"] == "reccobeats" and q["cluster_name"]
    assert q["best_situation"] == "sleep" and r["count"] == 5


@need_models
def test_analyze_unknown_track_not_found(monkeypatch):
    import machine_learning.track_lookup as tl
    from recommendation.tools import analyze_track
    monkeypatch.setattr(tl, "lookup_track",
                        lambda *a, **k: {"status": "not_found", "message": "못 찾음", "track": None, "candidates": []})
    r = analyze_track("Zzq Nothing", "Zzq Nobody")
    assert r["found"] is False and r["status"] == "not_found" and r["message"] == "못 찾음"
