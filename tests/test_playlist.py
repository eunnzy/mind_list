import pandas as pd
import pytest

from recommendation.playlist import arrange_flow, diversify


def make_df(rows):
    return pd.DataFrame(
        rows,
        columns=["track_name", "artists", "energy"],
        index=range(100, 100 + len(rows)),
    )


def test_removes_version_duplicates():
    ranked = make_df(
        [
            ("Give Me Your Forever", "Zack Tabudlo", 0.3),
            ("Give Me Your Forever (ft. Billkin)", "Zack Tabudlo;Billkin", 0.3),
            ("Give Me Your Forever - 2018 Remaster", "Zack Tabudlo", 0.3),
            ("Other Song", "Someone", 0.4),
        ]
    )
    result = diversify(ranked, n=4)
    assert list(result["track_name"]) == ["Give Me Your Forever", "Other Song"]


def test_artist_cap():
    ranked = make_df(
        [
            ("A1", "A", 0.1),
            ("A2", "A", 0.2),
            ("A3", "A", 0.3),
            ("B1", "B", 0.4),
            ("C1", "C", 0.5),
        ]
    )
    result = diversify(ranked, n=4, max_per_artist=2)
    assert list(result["track_name"]) == ["A1", "A2", "B1", "C1"]


def test_fills_up_when_artists_are_few():
    ranked = make_df([(f"A{i}", "A", 0.1 * i) for i in range(4)])
    result = diversify(ranked, n=4, max_per_artist=2)
    assert len(result) == 4


def test_returns_at_most_n_and_keeps_index():
    ranked = make_df([(f"S{i}", f"artist{i}", 0.1 * i) for i in range(6)])
    result = diversify(ranked, n=3)
    assert list(result.index) == [100, 101, 102]


def test_invalid_n_raises():
    with pytest.raises(ValueError):
        diversify(make_df([("A", "A", 0.1)]), n=0)


def flow_df():
    return make_df(
        [("a", "x", 0.5), ("b", "y", 0.1), ("c", "z", 0.9), ("d", "w", 0.3), ("e", "v", 0.7)]
    )


def test_flow_keep_does_not_change_order():
    result = arrange_flow(flow_df(), "keep")
    assert list(result["track_name"]) == ["a", "b", "c", "d", "e"]


def test_flow_up():
    result = arrange_flow(flow_df(), "up")
    assert list(result["energy"]) == [0.1, 0.3, 0.5, 0.7, 0.9]


def test_flow_down():
    result = arrange_flow(flow_df(), "down")
    assert list(result["energy"]) == [0.9, 0.7, 0.5, 0.3, 0.1]


def test_flow_arc_peaks_in_the_middle():
    energies = list(arrange_flow(flow_df(), "arc")["energy"])
    peak = energies.index(max(energies))
    assert energies[0] == min(energies)
    assert 0 < peak < len(energies) - 1


def test_invalid_flow_or_column_raises():
    with pytest.raises(ValueError):
        arrange_flow(flow_df(), "zigzag")
    with pytest.raises(ValueError):
        arrange_flow(flow_df(), "up", by="nothing")