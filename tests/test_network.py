"""Tests for mcchicken.network: proximity graph of resting chickens."""

import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest
from matplotlib.figure import Figure

from mcchicken.config import FEEDER_X, FEEDING_Y_UPPER
from mcchicken.labels import load_frames
from mcchicken.network import (
    STAT_COLUMNS,
    build_graph,
    frame_stats,
    main,
    plot_graph_stats,
    resting_area,
    stats_sequence,
)

DATA_DIR = Path(__file__).parent.parent / "Data" / "aws_labelled_data"
THRESHOLD = 150

# Two tight groups of 4 chickens (every pair < 150 px apart), far from each
# other, plus one chicken that is far from everybody.
TWO_GROUPS = [
    (500, 500), (510, 500), (500, 510), (510, 510),
    (1500, 500), (1510, 500), (1500, 510), (1510, 510),
    (1000, 900),
]  # fmt: skip


def make_df(*points: tuple[int, int]) -> pd.DataFrame:
    return pd.DataFrame(list(points), columns=["x", "y"], dtype=int)


def edges(graph) -> set[frozenset[int]]:
    """Edges as a set of unordered pairs, so (0, 1) and (1, 0) compare equal."""
    return {frozenset(e) for e in graph.edges}


# --- resting_area -------------------------------------------------------------


@pytest.mark.parametrize(
    ("x", "y", "kept"),
    [
        (1000, 500, True),
        (1000, FEEDING_Y_UPPER - 1, True),
        (1000, FEEDING_Y_UPPER, False),  # top edge of the feeding band
        (1000, 1400, False),  # inside the feeding band
        (FEEDER_X[0], 500, False),  # left edge (distorted area)
        (FEEDER_X[0] + 1, 500, True),
        (FEEDER_X[-1], 500, False),  # right edge
        (FEEDER_X[-1] - 1, 500, True),
    ],
)
def test_resting_area(x: int, y: int, kept: bool) -> None:
    assert len(resting_area(make_df((x, y)))) == int(kept)


# --- build_graph ----------------------------------------------------------------


def test_build_graph_connects_close_chickens() -> None:
    df = make_df((0, 0), (100, 0), (0, 100), (1000, 1000))  # triangle + one far away
    graph = build_graph(df, THRESHOLD)
    assert graph.number_of_nodes() == 4
    assert edges(graph) == {frozenset({0, 1}), frozenset({0, 2}), frozenset({1, 2})}


def test_build_graph_threshold_is_exclusive() -> None:
    assert build_graph(make_df((0, 0), (150, 0)), THRESHOLD).number_of_edges() == 0
    assert build_graph(make_df((0, 0), (149, 0)), THRESHOLD).number_of_edges() == 1


# --- frame_stats ----------------------------------------------------------------


def test_frame_stats_two_groups() -> None:
    stats = frame_stats(make_df(*TWO_GROUPS), THRESHOLD)
    assert stats["Max_deg"] == 3  # each chicken touches the other 3 in its group
    assert stats["Avg_clust_coeff"] == pytest.approx(
        8 / 9
    )  # 8 nodes with 1.0, 1 with 0.0
    assert stats["Avg_clust_size"] == 4
    assert stats["Max_clust_size"] == 4


def test_frame_stats_ignores_groups_of_two() -> None:
    stats = frame_stats(make_df((0, 0), (10, 0), (1000, 1000), (1010, 1000)), THRESHOLD)
    assert stats["Max_deg"] == 1
    assert stats["Avg_clust_size"] == 0
    assert stats["Max_clust_size"] == 0


@pytest.mark.parametrize("points", [[(500, 500)], [(0, 0), (1000, 1000)]])
def test_frame_stats_without_edges(points: list[tuple[int, int]]) -> None:
    stats = frame_stats(make_df(*points), THRESHOLD)
    assert stats == {
        "Max_deg": 0,
        "Avg_clust_coeff": 0.0,
        "Avg_clust_size": 0,
        "Max_clust_size": 0,
    }


# --- stats_sequence / plot / main ---------------------------------------------


def test_stats_sequence_sample_data() -> None:
    frames = load_frames(DATA_DIR / "labels", first_frame=0, n_frames=10)
    stats = stats_sequence(frames, "07:00:00", THRESHOLD)
    assert len(stats) == 10
    assert list(stats.columns) == STAT_COLUMNS
    assert (stats.index[1] - stats.index[0]) == pd.Timedelta(seconds=19)
    assert (
        stats["Max_deg"] > 0
    ).all()  # every sample frame has chickens close together


def test_plot_graph_stats() -> None:
    frames = load_frames(DATA_DIR / "labels", first_frame=0, n_frames=10)
    stats = stats_sequence(frames, "07:00:00", THRESHOLD)
    fig = plot_graph_stats(stats, window=3, marks={"Frame 1": "07:01:00"})
    assert isinstance(fig, Figure)
    left, right = fig.axes
    assert len(left.lines) == 4  # 3 statistics + 1 vertical mark
    assert len(right.lines) == 1


def test_main_writes_csv_and_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = [
        "network",
        str(DATA_DIR / "labels"),
        "--start",
        "07:00:00",
        "--window",
        "3",
        "--first-frame",
        "0",
        "--out-dir",
        str(tmp_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    assert len(pd.read_csv(tmp_path / "labels_graph_stats.csv")) == 10
    assert (tmp_path / "labels_graph_stats.png").exists()


def test_build_graph_empty_frame_has_no_node() -> None:
    assert build_graph(make_df(), THRESHOLD).number_of_nodes() == 0


def test_build_graph_connects_duplicate_detections() -> None:
    assert build_graph(make_df((10, 10), (10, 10)), THRESHOLD).number_of_edges() == 1


def test_frame_stats_no_cluster_without_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame_stats(make_df((0, 0), (1000, 1000)), THRESHOLD)


def test_main_keeps_time_after_missing_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "video_1.txt").write_text("0 0.5 0.3 0.1 0.1\n")
    (labels / "video_3.txt").write_text(
        "0 0.5 0.3 0.1 0.1\n"
    )  # frame 2: no detection, no file
    monkeypatch.setattr(
        sys, "argv", ["network", str(labels), "--out-dir", str(tmp_path / "out")]
    )
    main()
    assert len(pd.read_csv(tmp_path / "out" / "labels_graph_stats.csv")) == 3
    stats = pd.read_csv(
        tmp_path / "out" / "labels_graph_stats.csv", index_col=0, parse_dates=True
    )
    assert len(stats) == 3
    assert stats["Max_deg"].tolist() == [0, 0, 0]  # one chicken per frame: no neighbour
    assert stats.index[2] - stats.index[0] == pd.Timedelta(seconds=38)


def test_frame_stats_empty_frame() -> None:
    """A frame without resting chickens (now possible via load_frames) gives zeros, silently."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stats = frame_stats(make_df(), THRESHOLD)
    assert stats == {
        "Max_deg": 0,
        "Avg_clust_coeff": 0.0,
        "Avg_clust_size": 0,
        "Max_clust_size": 0,
    }


def test_stats_sequence_keeps_time_after_missing_frame() -> None:
    """Frame 2 is empty (no label file); frame 3 stays at start + 2 x 19 s."""
    frames = [make_df(*TWO_GROUPS), make_df(), make_df(*TWO_GROUPS)]
    stats = stats_sequence(frames, "2020-10-13 01:19:26", THRESHOLD)
    assert stats["Max_deg"].tolist() == [3, 0, 3]
    assert stats.index[2] == pd.Timestamp("2020-10-13 01:20:04")


def test_stats_sequence_sample_data_unchanged() -> None:
    """Rebuilding the graph from close pairs gives the same numbers as the notebook's method."""
    stats = stats_sequence(
        load_frames(DATA_DIR / "labels", first_frame=0), "07:00:00", THRESHOLD
    )
    assert stats.iloc[0].tolist() == pytest.approx([8, 0.30505494505494507, 5.375, 12])
