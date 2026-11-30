"""Tests for mcchicken.counting: counting chickens in the feeding band and at each feeder.

Points on a boundary follow one rule: the feeding band includes its edges
(1165 <= y <= 1645) and a feeder boundary belongs to the feeder on its right.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from mcchicken.config import FEEDERS, FEEDING_Y_LOWER, FEEDING_Y_UPPER
from mcchicken.counting import (
    COLUMNS,
    count_frame,
    count_sequence,
    main,
    plot_region_across_days,
    plot_stacked,
    time_of_day,
)
from mcchicken.labels import load_frames

DATA_DIR = Path(__file__).parent.parent / "Data" / "aws_labelled_data"

IN_BAND_Y = 1400  # between FEEDING_Y_UPPER (1165) and FEEDING_Y_LOWER (1645)


def make_df(*points: tuple[int, int]) -> pd.DataFrame:
    """Chicken centres in pixels, in the same shape that read_label returns."""
    return pd.DataFrame(list(points), columns=["x", "y"], dtype=int)


# --- count_frame --------------------------------------------------------------


def test_count_frame_example() -> None:
    """A small frame worked out by hand."""
    df = make_df(
        (100, IN_BAND_Y),  # F1
        (1000, IN_BAND_Y),  # F3
        (1100, 1500),  # F3
        (1000, 500),  # above the band: not feeding
        (2500, 1900),  # below the band: not feeding
    )

    assert count_frame(df) == {
        "Total": 5,
        "Feeding": 3,
        "Not feeding": 2,
        "F1": 1, "F2": 0, "F3": 2, "F4": 0, "F5": 0, "F6": 0,
    }  # fmt: skip


@pytest.mark.parametrize(
    ("x", "feeder"),
    [(100, "F1"), (500, "F2"), (1000, "F3"), (1500, "F4"), (2100, "F5"), (2500, "F6")],
)
def test_count_frame_each_feeder(x: int, feeder: str) -> None:
    """A chicken in the middle of each feeder is counted there and nowhere else."""
    counts = count_frame(make_df((x, IN_BAND_Y)))

    assert counts[feeder] == 1
    assert sum(counts[f] for f in FEEDERS) == 1


@pytest.mark.parametrize(
    ("x", "feeder"),
    [
        (232, "F1"),
        (233, "F2"),
        (737, "F2"),
        (738, "F3"),
        (1302, "F4"),
        (1883, "F5"),
        (2339, "F6"),
    ],
)
def test_count_frame_feeder_boundaries(x: int, feeder: str) -> None:
    """A boundary belongs to the feeder on its right (F2 is 233 <= x < 738)."""
    counts = count_frame(make_df((x, IN_BAND_Y)))

    assert counts[feeder] == 1
    assert sum(counts[f] for f in FEEDERS) == 1


@pytest.mark.parametrize("y", [FEEDING_Y_UPPER, FEEDING_Y_LOWER])
def test_count_frame_band_edges_are_feeding(y: int) -> None:
    """The edges of the feeding band count as feeding, and so must be in a feeder."""
    counts = count_frame(make_df((1000, y)))

    assert counts["Feeding"] == 1
    assert counts["F3"] == 1


def test_count_frame_keys_in_notebook_order() -> None:
    """The keys (and so the CSV columns) keep the order of the notebook."""
    assert list(count_frame(make_df((100, IN_BAND_Y)))) == COLUMNS


def test_count_frame_empty() -> None:
    """A frame without chickens gives zero everywhere."""
    assert set(count_frame(make_df()).values()) == {0}


def test_count_frame_totals_add_up() -> None:
    """Feeding + Not feeding = Total, and feeders add up to Feeding."""
    rng = np.random.default_rng(0)
    xs = rng.choice(
        [100, 233, 500, 738, 1000, 1302, 1500, 1883, 2100, 2339, 2500], size=200
    )
    ys = rng.choice([300, 1165, 1200, 1400, 1600, 1645, 1800], size=200)
    counts = count_frame(make_df(*zip(xs, ys)))

    assert counts["Total"] == 200
    assert counts["Feeding"] + counts["Not feeding"] == counts["Total"]
    assert sum(counts[f] for f in FEEDERS) == counts["Feeding"]


# --- count_sequence -----------------------------------------------------------


def test_count_sequence_one_row_per_frame() -> None:
    """One row per frame, indexed every 19 s from the start time."""
    frames = [
        make_df((1000, IN_BAND_Y)),  # F3
        make_df((1000, 500)),  # not feeding
        make_df((1000, IN_BAND_Y), (1000, 500)),
    ]

    counts = count_sequence(frames, start="2020-10-13 07:19:26")

    assert list(counts.columns) == COLUMNS
    assert list(counts.index) == list(
        pd.date_range("2020-10-13 07:19:26", periods=3, freq="19s")
    )
    assert counts["Total"].tolist() == [1, 1, 2]
    assert counts["F3"].tolist() == [1, 0, 1]
    assert counts["Not feeding"].tolist() == [0, 1, 1]


def test_count_sequence_keeps_time_after_missing_frame(tmp_path: Path) -> None:
    """Frame 3 has no label file (no detections); frame 4 must still be at start + 3 x 19 s."""
    for i in [1, 2, 4, 5]:
        (tmp_path / f"20201013_0100_{i}.txt").write_text("0 0.4 0.72 0.1 0.1\n" * i)

    counts = count_sequence(load_frames(tmp_path), start="2020-10-13 01:19:26")

    assert counts["Total"].tolist() == [1, 2, 0, 4, 5]
    assert counts.index[3] == pd.Timestamp("2020-10-13 01:20:23")


def test_count_sequence_feeders_add_up_on_sample_data() -> None:
    """In every real frame, the feeders together hold exactly the feeding chickens."""
    counts = count_sequence(
        load_frames(DATA_DIR / "labels", first_frame=0), start="07:00:00"
    )

    assert (counts[FEEDERS].sum(axis=1) == counts["Feeding"]).all()


def test_count_sequence_sample_data() -> None:
    """Snapshot of the sample data, so that later changes cannot alter it unnoticed."""
    counts = count_sequence(
        load_frames(DATA_DIR / "labels", first_frame=0), start="07:00:00"
    )

    assert len(counts) == 10
    assert counts.iloc[0].tolist() == [154, 51, 103, 5, 8, 9, 8, 11, 10]


# --- time_of_day --------------------------------------------------------------


def test_time_of_day_aligns_different_days() -> None:
    """The same clock time on different dates maps to the same point on the x axis."""
    day1 = time_of_day(pd.DatetimeIndex(["2020-10-13 07:19:26"]))
    day2 = time_of_day(pd.DatetimeIndex(["2020-10-17 07:19:26"]))

    assert day1.equals(day2)
    assert day1[0].strftime("%H:%M:%S") == "07:19:26"


# --- plots --------------------------------------------------------------------


@pytest.fixture
def sample_counts() -> pd.DataFrame:
    return count_sequence(
        load_frames(DATA_DIR / "labels", first_frame=0), start="07:00:00"
    )


def test_plot_region_across_days_one_line_per_day(sample_counts: pd.DataFrame) -> None:
    fig = plot_region_across_days(
        {"13 Oct": sample_counts, "15 Oct": sample_counts}, "F3", window=3
    )

    assert isinstance(fig, Figure)
    assert len(fig.axes[0].lines) == 2


def test_plot_stacked_one_area_per_feeder(sample_counts: pd.DataFrame) -> None:
    fig = plot_stacked(sample_counts, ["F2", "F3", "F4", "F5"], window=3)

    assert len(fig.axes[0].collections) == 4


# --- main ---------------------------------------------------------------------


def test_main_writes_csv_and_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the command line as a user would; monkeypatch replaces sys.argv for this test only."""
    argv = [
        "counting",
        str(DATA_DIR / "labels"),
        "--start",
        "07:00:00",
        "--first-frame",
        "0",
        "--window",
        "3",
        "--out-dir",
        str(tmp_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    main()

    assert len(pd.read_csv(tmp_path / "labels_counts.csv")) == 10
    assert (tmp_path / "count_F3_days.png").exists()
    assert (tmp_path / "count_stacked.png").exists()
