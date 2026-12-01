"""Counting chickens in the feeding band and at each feeder (port of counting.ipynb)."""

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import pandas as pd
from matplotlib.figure import Figure

from mcchicken.config import (
    FEEDER_X,
    FEEDERS,
    FEEDING_Y_LOWER,
    FEEDING_Y_UPPER,
    FRAME_FREQ,
)
from mcchicken.labels import load_frames

COLUMNS = ["Total", "Feeding", "Not feeding", *FEEDERS]  # same order as the notebook


def count_frame(df: pd.DataFrame) -> dict[str, int]:
    """Count chickens in total, feeding / not feeding, and at each feeder F1..F6.

    A chicken is feeding when FEEDING_Y_UPPER <= y <= FEEDING_Y_LOWER.
    A feeder boundary belongs to the feeder on its right (F2 is 233 <= x < 738),
    so every feeding chicken is in exactly one feeder.
    """
    # One definition of the band, used for both "Feeding" and the feeders.
    in_band = (df["y"] >= FEEDING_Y_UPPER) & (df["y"] <= FEEDING_Y_LOWER)
    counts: dict[str, int] = {"Total": len(df), "Feeding": int(in_band.sum())}
    counts["Not feeding"] = counts["Total"] - counts["Feeding"]

    # Same rule [left, right) for every feeder; F1 and F6 are open to the image edges.
    lefts = [float("-inf"), *FEEDER_X]
    rights = [*FEEDER_X, float("inf")]
    for name, left, right in zip(FEEDERS, lefts, rights, strict=True):
        counts[name] = int((in_band & (df["x"] >= left) & (df["x"] < right)).sum())
    return counts


def count_sequence(
    frames: list[pd.DataFrame], start: str, freq: str = FRAME_FREQ
) -> pd.DataFrame:
    """Count every frame of one video; rows are indexed by frame time (cell 2 loop)."""
    index = pd.date_range(start=start, periods=len(frames), freq=freq)
    rows = [count_frame(df) for df in frames]
    return pd.DataFrame(rows, index=index, columns=COLUMNS)


def time_of_day(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Move timestamps onto one reference day so that different days overlap."""
    return pd.Timestamp("2000-01-01") + (index - index.normalize())


def plot_region_across_days(
    counts_by_day: dict[str, pd.DataFrame], region: str, window: int
) -> Figure:
    """Moving average of one region (e.g. 'F3') for several days on one axis (cell 2)."""
    fig = Figure(figsize=(14, 6))
    ax = fig.subplots()
    for label, counts in counts_by_day.items():
        x = time_of_day(pd.DatetimeIndex(counts.index))
        ax.plot(x, counts[region].rolling(window).mean(), label=label)
    # The notebook wrote int(window / 3): one frame is ~20 s, so 3 frames ~ 1 min.
    ax.set_title(
        f"Count of chickens ({region}) ({int(window / 3)}-min moving average)",
        fontsize=14,
    )
    ax.set_xlabel("Time of day", fontsize=14)
    ax.set_ylabel("Count", fontsize=14)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M")) # type: ignore[no-untyped-call]
    ax.legend(fontsize=13)
    return fig


def plot_stacked(counts: pd.DataFrame, feeders: list[str], window: int) -> Figure:
    """Stacked area plot of the moving-average count at each feeder (cell 4)."""
    fig = Figure(figsize=(14, 6))
    ax = fig.subplots()
    # The notebook sliced [14:] by hand for window=15; dropna() does the same for any window.
    counts[feeders].rolling(window).mean().dropna().plot.area(ax=ax)
    ax.set_title("Stacked plot of feeder counts", fontsize=14)
    ax.set_xlabel("Time of day", fontsize=14)
    ax.set_ylabel("Count", fontsize=14)
    ax.legend(fontsize=13)
    return fig


def main() -> None:
    """Count chickens for one or more detection runs and save CSVs and figures."""
    parser = argparse.ArgumentParser(
        description="Count chickens at each feeder from YOLO labels"
    )
    parser.add_argument(
        "label_dirs",
        nargs="+",
        type=Path,
        help="one YOLO label directory per video/day",
    )
    parser.add_argument(
        "--start",
        default="07:19:26",
        help="time of the first frame (default: %(default)s)",
    )
    parser.add_argument(
        "--freq", default=FRAME_FREQ, help="time between frames (default: %(default)s)"
    )
    parser.add_argument(
        "--region",
        default="F3",
        help="region compared across days (default: %(default)s)",
    )
    parser.add_argument(
        "--window", type=int, default=15, help="moving-average window in frames"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("outputs"), help="where to write results"
    )
    parser.add_argument(
        "--first-frame",
        type=int,
        default=1,
        help="number of the first frame (YOLOv5: 1)",
    )
    parser.add_argument(
        "--n-frames",
        type=int,
        help="frames in the video, if the last ones had no detections",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    counts_by_day: dict[str, pd.DataFrame] = {}
    for label_dir in args.label_dirs:
        counts = count_sequence(
            load_frames(label_dir, args.first_frame, args.n_frames),
            args.start,
            args.freq,
        )
        counts.to_csv(args.out_dir / f"{label_dir.name}_counts.csv")
        counts_by_day[label_dir.name] = counts

    plot_region_across_days(counts_by_day, args.region, args.window).savefig(
        args.out_dir / f"count_{args.region}_days.png"
    )
    # The notebook stacked F2-F5 only (F1 and F6 are at the distorted image edges).
    last = list(counts_by_day.values())[-1]
    plot_stacked(last, ["F2", "F3", "F4", "F5"], args.window).savefig(
        args.out_dir / "count_stacked.png"
    )
    print(f"results saved in {args.out_dir}")


if __name__ == "__main__":
    main()
