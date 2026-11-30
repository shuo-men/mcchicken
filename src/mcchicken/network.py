"""Proximity-network statistics of resting chickens (port of network.ipynb)."""

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from networkx.algorithms import community
from scipy.spatial import distance

from mcchicken.config import FEEDER_X, FEEDING_Y_UPPER, FRAME_FREQ
from mcchicken.counting import time_of_day
from mcchicken.labels import list_label_files, read_label

STAT_COLUMNS = ["Max_deg", "Avg_clust_coeff", "Avg_clust_size", "Max_clust_size"]


def resting_area(df: pd.DataFrame) -> pd.DataFrame:
    """Keep chickens above the feeding band and away from the distorted image edges.

    The notebook hard-coded 1165 / 233 / 2339 here; use the shared constants instead.
    """
    return df[
        (df["y"] < FEEDING_Y_UPPER) & (df["x"] > FEEDER_X[0]) & (df["x"] < FEEDER_X[-1])
    ]


def build_graph(df: pd.DataFrame, threshold: float) -> nx.Graph:
    """Connect every pair of chickens closer than `threshold` pixels.

    networkx 3 removed from_numpy_matrix; from_numpy_array is its drop-in
    replacement. This is the only change needed to run on current networkx.
    """
    dm = distance.squareform(distance.pdist(df.values))
    return nx.from_numpy_array(np.where(dm < threshold, dm, 0))


def frame_stats(df: pd.DataFrame, threshold: float) -> dict[str, float]:
    """Graph statistics of one frame: max degree, clustering, community sizes."""
    graph = build_graph(df, threshold)
    stats: dict[str, float] = {
        "Max_deg": max(dict(graph.degree).values()),
        "Avg_clust_coeff": nx.average_clustering(graph),
    }
    comms = community.greedy_modularity_communities(graph)
    sizes = [len(c) for c in comms if len(c) > 2]  # ignore groups of 1-2 chickens
    # The notebook used a bare `except:`; max([]) raises ValueError when no group is left.
    try:
        stats["Avg_clust_size"] = float(np.mean(sizes))
        stats["Max_clust_size"] = max(sizes)
    except ValueError:
        stats["Avg_clust_size"] = 0
        stats["Max_clust_size"] = 0
    return stats


def stats_sequence(
    label_files: list[Path], start: str, threshold: float, freq: str = FRAME_FREQ
) -> pd.DataFrame:
    """Graph statistics of the resting chickens in every frame, indexed by time."""
    index = pd.date_range(start=start, periods=len(label_files), freq=freq)
    rows = [
        frame_stats(resting_area(read_label(path)), threshold) for path in label_files
    ]
    return pd.DataFrame(rows, index=index, columns=STAT_COLUMNS)


def plot_graph_stats(
    stats: pd.DataFrame, window: int, marks: dict[str, str] | None = None
) -> Figure:
    """Cluster statistics (left axis) and clustering coefficient (right axis) over time.

    `marks` maps a label to a time ("HH:MM:SS") drawn as a vertical line; the
    notebook hard-coded two of them ("Frame 1", "Frame 2") for the report figure.
    """
    x = time_of_day(pd.DatetimeIndex(stats.index))
    smooth = stats.rolling(window).mean()

    fig = Figure(figsize=(14, 6), layout="tight")
    ax1 = fig.subplots()
    ax1.plot(x, smooth["Max_deg"], label="Max node degree", color="blue")
    ax1.plot(
        x, smooth["Avg_clust_size"], label="Average cluster size", color="deepskyblue"
    )
    ax1.plot(x, smooth["Max_clust_size"], label="Max cluster size")
    ax1.set_xlabel("Time of day", fontsize=14)
    ax1.set_ylabel("Statistic", fontsize=14, color="royalblue")
    ax1.tick_params(axis="y", labelsize=14, labelcolor="royalblue")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    ax2 = ax1.twinx()
    ax2.plot(x, smooth["Avg_clust_coeff"], label="Average cluster coeff", color="red")
    ax2.set_ylabel("Avg clust coeff", fontsize=14, color="r")
    ax2.tick_params(axis="y", labelsize=14, labelcolor="r")

    for label, time in (marks or {}).items():
        t = pd.Timestamp(f"2000-01-01 {time}")
        ax1.axvline(t, color="limegreen")
        ax1.annotate(
            label,
            (t, 0.95),
            xycoords=("data", "axes fraction"),
            fontsize=13,
            bbox={"facecolor": "yellow", "edgecolor": "black", "alpha": 0.7},
        )

    ax1.set_title(
        f"Graph statistics within 1-hr period ({int(window / 3)}-min moving average)",
        fontsize=14,
    )
    ax1.legend(loc="upper left", fontsize=13)
    ax2.legend(loc="upper right", fontsize=13)
    return fig


def main() -> None:
    """Compute graph statistics for one detection run and save a CSV and a figure."""
    parser = argparse.ArgumentParser(
        description="Proximity-network statistics of resting chickens"
    )
    parser.add_argument(
        "label_dir", type=Path, help="YOLO label directory of one video"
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
        "--threshold", type=float, default=150, help="edge distance in pixels"
    )
    parser.add_argument(
        "--window", type=int, default=15, help="moving-average window in frames"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("outputs"), help="where to write results"
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stats = stats_sequence(
        list_label_files(args.label_dir), args.start, args.threshold, args.freq
    )
    stats.to_csv(args.out_dir / f"{args.label_dir.name}_graph_stats.csv")
    plot_graph_stats(stats, args.window).savefig(
        args.out_dir / f"{args.label_dir.name}_graph_stats.png"
    )
    print(f"results saved in {args.out_dir}")


if __name__ == "__main__":
    main()
