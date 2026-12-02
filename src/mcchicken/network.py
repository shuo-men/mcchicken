"""Proximity-network statistics of resting chickens (port of network.ipynb)."""

from __future__ import annotations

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
from mcchicken.labels import load_frames

STAT_COLUMNS = ["Max_deg", "Avg_clust_coeff", "Avg_clust_size", "Max_clust_size"]


def resting_area(df: pd.DataFrame) -> pd.DataFrame:
    """Keep chickens above the feeding band and away from the distorted image edges.

    The notebook hard-coded 1165 / 233 / 2339 here; use the shared constants instead.
    """
    return df[
        (df["y"] < FEEDING_Y_UPPER) & (df["x"] > FEEDER_X[0]) & (df["x"] < FEEDER_X[-1])
    ]


def build_graph(df: pd.DataFrame, threshold: float) -> nx.Graph[int]:
    """Connect every pair of chickens closer than `threshold` pixels.

    Nodes are 0 .. len(df)-1 in row order. The graph is built from the list of
    close pairs: squareform() turns an empty frame into a 1x1 matrix (a node
    that does not exist), and the notebook's np.where(dm < t, dm, 0) dropped
    the edge between two detections at distance 0.
    """
    graph: nx.Graph[int] = nx.Graph()
    graph.add_nodes_from(range(len(df)))
    if len(df) >= 2:
        dm = distance.squareform(distance.pdist(df[["x", "y"]].to_numpy(dtype=float)))
        # each pair once, no self-loops
        rows, cols = np.nonzero(np.triu(dm < threshold, k=1))
        graph.add_edges_from(zip(rows.tolist(), cols.tolist()))
    return graph


def frame_stats(df: pd.DataFrame, threshold: float) -> dict[str, float]:
    """Graph statistics of one frame: max degree, clustering, community sizes."""
    graph = build_graph(df, threshold)
    if graph.number_of_nodes() == 0:  # no resting chicken in this frame
        return {
            "Max_deg": 0,
            "Avg_clust_coeff": 0.0,
            "Avg_clust_size": 0.0,
            "Max_clust_size": 0,
        }

    comms = community.greedy_modularity_communities(graph)
    sizes = [len(c) for c in comms if len(c) > 2]  # ignore groups of 1-2 chickens
    return {
        "Max_deg": max(degree for _, degree in graph.degree),
        "Avg_clust_coeff": nx.average_clustering(graph),
        "Avg_clust_size": float(np.mean(sizes)) if sizes else 0.0,
        "Max_clust_size": max(sizes, default=0),
    }


def stats_sequence(
    frames: list[pd.DataFrame], start: str, threshold: float, freq: str = FRAME_FREQ
) -> pd.DataFrame:
    """Graph statistics of the resting chickens in every frame, indexed by time."""
    index = pd.date_range(start=start, periods=len(frames), freq=freq)
    rows = [frame_stats(resting_area(df), threshold) for df in frames]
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
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M")) # type: ignore[no-untyped-call]

    ax2 = ax1.twinx()
    ax2.plot(x, smooth["Avg_clust_coeff"], label="Average cluster coeff", color="red")
    ax2.set_ylabel("Avg clust coeff", fontsize=14, color="r")
    ax2.tick_params(axis="y", labelsize=14, labelcolor="r")

    for label, time in (marks or {}).items():
        t = pd.Timestamp(f"2000-01-01 {time}")
        ax1.axvline(mdates.date2num(t), color="limegreen") # type: ignore[no-untyped-call]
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
    frames = load_frames(args.label_dir, args.first_frame, args.n_frames)
    stats = stats_sequence(frames, args.start, args.threshold, args.freq)
    stats.to_csv(args.out_dir / f"{args.label_dir.name}_graph_stats.csv")
    plot_graph_stats(stats, args.window).savefig(
        args.out_dir / f"{args.label_dir.name}_graph_stats.png"
    )
    print(f"results saved in {args.out_dir}")


if __name__ == "__main__":
    main()
