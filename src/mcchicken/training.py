"""Validation curves of the YOLOv5 training runs (port of plotting.ipynb cells 1-4)."""

import argparse
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

METRICS = ["P", "R", "mAP@.5", "mAP@.5:.95"]


def read_results(path: Path) -> pd.DataFrame:
    """Read a YOLOv5 results.txt and return P, R, mAP@.5, mAP@.5:.95 plus an Epoch column.

    Column 0 is "epoch/last_epoch" (e.g. "12/199"); columns 8-11 hold the
    validation metrics. The epoch is read from column 0 instead of assuming
    200 epochs, so shorter or interrupted runs work too.
    Fields are split on whitespace: read_fwf guessed column widths from the
    first 100 lines and cut "100/199" to "00/199".
    """
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        usecols=[0, 8, 9, 10, 11],
        names=["epoch/last", *METRICS],
    )
    df["Epoch"] = df.pop("epoch/last").str.split("/").str[0].astype(int)
    return df


def plot_map(results_by_model: dict[str, pd.DataFrame]) -> Figure:
    """Validation mAP@.5 (left) and mAP@.5:.95 (right) per epoch for each model."""
    fig = Figure(figsize=(20, 10))
    axs = fig.subplots(1, 2)
    for ax, metric in zip(axs, ["mAP@.5", "mAP@.5:.95"]):
        for label, results in results_by_model.items():
            ax.plot(results["Epoch"], results[metric], label=label)
        ax.set_xlabel("Epoch", fontsize=18)
        ax.set_ylabel(metric, fontsize=18)
        ax.set_title(f"Val performance ({metric}) during training", fontsize=20)
        ax.legend(fontsize=18)
    return fig


def main() -> None:
    """Plot validation mAP curves from one or more results.txt files."""
    parser = argparse.ArgumentParser(
        description="Plot validation mAP of YOLOv5 training runs"
    )
    parser.add_argument(
        "results",
        nargs="+",
        type=Path,
        help="results.txt files; legend uses the parent dir name",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/map.png"), help="figure to write"
    )
    args = parser.parse_args()

    # The notebook hard-coded yolov5s_results and yolov5m_results; the latter is missing from the repo.
    results = {path.parent.name: read_results(path) for path in args.results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot_map(results).savefig(args.output)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
