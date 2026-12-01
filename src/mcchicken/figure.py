"""Explanatory figures of the report (port of plotting.ipynb cells 5-6)."""

import argparse
from pathlib import Path

from matplotlib import patches
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from PIL import Image

from mcchicken.config import FEEDER_X, FEEDERS, FEEDING_Y_LOWER, FEEDING_Y_UPPER, W, H


def show_frame(ax: Axes, image_path: Path) -> None:
    """Show a camera frame in the W x H pixel coordinates used by the labels.

    The boxes below are drawn in those coordinates, but Roboflow exported the
    validation frames at 2048 x 1536. extent= maps any resized frame onto
    0..W x 0..H; a different aspect ratio cannot be a resized frame.
    """
    with Image.open(image_path) as image:
        width, height = image.size
        if abs(width / height - W / H) > 0.01:
            raise ValueError(
                f"{image_path} is {width}x{height}, not a resized {W}x{H} camera frame"
            )
        ax.imshow(image, extent=(0, W, H, 0))


def plot_feeding_areas(image_path: Path, highlight: str = "F3") -> Figure:
    """..."""
    if highlight not in FEEDERS:
        raise ValueError(f"highlight must be one of {FEEDERS}, not {highlight!r}")
    fig = Figure(figsize=(10, 10))
    ax = fig.subplots()
    show_frame(ax, image_path)

    band_height = (
        FEEDING_Y_UPPER - FEEDING_Y_LOWER
    )  # negative: drawn upwards from the lower edge
    # Whole feeding band.
    ax.add_patch(
        patches.Rectangle(
            (0, FEEDING_Y_LOWER),
            W,
            band_height,
            linewidth=2,
            edgecolor="w",
            facecolor="none",
            linestyle=":",
        )
    )

    # Feeders F2..F5 have a left and right boundary; F1 and F6 run to the image edges.
    edges = [0, *FEEDER_X, W]
    for name, left, right in zip(FEEDERS, edges[:-1], edges[1:]):
        if name == highlight:
            ax.add_patch(
                patches.Rectangle(
                    (left, FEEDING_Y_LOWER),
                    right - left,
                    band_height,
                    linewidth=2,
                    color="r",
                    alpha=0.4,
                )
            )
        elif name not in ("F1", "F6"):
            ax.add_patch(
                patches.Rectangle(
                    (left, FEEDING_Y_LOWER),
                    right - left,
                    band_height,
                    linewidth=2,
                    edgecolor="w",
                    facecolor="none",
                    linestyle=":",
                )
            )
        # Label each feeder near its left edge, slightly below the top of the band.
        ax.annotate(
            name, (left + 40, FEEDING_Y_UPPER + 85), c="w", fontsize=20, weight="bold"
        )

    ax.annotate(
        "Feeding area", (80, FEEDING_Y_UPPER - 85), c="w", fontsize=20, weight="bold"
    )
    return fig


def plot_cluster_threshold(
    image_path: Path, center: tuple[int, int] = (1955, 1075), radius: float = 150
) -> Figure:
    """Show the network edge threshold as a circle around one chicken (cell 6).

    The notebook read the first frame of a video with OpenCV; the video is not in
    the repository, so this takes an image (any extracted frame) instead.
    `radius` should equal the --threshold used in network.py.
    """
    fig = Figure(figsize=(12, 12))
    ax = fig.subplots()
    show_frame(ax, image_path)
    ax.add_patch(
        patches.Circle(
            center, radius=radius, linewidth=3, color="r", ls="--", fill=False
        )
    )
    return fig


def main() -> None:
    """Draw the explanatory figures on a camera frame."""
    parser = argparse.ArgumentParser(
        description="Draw feeding-area and cluster-threshold figures"
    )
    parser.add_argument(
        "image", type=Path, help="a camera frame, e.g. a validation image"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("outputs"), help="where to write figures"
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_feeding_areas(args.image).savefig(
        args.out_dir / "feeding_area_annotation.png", bbox_inches="tight"
    )
    plot_cluster_threshold(args.image).savefig(
        args.out_dir / "cluster_threshold.png", bbox_inches="tight"
    )
    print(f"figures saved in {args.out_dir}")


if __name__ == "__main__":
    main()
