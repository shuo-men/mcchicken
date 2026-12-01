"""Tests for mcchicken.figure: feeding-area and cluster-threshold figures."""

import sys
from pathlib import Path

import pandas as pd
import pytest
from matplotlib import patches
from matplotlib.axes import Axes
from PIL import Image

from mcchicken.config import FEEDERS, FEEDING_Y_LOWER, FEEDING_Y_UPPER, H, W
from mcchicken.counting import count_frame
from mcchicken.figure import main, plot_cluster_threshold, plot_feeding_areas

SAMPLE_IMAGE = (
    Path(__file__).parent.parent
    / "Data"
    / "aws_labelled_data"
    / "images"
    / "frame_0000.jpeg"
)


def make_image(path: Path, size: tuple[int, int]) -> Path:
    Image.new("RGB", size).save(path)
    return path


def only_axes(fig) -> Axes:
    (ax,) = fig.axes
    return ax


def image_size_on_axes(ax: Axes) -> tuple[float, float]:
    """Width and height the image covers in data (label pixel) coordinates."""
    left, right, bottom, top = ax.images[0].get_extent()
    return abs(right - left), abs(bottom - top)


def rectangles(ax: Axes) -> list[patches.Rectangle]:
    return [p for p in ax.patches if isinstance(p, patches.Rectangle)]


def is_filled(rect: patches.Rectangle) -> bool:
    """Outlines use facecolor="none" (alpha 0); the highlighted feeder is filled red."""
    return rect.get_facecolor()[3] > 0


def x_range(rect: patches.Rectangle) -> tuple[float, float]:
    return rect.get_x(), rect.get_x() + rect.get_width()


# --- plot_feeding_areas -------------------------------------------------------------


def test_feeding_areas_patches_and_labels() -> None:
    """Notebook cell 5: the band, F2/F4/F5 outlined, F3 filled red; six labels + title."""
    ax = only_axes(plot_feeding_areas(SAMPLE_IMAGE))

    rects = rectangles(ax)
    assert len(rects) == 5
    band = rects[0]
    assert x_range(band) == (0, W)
    assert sorted([band.get_y(), band.get_y() + band.get_height()]) == [
        FEEDING_Y_UPPER,
        FEEDING_Y_LOWER,
    ]
    (filled,) = [r for r in rects if is_filled(r)]
    assert x_range(filled) == (738, 1302)  # F3, as in the notebook
    assert [t.get_text() for t in ax.texts] == [*FEEDERS, "Feeding area"]


@pytest.mark.parametrize("feeder", FEEDERS)
def test_highlight_matches_counting_rule(feeder: str) -> None:
    """The red area is exactly what count_frame counts as that feeder (left edge in, right edge out)."""
    ax = only_axes(plot_feeding_areas(SAMPLE_IMAGE, highlight=feeder))
    (red,) = [r for r in rectangles(ax) if is_filled(r)]
    left, right = x_range(red)
    y = (FEEDING_Y_UPPER + FEEDING_Y_LOWER) // 2

    inside = count_frame(pd.DataFrame({"x": [int(left), int(right) - 1], "y": [y, y]}))
    assert inside[feeder] == 2
    if right < W:  # the next feeder starts at the right edge
        assert count_frame(pd.DataFrame({"x": [int(right)], "y": [y]}))[feeder] == 0


def test_feeding_areas_unknown_feeder() -> None:
    with pytest.raises(ValueError, match="F7"):
        plot_feeding_areas(SAMPLE_IMAGE, highlight="F7")


def test_feeding_areas_full_size_frame() -> None:
    ax = only_axes(plot_feeding_areas(SAMPLE_IMAGE))
    assert image_size_on_axes(ax) == pytest.approx((W, H), abs=1)


def test_feeding_areas_resized_frame(tmp_path: Path) -> None:
    """Roboflow exported the validation frames at 2048 x 1536; the lines must still fit."""
    image = make_image(tmp_path / "valid.jpg", (2048, 1536))
    ax = only_axes(plot_feeding_areas(image))
    assert image_size_on_axes(ax) == pytest.approx((W, H), abs=1)


def test_feeding_areas_other_aspect_ratio(tmp_path: Path) -> None:
    """A square image is not a resized camera frame: stretching it would be wrong."""
    image = make_image(tmp_path / "square.png", (640, 640))
    with pytest.raises(ValueError, match="640x640"):
        plot_feeding_areas(image)


# --- plot_cluster_threshold ---------------------------------------------------------


def test_cluster_threshold_circle() -> None:
    ax = only_axes(
        plot_cluster_threshold(SAMPLE_IMAGE, center=(1955, 1075), radius=150)
    )

    (circle,) = ax.patches
    assert isinstance(circle, patches.Circle)
    assert circle.center == (1955, 1075)
    assert circle.radius == 150
    assert not circle.get_fill()


def test_cluster_threshold_resized_frame(tmp_path: Path) -> None:
    """radius is the network threshold in label pixels, so the image must be shown in label pixels."""
    image = make_image(tmp_path / "valid.jpg", (2048, 1536))
    ax = only_axes(plot_cluster_threshold(image))
    assert image_size_on_axes(ax) == pytest.approx((W, H), abs=1)


# --- main ---------------------------------------------------------------------------


def test_main_writes_figures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys, "argv", ["figure", str(SAMPLE_IMAGE), "--out-dir", str(tmp_path)]
    )

    main()

    assert (tmp_path / "feeding_area_annotation.png").exists()
    assert (tmp_path / "cluster_threshold.png").exists()
