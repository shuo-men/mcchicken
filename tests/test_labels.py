"""Tests for mcchicken.labels: reading YOLO label files and listing a detection run."""

from pathlib import Path

import pytest

from mcchicken.config import H, W
from mcchicken.labels import list_label_files, read_label

DATA_DIR = Path(__file__).parent.parent / "Data" / "aws_labelled_data"


# --- read_label ---------------------------------------------------------------


def test_read_label_converts_to_pixels(tmp_path: Path) -> None:
    """Normalised centres (0-1) are multiplied by the frame size."""
    label = tmp_path / "video_1.txt"
    label.write_text("0 0.5 0.5 0.1 0.1\n")

    df = read_label(label)

    assert list(df.columns) == ["x", "y"]
    assert df["x"].tolist() == [W // 2]  # 0.5 * 2592 = 1296
    assert df["y"].tolist() == [H // 2]  # 0.5 * 1944 = 972


def test_read_label_truncates_instead_of_rounding(tmp_path: Path) -> None:
    """astype(int) cuts off the decimals, as in the notebook: 1749.6 -> 1749, not 1750."""
    label = tmp_path / "video_1.txt"
    label.write_text("0 0.1 0.9 0.1 0.1\n")  # x = 259.2, y = 1749.6

    df = read_label(label)

    assert df["x"].tolist() == [259]
    assert df["y"].tolist() == [1749]


def test_read_label_one_row_per_chicken(tmp_path: Path) -> None:
    """Each line is one detected chicken; the box size (columns 3-4) is ignored."""
    label = tmp_path / "video_1.txt"
    label.write_text("0 0.1 0.1 0.05 0.05\n0 0.2 0.2 0.05 0.05\n0 0.3 0.3 0.05 0.05\n")

    assert len(read_label(label)) == 3


def test_read_label_empty_file(tmp_path: Path) -> None:
    """An empty label file means no chicken in the frame."""
    label = tmp_path / "video_1.txt"
    label.write_text("")

    assert len(read_label(label)) == 0


def test_read_label_sample_data() -> None:
    """The real label file in the repository: one row per line, all inside the frame."""
    label = DATA_DIR / "labels" / "frame_0000.txt"
    n_lines = len(label.read_text().splitlines())

    df = read_label(label)

    assert len(df) == n_lines
    assert df["x"].between(0, W - 1).all()
    assert df["y"].between(0, H - 1).all()


# --- list_label_files ---------------------------------------------------------


def test_list_label_files_sorts_by_frame_number(tmp_path: Path) -> None:
    """A plain sorted() would give _1, _10, _2; the frame number must decide the order."""
    for i in [10, 2, 1]:
        (tmp_path / f"20201013_0700_{i}.txt").write_text("")

    names = [p.name for p in list_label_files(tmp_path)]

    assert names == [
        "20201013_0700_1.txt",
        "20201013_0700_2.txt",
        "20201013_0700_10.txt",
    ]


def test_list_label_files_ignores_other_files(tmp_path: Path) -> None:
    """Only *.txt files belong to the detection run."""
    (tmp_path / "video_1.txt").write_text("")
    (tmp_path / "video_1.jpg").write_text("")

    assert [p.name for p in list_label_files(tmp_path)] == ["video_1.txt"]


def test_list_label_files_without_frame_number(tmp_path: Path) -> None:
    """A .txt file with no trailing _<number> cannot be placed in time."""
    (tmp_path / "notes.txt").write_text("")

    with pytest.raises(ValueError, match="notes.txt"):
        list_label_files(tmp_path)


def test_list_label_files_sample_data() -> None:
    """The 10 sample frames frame_0000 ... frame_0009 come back in order."""
    files = list_label_files(DATA_DIR / "labels")

    assert [p.name for p in files] == [f"frame_{i:04d}.txt" for i in range(10)]
