"""Tests for mcchicken.labels: reading YOLO label files and listing a detection run."""

from pathlib import Path

import pytest

from mcchicken.config import H, W
from mcchicken.labels import empty_frame, list_label_files, load_frames, read_label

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


# --- load_frames ----------------------------------------------------------------


def write_run(label_dir: Path, chickens_per_frame: dict[int, int]) -> None:
    """Write YOLOv5-style label files: frame i gets n chickens; frames not listed get no file."""
    for i, n in chickens_per_frame.items():
        (label_dir / f"20201013_0100_{i}.txt").write_text("0 0.5 0.5 0.1 0.1\n" * n)


def test_empty_frame_matches_read_label(tmp_path: Path) -> None:
    """An empty frame has the same columns and dtypes as a frame read from a file."""
    label = tmp_path / "video_1.txt"
    label.write_text("0 0.5 0.5 0.1 0.1\n")

    expected = read_label(label).dtypes
    frame = empty_frame()

    assert len(frame) == 0
    assert frame.dtypes.equals(expected)


def test_load_frames_without_gaps(tmp_path: Path) -> None:
    write_run(tmp_path, {1: 1, 2: 2, 3: 3})

    assert [len(f) for f in load_frames(tmp_path)] == [1, 2, 3]


def test_load_frames_fills_missing_frame(tmp_path: Path) -> None:
    """YOLOv5 writes no file for a frame without detections: frame 3 has 0 chickens."""
    write_run(tmp_path, {1: 1, 2: 2, 4: 4, 5: 5})

    assert [len(f) for f in load_frames(tmp_path)] == [1, 2, 0, 4, 5]


def test_load_frames_first_frame_missing(tmp_path: Path) -> None:
    """YOLOv5 numbers frames from 1, so a run starting at _2 lost its first frame."""
    write_run(tmp_path, {2: 2, 3: 3})

    assert [len(f) for f in load_frames(tmp_path)] == [0, 2, 3]


def test_load_frames_n_frames_adds_trailing_empty_frames(tmp_path: Path) -> None:
    """Empty frames at the end leave no trace in the files; n_frames restores them."""
    write_run(tmp_path, {1: 1, 2: 2})

    assert [len(f) for f in load_frames(tmp_path, n_frames=4)] == [1, 2, 0, 0]


def test_load_frames_first_frame_zero(tmp_path: Path) -> None:
    """Runs numbered from 0 (like the sample data) need first_frame=0."""
    write_run(tmp_path, {0: 1, 1: 1})

    assert [len(f) for f in load_frames(tmp_path, first_frame=0)] == [1, 1]


def test_load_frames_rejects_frame_before_first(tmp_path: Path) -> None:
    write_run(tmp_path, {0: 1, 1: 1})

    with pytest.raises(ValueError, match="first_frame=1"):
        load_frames(tmp_path)


def test_load_frames_rejects_too_small_n_frames(tmp_path: Path) -> None:
    write_run(tmp_path, {1: 1, 2: 1, 3: 1})

    with pytest.raises(ValueError, match="n_frames=2"):
        load_frames(tmp_path, n_frames=2)


def test_load_frames_empty_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_frames(tmp_path)


def test_load_frames_sample_data() -> None:
    """The sample frames are numbered frame_0000 ... frame_0009, i.e. from 0."""
    frames = load_frames(DATA_DIR / "labels", first_frame=0)

    assert len(frames) == 10
    assert len(frames[0]) == len(read_label(DATA_DIR / "labels" / "frame_0000.txt"))
