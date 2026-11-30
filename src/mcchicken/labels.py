"""Reading YOLOv5 `--save-txt` label files."""

import re
from pathlib import Path

import pandas as pd

from mcchicken.config import H, W


def read_label(path: Path) -> pd.DataFrame:
    """Read one YOLO label file and return chicken centres in pixels (columns x, y)."""
    df = pd.read_csv(path, header=None, sep=" ", usecols=[1, 2], names=["x", "y"])
    df["x"] = (df["x"] * W).astype(int)
    df["y"] = (df["y"] * H).astype(int)
    return df


def _frame_number(path: Path) -> int:
    """Return the trailing frame number of a label file, e.g. 'xxx_12.txt' -> 12."""
    match = re.search(r"_(\d+)$", path.stem)
    if match is None:
        raise ValueError(f"no frame number in {path.name}")
    return int(match.group(1))


def list_label_files(label_dir: Path) -> list[Path]:
    """List the *.txt files of one detection run, sorted by frame number.

    A plain sorted() would put '_10.txt' before '_2.txt', so sort numerically.
    """
    return sorted(label_dir.glob("*.txt"), key=_frame_number)


def empty_frame() -> pd.DataFrame:
    """A frame without detections, with the same columns and dtypes as read_label."""
    return pd.DataFrame({"x": pd.Series(dtype=int), "y": pd.Series(dtype=int)})


def load_frames(
    label_dir: Path, first_frame: int = 1, n_frames: int | None = None
) -> list[pd.DataFrame]:
    """Read one detection run as a list of frames in time order.

    YOLOv5 numbers video frames from 1 and writes no file for a frame without
    detections, so a missing number is a frame with zero chickens. Frames after
    the last file cannot be seen from the files alone: pass n_frames (the
    number of frames in the video) to include them.
    """
    files = {_frame_number(p): p for p in list_label_files(label_dir)}
    if not files:
        raise FileNotFoundError(f"no label files in {label_dir}")
    if min(files) < first_frame:
        raise ValueError(f"frame {min(files)} comes before first_frame={first_frame}")
    last = max(files) if n_frames is None else first_frame + n_frames - 1
    if last < max(files):
        raise ValueError(f"n_frames={n_frames} is too small: frame {max(files)} exists")
    return [
        read_label(files[i]) if i in files else empty_frame()
        for i in range(first_frame, last + 1)
    ]
