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