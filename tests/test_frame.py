"""Tests for mcchicken.frame: keep one frame every N seconds of a video."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from mcchicken.frame import extract_frames, main, output_path, write_frames


class FakeCapture:
    """Stands in for cv2.VideoCapture: read() gives the frames, then (False, None)."""

    def __init__(self, n_frames: int) -> None:
        self.frames = iter(range(n_frames))  # frame i is just the number i

    def read(self) -> tuple[bool, int | None]:
        frame = next(self.frames, None)
        return frame is not None, frame


class FakeWriter:
    """Stands in for cv2.VideoWriter: remembers what was written."""

    def __init__(self) -> None:
        self.written: list[int | None] = []

    def write(self, frame: int | None) -> None:
        self.written.append(frame)


def make_video(path: Path, n_frames: int, fps: int) -> Path:
    """Write a small grey video; frame i has brightness 5 * i, so it can be recognised."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(n_frames):
        writer.write(np.full((48, 64, 3), 5 * i, dtype=np.uint8))
    writer.release()
    return path


def read_video(path: Path) -> list[np.ndarray]:
    vidcap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        success, frame = vidcap.read()
        if not success:
            break
        frames.append(frame)
    vidcap.release()
    return frames


# --- write_frames -----------------------------------------------------------------


def test_write_frames_keeps_one_frame_every_n_seconds() -> None:
    """2 fps, every 3 s: frames 0, 6, 12 of 13."""
    out = FakeWriter()
    write_frames(FakeCapture(13), out, fps=2, second=3)
    assert out.written == [0, 6, 12]


def test_write_frames_stops_at_end_of_video() -> None:
    """12 frames: after frame 11, read() fails at counter 12 (a multiple of 6)."""
    out = FakeWriter()
    write_frames(FakeCapture(12), out, fps=2, second=3)
    assert out.written == [0, 6]  # no None for the failed read


def test_write_frames_empty_video() -> None:
    out = FakeWriter()
    write_frames(FakeCapture(0), out, fps=2, second=3)
    assert out.written == []


# --- output_path ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("video", "expected"),
    [
        ("20201017_0700.mp4", "20201017_0700.avi"),  # the notebook's file names
        ("map.mp4", "map.avi"),  # starts with a letter of "mp4"
        ("4k_pen.mp4", "4k_pen.avi"),
        ("videos/clip.MP4", "videos/clip.avi"),  # upper-case suffix
        ("clip.mov", "clip.avi"),  # other container
    ],
)
def test_output_path(video: str, expected: str) -> None:
    assert output_path(Path(video)) == Path(expected)


def test_output_path_refuses_to_overwrite_input() -> None:
    with pytest.raises(ValueError, match="overwrite"):
        output_path(Path("clip.avi"))


# --- extract_frames / main --------------------------------------------------------


def test_extract_frames(tmp_path: Path) -> None:
    """50 frames at 10 fps, one every 2 s: frames 0, 20, 40 in a 2 fps .avi."""
    video = make_video(tmp_path / "clip.mp4", n_frames=50, fps=10)

    output = extract_frames(video, second=2, out_fps=2)

    assert output == tmp_path / "clip.avi"
    frames = read_video(output)
    assert [f.shape for f in frames] == [(48, 64, 3)] * 3
    assert [f.mean() for f in frames] == pytest.approx(
        [0, 100, 200], abs=10
    )  # lossy codecs
    vidcap = cv2.VideoCapture(str(output))
    assert vidcap.get(cv2.CAP_PROP_FPS) == 2
    vidcap.release()


@pytest.mark.parametrize("name", ["clip.MP4", "clip.mov"])
def test_extract_frames_uses_output_path(tmp_path: Path, name: str) -> None:
    """extract_frames must name its output with output_path(), whatever the input suffix."""
    video = make_video(tmp_path / name, n_frames=20, fps=10)

    output = extract_frames(video, second=1)

    assert output == tmp_path / "clip.avi"
    assert output.exists()


def test_extract_frames_missing_video(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_frames(tmp_path / "missing.mp4")


def test_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = make_video(tmp_path / "clip.mp4", n_frames=50, fps=10)
    monkeypatch.setattr(sys, "argv", ["frame", str(video), "--second", "2"])

    main()

    assert (tmp_path / "clip.avi").exists()
    assert "clip.avi" in capsys.readouterr().out
