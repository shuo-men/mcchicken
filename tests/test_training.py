"""Tests for mcchicken.training: validation curves of YOLOv5 runs."""

import sys
from pathlib import Path

import pytest
from matplotlib.figure import Figure

from mcchicken.training import METRICS, main, plot_map, read_results

RUN_DIR = Path(__file__).parent.parent / "Code" / "yolov5" / "runs" / "train"
SAMPLE_RESULTS = RUN_DIR / "yolov5s_results" / "results.txt"


def write_results(path: Path, epochs: int, rows: int | None = None) -> Path:
    """Write a results.txt the way YOLOv5 train.py does (one line per finished epoch).

    Epoch e gets mAP@.5 = e / 100 and mAP@.5:.95 = e / 200, so a test can see
    which line ended up in which row.
    """
    lines = []
    for e in range(epochs if rows is None else rows):
        train = ("%10s" * 2 + "%10.4g" * 6) % (
            f"{e}/{epochs - 1}",
            "14G",
            0.05,
            1.0,
            0,
            1.05,
            500,
            1952,
        )
        val = ("%10.4g" * 7) % (0.9, 0.8, e / 100, e / 200, 0.02, 0.8, 0)
        lines.append(train + val)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


# --- read_results ----------------------------------------------------------------


def test_read_results_sample_run() -> None:
    """The yolov5s run in the repo: 200 epochs, metrics of the last line unchanged."""
    df = read_results(SAMPLE_RESULTS)

    assert list(df.columns) == [*METRICS, "Epoch"]
    assert len(df) == 200
    assert df["Epoch"].tolist() == list(range(200))
    assert df.iloc[-1][METRICS].tolist() == pytest.approx(
        [0.9525, 0.9387, 0.9746, 0.7117]
    )
    assert df[METRICS].stack().between(0, 1).all()  # P, R and mAP are fractions


def test_read_results_picks_validation_columns(tmp_path: Path) -> None:
    """Columns 8-11 are P, R, mAP@.5, mAP@.5:.95 (not the training losses)."""
    df = read_results(write_results(tmp_path / "results.txt", epochs=3))

    assert df["P"].tolist() == [0.9, 0.9, 0.9]
    assert df["R"].tolist() == [0.8, 0.8, 0.8]
    assert df["mAP@.5"].tolist() == pytest.approx([0, 0.01, 0.02])
    assert df["mAP@.5:.95"].tolist() == pytest.approx([0, 0.005, 0.01])


def test_read_results_shorter_run(tmp_path: Path) -> None:
    """A run trained with --epochs 50 has 50 lines, not 200."""
    df = read_results(write_results(tmp_path / "results.txt", epochs=50))

    assert df["Epoch"].tolist() == list(range(50))


def test_read_results_interrupted_run(tmp_path: Path) -> None:
    """A 200-epoch run stopped after epoch 119 has 120 lines."""
    df = read_results(write_results(tmp_path / "results.txt", epochs=200, rows=120))

    assert df["Epoch"].tolist() == list(range(120))
    assert df["mAP@.5"].iloc[-1] == pytest.approx(
        1.19
    )  # line of epoch 119 is at epoch 119


# --- plot_map / main -------------------------------------------------------------


def test_plot_map(tmp_path: Path) -> None:
    runs = {
        "small": read_results(write_results(tmp_path / "s.txt", epochs=10)),
        "medium": read_results(write_results(tmp_path / "m.txt", epochs=20)),
    }

    fig = plot_map(runs)

    assert isinstance(fig, Figure)
    left, right = fig.axes
    assert left.get_ylabel() == "mAP@.5"
    assert right.get_ylabel() == "mAP@.5:.95"
    for ax in (left, right):
        assert [line.get_label() for line in ax.lines] == ["small", "medium"]
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            "small",
            "medium",
        ]
    # x axis is the epoch of each run, so runs of different length can share a plot
    assert list(left.lines[1].get_xdata()) == list(range(20))


def test_main_writes_figure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    other = write_results(tmp_path / "yolov5m_results" / "results.txt", epochs=30)
    output = tmp_path / "out" / "map.png"
    monkeypatch.setattr(
        sys,
        "argv",
        ["training", str(SAMPLE_RESULTS), str(other), "--output", str(output)],
    )

    main()

    assert output.exists()
