"""Smoke tests for create_annot against the checked-in AWS label data."""

import pytest
from pathlib import Path
from mcchicken.create_annot import annot_yolo, save_annots


DATA_DIR = Path(__file__).parent.parent / "Data" / "aws_labelled_data"

def test_simple_box(tmp_path: Path) -> None:
    """Test that a simple box annotation is correctly converted to YOLO format."""
    csv = tmp_path / "simple_box.csv"
    csv.write_text(
        "img_file,category,box_left,box_top,box_height,box_width,img_width,img_height\n"
        "image.jpg,chicken,10,20,40,30,100,200\n"
    )
    df = annot_yolo(csv, ["chicken"])
    assert df["box_center_w"][0] == pytest.approx(0.25)  # (10 + 30/2) / 100
    assert df["box_center_h"][0] == pytest.approx(0.2)  # (20 + 40/2) / 200
    assert df["box_width"][0] == pytest.approx(0.3)  # 30 / 100
    assert df["box_height"][0] == pytest.approx(0.2)  # 40 / 200

def test_sample_as_original(tmp_path: Path) -> None:
    """Test that the sample AWS label data is correctly converted to YOLO format."""
    
    csv = DATA_DIR / "annot.csv"
    df = annot_yolo(csv, ["chicken"])
    save_annots(df, tmp_path)

    expected_files = sorted((DATA_DIR / "labels").glob("*.txt"))
    assert len(expected_files) == 10
    for expected_file in expected_files:
        actual_file = tmp_path / expected_file.name
        assert actual_file.exists()
        assert actual_file.read_text().split() == expected_file.read_text().split()