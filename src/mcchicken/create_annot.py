import argparse
from pathlib import Path

import pandas as pd


def annot_yolo(annot_file: str | Path, cats: list[str]) -> pd.DataFrame:
    """
    Prepares the annotation in YOLO format

    Input:
    annot_file: csv file containing Ground Truth annotations
    cats: List of object categories in proper order for model training

    Returns:
    df_ann: pandas dataframe with the following columns
            img_file int_category box_center_w box_center_h box_width box_height


    Note:
    YOLO data format: <object-class> <x_center> <y_center> <width> <height>
    """

    df_ann = pd.read_csv(annot_file)

    df_ann["int_category"] = df_ann["category"].apply(lambda x: cats.index(x))
    df_ann["box_center_w"] = df_ann["box_left"] + df_ann["box_width"] / 2
    df_ann["box_center_h"] = df_ann["box_top"] + df_ann["box_height"] / 2

    # scale box dimensions by image dimensions
    df_ann["box_center_w"] = df_ann["box_center_w"] / df_ann["img_width"]
    df_ann["box_center_h"] = df_ann["box_center_h"] / df_ann["img_height"]
    df_ann["box_width"] = df_ann["box_width"] / df_ann["img_width"]
    df_ann["box_height"] = df_ann["box_height"] / df_ann["img_height"]

    return df_ann


def save_annots(df_local: pd.DataFrame, out_dir: Path) -> None:
    """
    For every image in the dataset, save a text file with annotation in YOLO format

    Input:
    df_local: pandas dataframe with the following columns
              img_file int_category box_center_w box_center_h box_width box_height
    out_dir: Directory where the text files will be written
    """

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    unique_images = df_local["img_file"].unique()

    for image_file in unique_images:
        df_single_img_annots = df_local.loc[df_local.img_file == image_file]
        destination = out_dir / (Path(image_file).stem + ".txt")

        df_single_img_annots.to_csv(
            destination,
            index=False,
            header=False,
            sep=" ",
            float_format="%.4f",
            columns=[
                "int_category",
                "box_center_w",
                "box_center_h",
                "box_width",
                "box_height",
            ],
        )


def main() -> None:
    """Convert a ground-truth CSV into YOLO label files (one .txt per image)."""

    parser = argparse.ArgumentParser(
        description="Convert ground-truth CSV to YOLO label files"
    )
    parser.add_argument(
        "annot_file",
        type=Path,
        help="ground-truth CSV, e.g. Data/aws_labelled_data/annot.csv",
    )
    parser.add_argument(
        "out_dir", type=Path, help="directory to write the <image>.txt files"
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["chicken"],
        help="class names in training order",
    )
    args = parser.parse_args()

    df_annot = annot_yolo(args.annot_file, args.categories)
    save_annots(df_annot, args.out_dir)
    print(f"annotation files saved in {args.out_dir}")


if __name__ == "__main__":
    main()
