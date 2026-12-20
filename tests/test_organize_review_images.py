from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from src.data.common import LABELS
from src.data.organize_review_images import (
    _review_filename,
    organize_rows,
    rows_from_dataframes,
    rows_from_manifest,
)


def _make_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=(120, 30, 200)).save(path, format="JPEG")


def _review_row(image_id: str, split: str, labels: list[str], others: list[str] | None = None) -> dict:
    source_frame, image_name = image_id.split("/")
    row = {
        "deepfashion2_image_id": image_id,
        "source_frame": source_frame,
        "source_image_name": image_name,
        "image_rel_path": f"deepfashion2_original_images/{source_frame}/image/{image_name}",
        "split": split,
        "other_present": int(bool(others)),
        "other_categories": ";".join(others or []),
    }
    row.update({label: int(label in labels) for label in LABELS})
    row["label_count"] = len(labels)
    return row


def test_review_filename_encodes_labels_order_and_others():
    row = _review_row(
        "validation/000007.jpg",
        "train",
        ["upper_clothing", "skirt", "outerwear"],
        ["shorts", "vest"],
    )
    assert _review_filename(row) == (
        "skirt_outerwear_upper_clothing__other-shorts-vest__validation_000007.jpg"
    )


def test_rows_from_manifest_skips_other_only_rows(tmp_path):
    rows = [
        _review_row("train/000001.jpg", "train", ["dress"]),
        _review_row("train/000002.jpg", "train", [], ["shorts"]),
        _review_row("validation/000003.jpg", "validation", ["trousers", "upper_clothing"]),
    ]
    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    loaded, info = rows_from_manifest(manifest_path)
    assert len(loaded) == 2
    assert info["rows_in_source"] == 3
    assert info["skipped_without_mapped_labels"] == 1


def test_organize_rows_uses_split_folders_and_label_filenames(tmp_path):
    images_root = tmp_path / "DeepFashion2"
    _make_image(images_root / "deepfashion2_original_images/train/image/000001.jpg")
    _make_image(images_root / "deepfashion2_original_images/train/image/000002.jpg")
    _make_image(images_root / "deepfashion2_original_images/validation/image/000003.jpg")

    rows = [
        _review_row("train/000001.jpg", "train", ["dress"], ["shorts"]),
        _review_row("train/000002.jpg", "train", ["trousers", "upper_clothing"]),
        _review_row("validation/000003.jpg", "holdout", ["dress"]),
        _review_row("validation/000004.jpg", "holdout", ["dress"]),
    ]
    output_dir = tmp_path / "review"
    summary = organize_rows(rows, images_root=images_root, output_dir=output_dir, link_mode="copy")

    assert summary["images_linked"] == 3
    assert summary["missing_files"] == 1
    assert summary["by_split"]["train"]["images"] == 2
    assert summary["by_split"]["holdout"]["images"] == 1
    assert (output_dir / "train/dress__other-shorts__train_000001.jpg").is_file()
    assert (output_dir / "train/trousers_upper_clothing__train_000002.jpg").is_file()
    assert (output_dir / "holdout/dress__validation_000003.jpg").is_file()
    assert not (output_dir / "holdout/dress__validation_000004.jpg").exists()

    index_rows = list(csv.DictReader((output_dir / "review_index.csv").open(encoding="utf-8")))
    assert len(index_rows) == 3
    assert {row["split"] for row in index_rows} == {"train", "holdout"}
    assert "other-shorts" in index_rows[0]["review_path"]
    assert index_rows[0]["labels"] == "dress"
    assert index_rows[0]["other_categories"] == "shorts"
    missing_rows = list(csv.DictReader((output_dir / "missing_files.csv").open(encoding="utf-8")))
    assert missing_rows == [
        {
            "deepfashion2_image_id": "validation/000004.jpg",
            "image_rel_path": "deepfashion2_original_images/validation/image/000004.jpg",
        }
    ]
    saved = json.loads((output_dir / "review_summary.json").read_text(encoding="utf-8"))
    assert saved["label_combinations"]["dress"] == 2


def test_organize_rows_refuses_non_empty_output(tmp_path):
    output_dir = tmp_path / "review"
    output_dir.mkdir()
    (output_dir / "existing.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        organize_rows([], images_root=tmp_path, output_dir=output_dir, link_mode="copy")
    assert (output_dir / "existing.txt").read_text(encoding="utf-8") == "keep"


def test_rows_from_dataframes_organizes_all_eligible_by_source_frame(tmp_path):
    images_root = tmp_path / "DeepFashion2"
    for source, names in (("train", ["000001.jpg", "000002.jpg", "000003.jpg"]), ("validation", ["000004.jpg"])):
        for name in names:
            _make_image(
                images_root
                / f"deepfashion2_original_images/{source}/image/{name}"
            )
    train_df = tmp_path / "train.csv"
    validation_df = tmp_path / "validation.csv"
    pd.DataFrame(
        [
            {
                "path": "/kaggle/input/DeepFashion2/deepfashion2_original_images/train/image/000001.jpg",
                "category_name": "short sleeve top",
            },
            {
                "path": "/kaggle/input/DeepFashion2/deepfashion2_original_images/train/image/000001.jpg",
                "category_name": "skirt",
            },
            {
                "path": "/kaggle/input/DeepFashion2/deepfashion2_original_images/train/image/000002.jpg",
                "category_name": "shorts",
            },
            {
                "path": "/kaggle/input/DeepFashion2/deepfashion2_original_images/train/image/000003.jpg",
                "category_name": "long sleeve outwear",
            },
        ]
    ).to_csv(train_df, index=False)
    pd.DataFrame(
        [
            {
                "path": "/kaggle/input/DeepFashion2/deepfashion2_original_images/validation/image/000004.jpg",
                "category_name": "trousers",
            }
        ]
    ).to_csv(validation_df, index=False)
    config_path = tmp_path / "deepfashion2.yaml"
    config_path.write_text(
        "source:\n"
        "  dataframes:\n"
        f"    train: {train_df.as_posix()}\n"
        f"    validation: {validation_df.as_posix()}\n",
        encoding="utf-8",
    )

    rows, info = rows_from_dataframes(config_path)
    assert info["rows_in_source"] == 4
    assert info["skipped_without_mapped_labels"] == 1
    assert len(rows) == 3

    output_dir = tmp_path / "review"
    summary = organize_rows(rows, images_root=images_root, output_dir=output_dir, link_mode="copy")
    assert summary["images_linked"] == 3
    assert summary["by_split"]["train"]["images"] == 2
    assert summary["by_split"]["validation"]["images"] == 1
    assert (output_dir / "train/skirt_upper_clothing__train_000001.jpg").is_file()
    assert (output_dir / "train/outerwear__train_000003.jpg").is_file()
    assert (output_dir / "validation/trousers__validation_000004.jpg").is_file()
