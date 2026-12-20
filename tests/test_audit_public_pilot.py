from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

from src.data.audit_public_pilot import run_audit
from src.data.common import LABELS


def _make_pattern(path: Path, seed: int, brightness: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    pixels = np.zeros((160, 160, 3), dtype=np.uint8)
    pixels[:, :, 0] = np.linspace(20, 230, 160, dtype=np.uint8)[None, :]
    pixels[:, :, 1] = np.linspace(220, 20, 160, dtype=np.uint8)[:, None]
    pixels[:, :, 2] = rng.integers(0, 80, size=(160, 160), dtype=np.uint8)
    image = Image.fromarray(pixels, mode="RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle([35, 45, 120, 135], fill=(250, 250, 250), outline=(10, 10, 10), width=3)
    draw.line([45, 60, 110, 125], fill=(200, 20, 20), width=5)
    if brightness != 1.0:
        image = ImageEnhance.Brightness(image).enhance(brightness)
    image.save(path, format="JPEG", quality=92)


def _manifest_row(image_id: str, split: str, filename: str, label: str, width: int = 160, height: int = 160) -> dict:
    row = {
        "deepfashion2_image_id": image_id,
        "source_frame": split,
        "source_image_name": filename,
        "image_rel_path": f"deepfashion2_original_images/{split}/image/{filename}",
        "group_id": f"group_{image_id}",
        "pair_id": image_id,
        "source_id": "shop",
        "split": split,
    }
    row.update({name: int(name == label) for name in LABELS})
    row.update(
        {
            "label_count": 1,
            "mapped_categories": label,
            "other_present": 0,
            "other_categories": "",
            "instance_count": 1,
            "img_width": width,
            "img_height": height,
        }
    )
    return row


def test_run_audit_detects_cross_split_duplicates_and_writes_sheets(tmp_path):
    images_root = tmp_path / "DeepFashion2"
    train_a = images_root / "deepfashion2_original_images/train/image/000001.jpg"
    validation_copy = images_root / "deepfashion2_original_images/validation/image/000002.jpg"
    holdout_near = images_root / "deepfashion2_original_images/holdout/image/000003.jpg"
    train_unique = images_root / "deepfashion2_original_images/train/image/000004.jpg"

    _make_pattern(train_a, seed=1)
    validation_copy.parent.mkdir(parents=True, exist_ok=True)
    validation_copy.write_bytes(train_a.read_bytes())
    _make_pattern(holdout_near, seed=1, brightness=1.06)
    _make_pattern(train_unique, seed=99)

    rows = [
        _manifest_row("train/000001.jpg", "train", "000001.jpg", "dress"),
        _manifest_row("validation/000002.jpg", "validation", "000002.jpg", "dress"),
        _manifest_row("holdout/000003.jpg", "holdout", "000003.jpg", "dress"),
        _manifest_row("train/000004.jpg", "train", "000004.jpg", "upper_clothing"),
    ]
    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    output_dir = tmp_path / "audit"
    summary = run_audit(manifest_path, images_root, output_dir, make_sheets=True, seed=42)

    assert summary["manifest"]["rows"] == 4
    assert summary["manifest"]["duplicate_image_ids"] == 0
    assert summary["manifest"]["groups_in_multiple_splits"] == 0
    assert summary["manifest"]["manifest_consistency_issues"] == []
    assert summary["manifest"]["images_without_labels"] == 0
    assert summary["images"]["checked"] == 4
    assert summary["images"]["readable"] == 4
    assert summary["images"]["errors"] == 0
    assert summary["duplicates"]["exact_group_count"] == 1
    assert summary["duplicates"]["exact_cross_split_group_count"] == 1
    assert summary["duplicates"]["near_cross_split_count"] >= 1
    assert summary["duplicates"]["closest_cross_split"]
    assert summary["duplicates"]["closest_cross_split"][0]["exact_duplicate"] is True

    for filename in (
        "audit_summary.json",
        "audit_report.md",
        "manifest_issues.csv",
        "image_issues.csv",
        "exact_duplicates.csv",
        "near_duplicate_candidates.csv",
        "closest_cross_split_pairs.csv",
        "contact_sheets/label_dress.jpg",
        "contact_sheets/near_duplicate_pairs.jpg",
    ):
        assert (output_dir / filename).is_file(), filename

    saved = json.loads((output_dir / "audit_summary.json").read_text(encoding="utf-8"))
    assert saved["duplicates"]["exact_cross_split_group_count"] == 1
    report = (output_dir / "audit_report.md").read_text(encoding="utf-8")
    assert report.startswith("# DeepFashion2 pilot audit report")
    assert str(tmp_path) not in report
