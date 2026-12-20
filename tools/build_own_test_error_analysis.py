"""Describe errors of the primary V4 model on the frozen own test set.

Reads the saved test predictions (no model inference, no tuning) and writes:
- all test error rows for ResNet-18 seed 123 at threshold 0.5,
- the manually cause-labelled 12-example gallery table and summary JSON,
- a 12-example contact sheet with true and predicted labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.common import LABELS, REPO_ROOT

DEFAULT_MANIFEST = REPO_ROOT / "data" / "test" / "manifests" / "test_manifest.csv"
DEFAULT_PREDICTIONS = (
    REPO_ROOT / "results" / "test_evaluation" / "predictions" / "resnet18_seed123_test_predictions.csv"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "test_evaluation" / "errors"

SELECTED = [
    ("mall_013", "Hanging rack hides garment shape"),
    ("mall_196", "Hanging rack hides garment shape"),
    ("mall_163", "Crowded rack or distant view"),
    ("mall_004", "Crowded rack or distant view"),
    ("mall_073", "Outerwear missed or confused"),
    ("mall_041", "Outerwear missed or confused"),
    ("mall_061", "Outerwear missed or confused"),
    ("mall_121", "Dress vs separates or skirt"),
    ("mall_033", "Dress vs separates or skirt"),
    ("mall_002", "Dress vs separates or skirt"),
    ("mall_165", "Close crop or blurred view"),
    ("mall_050", "Close crop or blurred view"),
]

CAUSE_COLORS = {
    "Hanging rack hides garment shape": (217, 119, 6),
    "Crowded rack or distant view": (37, 99, 235),
    "Outerwear missed or confused": (220, 38, 38),
    "Dress vs separates or skirt": (124, 58, 237),
    "Close crop or blurred view": (13, 148, 136),
}


def label_names(row: dict[str, str], prefix: str) -> list[str]:
    return [label for label in LABELS if int(row[f"{prefix}_{label}"]) == 1]


def error_row(row: dict[str, str], manifest_row: dict[str, str]) -> dict[str, object]:
    true_labels = label_names(row, "true")
    predicted_labels = label_names(row, "pred")
    false_positives = [label for label in predicted_labels if label not in true_labels]
    false_negatives = [label for label in true_labels if label not in predicted_labels]
    wrong_confidences = []
    for label in LABELS:
        true_bit = int(row[f"true_{label}"])
        pred_bit = int(row[f"pred_{label}"])
        probability = float(row[f"prob_{label}"])
        if pred_bit == 1 and true_bit == 0:
            wrong_confidences.append(probability)
        elif true_bit == 1 and pred_bit == 0:
            wrong_confidences.append(1.0 - probability)
    return {
        "image_id": row["image_id"],
        "relative_path": manifest_row["relative_path"],
        "true_labels": ";".join(true_labels),
        "predicted_labels": ";".join(predicted_labels),
        "false_positives": ";".join(false_positives),
        "false_negatives": ";".join(false_negatives),
        "error_count": len(false_positives) + len(false_negatives),
        "max_error_confidence": round(max(wrong_confidences), 4),
    }


def wrap_labels(prefix: str, labels: str, width: int = 46) -> str:
    """Wrap on semicolons so long label names are never split."""
    tokens = [token for token in labels.split(";") if token]
    if not tokens:
        return prefix + "none"
    lines = []
    current = prefix
    for token in tokens:
        separator = "" if current == prefix else ";"
        if len(current) + len(separator) + len(token) > width and current != prefix:
            lines.append(current)
            current = prefix + token
        else:
            current += separator + token
    lines.append(current)
    return "\n".join(lines)


def load_font(size: int, bold: bool = False):
    try:
        from matplotlib import font_manager

        family = "DejaVu Sans"
        path = font_manager.findfont(font_manager.FontProperties(family=family, weight="bold" if bold else "normal"))
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def build_gallery(records: list[dict[str, object]], output_path: Path) -> None:
    cols, rows = 4, 3
    cell_w, cell_h = 380, 470
    photo_h = 298
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    font_id = load_font(13, bold=False)
    font_label = load_font(14, bold=True)
    font_cause = load_font(13, bold=False)

    for index, record in enumerate(records):
        col, row = index % cols, index // cols
        x0, y0 = col * cell_w, row * cell_h
        draw.rectangle(
            [x0 + 4, y0 + 4, x0 + cell_w - 5, y0 + cell_h - 5],
            outline=(219, 228, 238),
            width=2,
        )
        image_path = REPO_ROOT / str(record["relative_path"])
        with Image.open(image_path) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
        thumb = ImageOps.contain(image, (cell_w - 20, photo_h))
        px = x0 + (cell_w - thumb.width) // 2
        py = y0 + 8 + (photo_h - thumb.height) // 2
        sheet.paste(thumb, (px, py))

        color = CAUSE_COLORS[str(record["cause"])]
        bar_y = y0 + photo_h + 12
        draw.rectangle([x0 + 10, bar_y, x0 + cell_w - 11, bar_y + 5], fill=color)

        text_y = bar_y + 12
        draw.text((x0 + 12, text_y), f"#{index + 1:02d}  {record['image_id']}", font=font_id, fill=(100, 116, 139))
        text_y += 20
        true_text = wrap_labels("T: ", str(record["true_labels"]))
        pred_text = wrap_labels("P: ", str(record["predicted_labels"]))
        draw.multiline_text((x0 + 12, text_y), true_text, font=font_label, fill=(16, 42, 67), spacing=2)
        true_lines = true_text.count("\n") + 1
        text_y += true_lines * 17 + 4
        draw.multiline_text((x0 + 12, text_y), pred_text, font=font_label, fill=(16, 42, 67), spacing=2)
        pred_lines = pred_text.count("\n") + 1
        text_y += pred_lines * 17 + 4
        cause_text = textwrap.fill("Cause: " + str(record["cause"]), width=46)
        draw.multiline_text((x0 + 12, text_y), cause_text, font=font_cause, fill=color, spacing=2)

    sheet.save(output_path, quality=92)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    manifest_rows = {
        row["image_id"]: row for row in csv.DictReader(args.manifest.open(encoding="utf-8"))
    }
    prediction_rows = list(csv.DictReader(args.predictions.open(encoding="utf-8")))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_errors = []
    per_label = {label: {"tp": 0, "fp": 0, "fn": 0} for label in LABELS}
    for row in prediction_rows:
        true_labels = label_names(row, "true")
        predicted_labels = label_names(row, "pred")
        for label in LABELS:
            true_bit = int(row[f"true_{label}"])
            pred_bit = int(row[f"pred_{label}"])
            if true_bit == 1 and pred_bit == 1:
                per_label[label]["tp"] += 1
            elif true_bit == 1 and pred_bit == 0:
                per_label[label]["fn"] += 1
            elif true_bit == 0 and pred_bit == 1:
                per_label[label]["fp"] += 1
        if true_labels != predicted_labels:
            all_errors.append(error_row(row, manifest_rows[row["image_id"]]))

    error_by_id = {record["image_id"]: record for record in all_errors}
    selected_records = []
    for image_id, cause in SELECTED:
        if image_id not in error_by_id:
            raise ValueError(f"Selected test error not found: {image_id}")
        record = dict(error_by_id[image_id])
        record["cause"] = cause
        selected_records.append(record)

    errors_path = args.output_dir / "resnet18_seed123_test_errors.csv"
    with errors_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_errors[0].keys()))
        writer.writeheader()
        writer.writerows(all_errors)

    selected_path = args.output_dir / "resnet18_seed123_test_top12_causes.csv"
    with selected_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_errors[0].keys()) + ["cause"])
        writer.writeheader()
        writer.writerows(selected_records)

    cause_counts: dict[str, int] = {}
    for record in selected_records:
        cause = str(record["cause"])
        cause_counts[cause] = cause_counts.get(cause, 0) + 1

    summary = {
        "model": "resnet18",
        "seed": 123,
        "threshold": 0.5,
        "source_predictions": "results/test_evaluation/predictions/resnet18_seed123_test_predictions.csv",
        "num_images": len(prediction_rows),
        "images_with_error": len(all_errors),
        "images_fully_correct": len(prediction_rows) - len(all_errors),
        "percent_images_with_error": round(len(all_errors) / len(prediction_rows) * 100, 1),
        "per_label": {
            label: {**counts, "positives": counts["tp"] + counts["fn"]}
            for label, counts in per_label.items()
        },
        "top12_causes": cause_counts,
        "top12_examples": [
            {
                "image_id": record["image_id"],
                "relative_path": record["relative_path"],
                "true_labels": record["true_labels"],
                "predicted_labels": record["predicted_labels"],
                "cause": record["cause"],
            }
            for record in selected_records
        ],
    }
    (args.output_dir / "own_test_error_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    build_gallery(selected_records, args.output_dir / "own_test_error_gallery_12.jpg")
    print(
        f"images with error: {len(all_errors)}/{len(prediction_rows)}; "
        f"wrote {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
