"""Select and summarize prediction errors for manual error analysis."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

from ..data.common import LABELS
from .predictions import load_prediction_csv

ERROR_COLUMNS = [
    "image_id",
    "split",
    "true_labels",
    "predicted_labels",
    "false_positives",
    "false_negatives",
    "error_count",
    "max_error_confidence",
]


def build_error_rows(
    prediction_frame: pd.DataFrame,
    *,
    labels: tuple[str, ...] = LABELS,
    limit: int | None = None,
) -> list[dict]:
    """Return one row per image with at least one wrong label, sorted by errors and confidence."""
    true_columns = [f"true_{label}" for label in labels]
    prob_columns = [f"prob_{label}" for label in labels]
    pred_columns = [f"pred_{label}" for label in labels]
    required = [*true_columns, *prob_columns, *pred_columns]
    missing = [column for column in required if column not in prediction_frame.columns]
    if missing:
        raise ValueError(f"Prediction frame is missing columns: {missing}")
    rows = []
    for _, record in prediction_frame.iterrows():
        true_bits = [int(record[column]) for column in true_columns]
        pred_bits = [int(record[column]) for column in pred_columns]
        probabilities = [float(record[column]) for column in prob_columns]
        false_positives = []
        false_negatives = []
        error_confidences = []
        for index, label in enumerate(labels):
            if pred_bits[index] == true_bits[index]:
                continue
            if pred_bits[index] == 1:
                false_positives.append(label)
                error_confidences.append(probabilities[index])
            else:
                false_negatives.append(label)
                error_confidences.append(1.0 - probabilities[index])
        if not false_positives and not false_negatives:
            continue
        image_id = (
            record["deepfashion2_image_id"]
            if "deepfashion2_image_id" in record.index
            else record["image_id"]
        )
        rows.append(
            {
                "image_id": str(image_id),
                "split": str(record.get("split", "")),
                "true_labels": ";".join(
                    label for label, bit in zip(labels, true_bits) if bit == 1
                ),
                "predicted_labels": ";".join(
                    label for label, bit in zip(labels, pred_bits) if bit == 1
                ),
                "false_positives": ";".join(false_positives),
                "false_negatives": ";".join(false_negatives),
                "error_count": len(false_positives) + len(false_negatives),
                "max_error_confidence": round(max(error_confidences), 4),
            }
        )
    rows.sort(key=lambda row: (-row["error_count"], -row["max_error_confidence"], row["image_id"]))
    if limit is not None:
        rows = rows[: int(limit)]
    return rows


def write_error_rows(rows: list[dict], path: Path | str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(ERROR_COLUMNS)
    if any(str(row.get("cause", "")).strip() for row in rows):
        fieldnames.append("cause")
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def error_rows_from_csv(
    predictions_path: Path | str,
    *,
    labels: tuple[str, ...] = LABELS,
    limit: int | None = None,
) -> list[dict]:
    frame, _, _ = load_prediction_csv(predictions_path, labels=labels)
    return build_error_rows(frame, labels=labels, limit=limit)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List prediction errors for manual error analysis.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    rows = error_rows_from_csv(args.predictions, limit=args.limit)
    write_error_rows(rows, args.output_csv)
    print(f"Wrote {len(rows)} error rows to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
