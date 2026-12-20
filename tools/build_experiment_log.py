"""Build the committed experiment log CSV from downloaded baseline summary files."""

from __future__ import annotations

import csv
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = REPO_ROOT / "results" / "experiment_log.csv"

VERSIONS = [
    {
        "version": "V1",
        "status": "failed_sanity_check",
        "code_commit": "063cc15",
        "notebook": "notebooks/03_baseline_training_v1.ipynb",
        "summary": "phase4_baseline_outputs_v1/outputs/baselines/summary.csv",
        "manifest": "data/public/manifests/deepfashion2_pilot_manifest.csv",
        "preprocess": "crop_raw_bug",
        "image_size": "224",
        "resize_size": "",
        "early_stopping_patience": "5",
        "notes": "Training cropped 224 from raw image before resize; fixed in V2.",
    },
    {
        "version": "V2",
        "status": "completed_original_manifest",
        "code_commit": "af582a8",
        "notebook": "notebooks/03_baseline_training_v2.ipynb",
        "summary": "phase4_baseline_outputs_v2/outputs/baselines/summary.csv",
        "manifest": "data/public/manifests/deepfashion2_pilot_manifest.csv",
        "preprocess": "crop",
        "image_size": "224",
        "resize_size": "256",
        "early_stopping_patience": "8",
        "notes": "Resize-before-crop; patience 8; ResNet-18 lr 0.0003.",
    },
    {
        "version": "V3",
        "status": "completed_cleaned_manifest_v2",
        "code_commit": "9d936a4",
        "notebook": "notebooks/03_baseline_training_v3.ipynb",
        "summary": "phase4_baseline_outputs_v3/outputs/baselines/summary.csv",
        "manifest": "data/public/manifests/deepfashion2_pilot_manifest_v2.csv",
        "preprocess": "crop",
        "image_size": "224",
        "resize_size": "256",
        "early_stopping_patience": "8",
        "notes": "Same settings as V2 on cleaned manifest v2.",
    },
    {
        "version": "V4",
        "status": "completed_letterbox_320",
        "code_commit": "731d780",
        "notebook": "notebooks/03_baseline_training_v4.ipynb",
        "summary": "phase4_baseline_outputs_v4/outputs/baselines/summary.csv",
        "manifest": "data/public/manifests/deepfashion2_pilot_manifest_v2.csv",
        "preprocess": "letterbox",
        "image_size": "320",
        "resize_size": "320",
        "early_stopping_patience": "8",
        "notes": "Full-image letterbox 320x320; horizontal flip only for training; same manifest v2 and settings as V3.",
    },
]

METRIC_COLUMNS = [
    "validation_0_5_macro_f1",
    "validation_tuned_macro_f1",
    "holdout_0_5_macro_f1",
    "holdout_tuned_macro_f1",
    "holdout_0_5_micro_f1",
    "holdout_0_5_subset_accuracy",
    "holdout_0_5_hamming_loss",
]

META_COLUMNS = [
    "version",
    "status",
    "code_commit",
    "notebook",
    "manifest",
    "preprocess",
    "image_size",
    "resize_size",
    "early_stopping_patience",
]

ROW_COLUMNS = [*META_COLUMNS, "model", "seed", "best_epoch", "epochs_run", *METRIC_COLUMNS, "notes"]


def build_rows() -> list[dict]:
    rows = []
    for version in VERSIONS:
        summary_path = REPO_ROOT / version["summary"]
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing local summary: {version['summary']}")
        with summary_path.open(encoding="utf-8", newline="") as handle:
            for source_row in csv.DictReader(handle):
                row = {column: version[column] for column in META_COLUMNS}
                for column in ("model", "seed", "best_epoch", "epochs_run", *METRIC_COLUMNS):
                    row[column] = source_row[column]
                row["notes"] = version["notes"]
                rows.append(row)
    return rows


def main() -> int:
    rows = build_rows()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ROW_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUTPUT_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
