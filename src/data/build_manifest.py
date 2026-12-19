"""Step 8 - build the test manifest CSV and test statistics JSON."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from .common import LABELS, REPO_ROOT, labels_from_vector, parse_folder_labels, vector_to_string

MANIFEST_COLUMNS = [
    "image_id",
    "filename",
    "relative_path",
    "folder",
    "dress",
    "trousers",
    "skirt",
    "outerwear",
    "upper_clothing",
    "width",
    "height",
    "format",
    "mode",
    "file_size_bytes",
    "sha256",
    "validation_status",
    "issues",
]


def _manifest_rows(records: list[dict]) -> list[dict]:
    """Convert validation records into manifest rows with the required columns."""
    rows = []
    for record in records:
        row = {
            "image_id": record["image_id"],
            "filename": record["filename"],
            "relative_path": record["relative_path"],
            "folder": record["folder"],
            **{label: int(record[label]) for label in LABELS},
            "width": record["width"],
            "height": record["height"],
            "format": record["format"],
            "mode": record["mode"],
            "file_size_bytes": record["file_size_bytes"],
            "sha256": record["sha256"],
            "validation_status": record["validation_status"],
            "issues": "; ".join(record["issues"]),
        }
        rows.append(row)
    return rows


def write_manifest_csv(records: list[dict], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = _manifest_rows(records)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _artifact_path(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def build_statistics(
    records: list[dict],
    validation_summary: dict,
    duplicate_summary: dict,
    artifact_paths: dict[str, Path] | None = None,
) -> dict:
    """Build the complete test_statistics.json content."""
    total = len(records)
    positive_counts = {
        label: sum(int(record[label]) for record in records) for label in LABELS
    }
    negative_counts = {label: total - positive_counts[label] for label in LABELS}
    prevalence = {
        label: round(positive_counts[label] / total, 4) if total else 0.0 for label in LABELS
    }
    positive_values = [value for value in positive_counts.values() if value > 0]
    imbalance_ratio = (
        round(max(positive_values) / min(positive_values), 3) if positive_values else None
    )

    cardinality_counts = Counter()
    for record in records:
        cardinality = sum(int(record[label]) for label in LABELS)
        cardinality_counts[cardinality] += 1

    folder_counts = Counter(record["folder"] for record in records)
    folder_label_mapping = {}
    for folder in sorted(folder_counts):
        vector = parse_folder_labels(folder)
        folder_label_mapping[folder] = {
            "labels": labels_from_vector(vector),
            "vector": list(vector),
            "vector_string": vector_to_string(vector),
            "image_count": folder_counts[folder],
        }

    statistics = {
        "dataset": {
            "name": "own_test_set",
            "total_images": total,
            "folder_count": len(folder_counts),
            "labels_order": list(LABELS),
        },
        "class_distribution": {
            "positive_counts": positive_counts,
            "negative_counts": negative_counts,
            "prevalence": prevalence,
            "imbalance_ratio_max_to_min": imbalance_ratio,
            "positive_label_assignments_total": int(sum(positive_counts.values())),
        },
        "label_cardinality": {
            "labels_per_image": {str(k): v for k, v in sorted(cardinality_counts.items())},
            "images_with_zero_labels": int(cardinality_counts.get(0, 0)),
            "mean_labels_per_image": round(
                sum(int(record[label]) for record in records for label in LABELS) / total, 4
            )
            if total
            else 0.0,
        },
        "folders": {
            "image_counts": {folder: folder_counts[folder] for folder in sorted(folder_counts)},
            "label_mapping": folder_label_mapping,
        },
        "validation": validation_summary,
        "duplicates": duplicate_summary,
        "artifact_paths": {
            name: _artifact_path(path) for name, path in (artifact_paths or {}).items()
        },
    }
    return statistics


def write_statistics_json(statistics: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(statistics, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
