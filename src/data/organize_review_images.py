"""Create a review folder tree in Kaggle with split folders and label-based filenames.

Run on Kaggle with the DeepFashion2 dataset attached. The script creates symlinks
(or copies) under the output directory; it never modifies Kaggle input files.

Full DeepFashion2 eligible images, grouped into the original source folders:
    python -m src.data.organize_review_images \
        --output-dir /kaggle/working/deepfashion2_review

Rows from an existing manifest, grouped into the manifest split folders:
    python -m src.data.organize_review_images \
        --manifest data/public/manifests/deepfashion2_pilot_manifest.csv \
        --output-dir /kaggle/working/pilot_review
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import yaml

from .common import LABELS, REPO_ROOT
from .deepfashion2_manifest import build_image_index, load_instance_frames

DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "deepfashion2.yaml"
DEFAULT_IMAGES_ROOT = Path(
    "/kaggle/input/datasets/thusharanair/deepfashion2-original-with-dataframes/DeepFashion2"
)
DEFAULT_OUTPUT_DIR = Path("/kaggle/working/deepfashion2_review")
INDEX_COLUMNS = [
    "review_path",
    "deepfashion2_image_id",
    "split",
    "labels",
    "other_present",
    "other_categories",
    "image_rel_path",
]


def _split_values(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass
    return [item for item in str(value).split(";") if item]


def _review_filename(row) -> str:
    labels = [label for label in LABELS if int(row[label]) == 1]
    if not labels:
        raise ValueError(f"Image has no mapped labels: {row['deepfashion2_image_id']}")
    parts = ["_".join(labels)]
    others = _split_values(row.get("other_categories", ""))
    if others:
        parts.append("other-" + "-".join(others))
    flat_id = str(row["deepfashion2_image_id"]).replace("\\", "/").replace("/", "_")
    parts.append(flat_id)
    return "__".join(parts)


def rows_from_manifest(manifest_path: Path | str) -> tuple[list[dict], dict]:
    manifest_path = Path(manifest_path)
    frame = pd.read_csv(manifest_path)
    required = [
        "deepfashion2_image_id",
        "image_rel_path",
        "split",
        *LABELS,
        "other_present",
        "other_categories",
    ]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Manifest is missing columns: {missing}")
    skipped_other_only = int((frame[list(LABELS)].sum(axis=1) == 0).sum())
    frame = frame[frame[list(LABELS)].sum(axis=1) > 0].copy()
    return frame.to_dict("records"), {
        "source": "manifest",
        "rows_in_source": int(len(frame)) + skipped_other_only,
        "skipped_without_mapped_labels": skipped_other_only,
    }


def rows_from_dataframes(config_path: Path | str) -> tuple[list[dict], dict]:
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    instance_frame = load_instance_frames(config["source"]["dataframes"])
    index = build_image_index(instance_frame)
    total_images = int(len(index))
    skipped_other_only = int((index["label_count"] == 0).sum())
    index = index[index["label_count"] > 0].copy()
    index["split"] = index["source_frame"]
    return index.to_dict("records"), {
        "source": "dataframes",
        "rows_in_source": total_images,
        "skipped_without_mapped_labels": skipped_other_only,
    }


def organize_rows(
    rows: list[dict],
    *,
    images_root: Path | str,
    output_dir: Path | str,
    link_mode: str = "symlink",
) -> dict:
    """Create split/label-based links or copies plus a small review index."""
    if link_mode not in {"symlink", "copy", "hardlink"}:
        raise ValueError(f"Unknown link mode: {link_mode}")
    images_root = Path(images_root)
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. "
            "Use a new directory instead of overwriting existing review files."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    index_rows: list[dict] = []
    missing_rows: list[dict] = []
    split_counts: Counter[str] = Counter()
    label_positives: dict[str, Counter[str]] = defaultdict(Counter)
    label_combinations: Counter[str] = Counter()

    for position, row in enumerate(rows, start=1):
        image_id = str(row["deepfashion2_image_id"])
        relative = str(row["image_rel_path"]).replace("\\", "/")
        source = images_root / relative
        if not source.is_file():
            missing_rows.append({"deepfashion2_image_id": image_id, "image_rel_path": relative})
            continue

        split = str(row["split"])
        filename = _review_filename(row)
        destination = output_dir / split / filename
        if destination.exists():
            raise FileExistsError(f"Review filename collision: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)

        if link_mode == "symlink":
            os.symlink(source.resolve(), destination)
        elif link_mode == "hardlink":
            os.link(source.resolve(), destination)
        else:
            shutil.copy2(source, destination)

        labels = [label for label in LABELS if int(row[label]) == 1]
        review_path = f"{split}/{filename}"
        index_rows.append(
            {
                "review_path": review_path,
                "deepfashion2_image_id": image_id,
                "split": split,
                "labels": ";".join(labels),
                "other_present": int(row.get("other_present", 0)),
                "other_categories": ";".join(_split_values(row.get("other_categories", ""))),
                "image_rel_path": relative,
            }
        )
        split_counts[split] += 1
        for label in labels:
            label_positives[split][label] += 1
        label_combinations[";".join(labels)] += 1
        if position % 10000 == 0:
            print(f"Processed {position} rows...", flush=True)

    _write_csv(index_rows, output_dir / "review_index.csv", INDEX_COLUMNS)
    _write_csv(
        missing_rows,
        output_dir / "missing_files.csv",
        ["deepfashion2_image_id", "image_rel_path"],
    )
    summary = {
        "link_mode": link_mode,
        "images_linked": int(len(index_rows)),
        "missing_files": int(len(missing_rows)),
        "by_split": {
            split: {
                "images": int(count),
                "label_positives": {
                    label: int(label_positives[split][label]) for label in LABELS
                },
            }
            for split, count in sorted(split_counts.items())
        },
        "label_combinations": dict(
            sorted(label_combinations.items(), key=lambda item: (-item[1], item[0]))
        ),
        "index_path": "review_index.csv",
    }
    with (output_dir / "review_summary.json").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return summary


def _write_csv(rows: list[dict], path: Path, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Organize DeepFashion2 review folders by split and category filename."
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--images-root", type=Path, default=DEFAULT_IMAGES_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--link-mode",
        choices=["symlink", "copy", "hardlink"],
        default="symlink",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional row limit for a smoke test; 0 means all rows.",
    )
    args = parser.parse_args(argv)

    if args.manifest:
        rows, source_info = rows_from_manifest(args.manifest)
    else:
        rows, source_info = rows_from_dataframes(args.config)
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]

    summary = organize_rows(
        rows,
        images_root=args.images_root,
        output_dir=args.output_dir,
        link_mode=args.link_mode,
    )
    print(
        f"Review folders: images={summary['images_linked']} "
        f"missing={summary['missing_files']} "
        f"source_rows={source_info['rows_in_source']} "
        f"skipped_without_mapped_labels={source_info['skipped_without_mapped_labels']}"
    )
    for split, info in summary["by_split"].items():
        print(f"  {split}: images={info['images']}")
    print(f"  index: {args.output_dir / 'review_index.csv'}")
    print(f"  summary: {args.output_dir / 'review_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
