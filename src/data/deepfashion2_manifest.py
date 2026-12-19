"""DeepFashion2 DataFrame aggregation, pilot selection, grouped split and manifest output."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import pandas as pd

from .common import LABELS
from .deepfashion2_mapping import (
    CATEGORY_TO_LABEL,
    OTHER_CATEGORIES,
    map_categories,
    normalize_category,
)

REQUIRED_DATAFRAME_COLUMNS = ("path", "category_name")

MANIFEST_COLUMNS = [
    "deepfashion2_image_id",
    "source_frame",
    "source_image_name",
    "image_rel_path",
    "group_id",
    "pair_id",
    "source_id",
    "split",
    *LABELS,
    "label_count",
    "mapped_categories",
    "other_present",
    "other_categories",
    "instance_count",
    "img_width",
    "img_height",
]

CATEGORY_STATS_COLUMNS = ["category_name", "mapped_label", "status", "instance_rows"]


def load_instance_frames(dataframe_paths: dict[str, Path | str]) -> pd.DataFrame:
    """Load DeepFashion2 train/validation DataFrames and normalize category names."""
    frames = []
    for source_frame, raw_path in dataframe_paths.items():
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"DataFrame not found for {source_frame}: {path}")
        header = list(pd.read_csv(path, nrows=0).columns)
        missing = [column for column in REQUIRED_DATAFRAME_COLUMNS if column not in header]
        if missing:
            raise ValueError(f"DataFrame {path} is missing columns: {missing}")

        keep = ["path", "category_name"]
        for optional in ("img_width", "img_height"):
            if optional in header:
                keep.append(optional)
        frame = pd.read_csv(path, usecols=keep)
        frame["source_frame"] = source_frame
        frame["category_name_norm"] = frame["category_name"].map(normalize_category)
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    known = set(CATEGORY_TO_LABEL) | set(OTHER_CATEGORIES)
    unknown = sorted(set(combined["category_name_norm"]) - known)
    if unknown:
        raise ValueError(f"Unknown DeepFashion2 categories: {unknown}")
    return combined


def _portable_image_path(source_frame: str, raw_path: str) -> str:
    normalized = str(raw_path).replace("\\", "/")
    parts = [part for part in normalized.split("/") if part]
    for index, part in enumerate(parts):
        if part == "deepfashion2_original_images":
            return "/".join(parts[index:])
    filename = parts[-1] if parts else normalized
    return f"{source_frame}/{filename}"


def _optional_int(value):
    if pd.isna(value):
        return ""
    return int(value)


def build_image_index(instance_frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate instance rows into one multi-label row per source image."""
    records = []
    for (source_frame, raw_path), group in instance_frame.groupby(
        ["source_frame", "path"], sort=True
    ):
        vector, mapped_categories, other_categories = map_categories(
            group["category_name_norm"].tolist()
        )
        image_name = Path(str(raw_path).replace("\\", "/")).name
        image_id = f"{source_frame}/{image_name}"
        img_width = _optional_int(group["img_width"].iloc[0]) if "img_width" in group else ""
        img_height = _optional_int(group["img_height"].iloc[0]) if "img_height" in group else ""
        records.append(
            {
                "deepfashion2_image_id": image_id,
                "source_frame": source_frame,
                "source_image_name": image_name,
                "image_rel_path": _portable_image_path(source_frame, raw_path),
                "source_path": str(raw_path),
                "group_id": image_id,
                "pair_id": "",
                "source_id": "",
                **{label: bit for label, bit in zip(LABELS, vector)},
                "label_count": int(sum(vector)),
                "mapped_categories": ";".join(mapped_categories),
                "other_present": int(bool(other_categories)),
                "other_categories": ";".join(other_categories),
                "instance_count": len(group),
                "img_width": img_width,
                "img_height": img_height,
            }
        )

    index = pd.DataFrame(records)
    return index.sort_values("deepfashion2_image_id").reset_index(drop=True)


def attach_group_ids(
    image_index: pd.DataFrame,
    annotation_dirs: dict[str, Path | str],
) -> pd.DataFrame:
    """Read pair/source grouping fields from raw DeepFashion2 JSON when available."""
    enriched = image_index.copy()
    for row_index, row in enriched.iterrows():
        annotation_dir = annotation_dirs.get(row["source_frame"])
        if not annotation_dir:
            continue
        stem = Path(str(row["source_path"]).replace("\\", "/")).stem
        json_path = Path(annotation_dir) / f"{stem}.json"
        if not json_path.is_file():
            continue
        with json_path.open("r", encoding="utf-8") as handle:
            annotation = json.load(handle)
        pair_id = annotation.get("pair_id")
        source_id = annotation.get("source")
        pair_text = "" if pair_id is None else str(pair_id).strip()
        source_text = "" if source_id is None else str(source_id).strip()
        enriched.at[row_index, "pair_id"] = pair_text
        enriched.at[row_index, "source_id"] = source_text
        if pair_text:
            enriched.at[row_index, "group_id"] = (
                f"{row['source_frame']}:{source_text}:{pair_text}"
            )
    return enriched


def select_pilot(
    image_index: pd.DataFrame,
    *,
    size: int,
    seed: int,
    min_positive_per_label: int = 0,
) -> pd.DataFrame:
    """Deterministically sample a pilot subset, keeping only images with mapped labels."""
    if size <= 0:
        raise ValueError("Pilot size must be positive")
    eligible = image_index[image_index["label_count"] > 0].sort_values(
        "deepfashion2_image_id"
    ).reset_index(drop=True)
    if len(eligible) <= size:
        selected = eligible.copy()
    else:
        rng = random.Random(seed)
        order = list(range(len(eligible)))
        rng.shuffle(order)
        chosen = sorted(order[:size])
        selected = eligible.iloc[chosen].reset_index(drop=True)

    positive_counts = {label: int(selected[label].sum()) for label in LABELS}
    below = {
        label: count for label, count in positive_counts.items() if count < min_positive_per_label
    }
    if below:
        raise ValueError(
            f"Pilot sample has fewer than {min_positive_per_label} positives for: {below}"
        )
    return selected


def split_pilot(
    pilot_frame: pd.DataFrame,
    *,
    ratios: dict[str, float],
    seed: int,
) -> pd.DataFrame:
    """Group-aware deterministic multi-label split of selected pilot images."""
    split_names = list(ratios)
    if not split_names or any(value <= 0 for value in ratios.values()):
        raise ValueError("Split ratios must be positive")
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    if pilot_frame["group_id"].isna().any() or (pilot_frame["group_id"] == "").any():
        raise ValueError("Every pilot image needs a non-empty group_id")

    groups = []
    for group_id, group in pilot_frame.groupby("group_id", sort=False):
        groups.append({"group_id": group_id, "size": len(group)})

    rng = random.Random(seed)
    rng.shuffle(groups)
    groups.sort(key=lambda group: -group["size"])

    total_images = len(pilot_frame)
    target_images = {name: max(total_images * ratios[name], 1e-9) for name in split_names}
    current_images = {name: 0 for name in split_names}

    assigned_split = {}
    for group in groups:
        best_split = min(
            split_names,
            key=lambda name: (current_images[name] + group["size"]) / target_images[name],
        )
        assigned_split[group["group_id"]] = best_split
        current_images[best_split] += group["size"]

    result = pilot_frame.copy()
    result["split"] = result["group_id"].map(assigned_split)
    return result


def split_statistics(manifest: pd.DataFrame) -> dict:
    """Summarize class counts, cardinality and leakage checks for the split manifest."""
    split_order = [name for name in ("train", "validation", "holdout") if name in set(manifest["split"])]
    split_order += sorted(set(manifest["split"]) - set(split_order))

    group_overlap = int(
        (manifest.groupby("group_id")["split"].nunique() > 1).sum()
    )
    duplicate_ids = int(manifest["deepfashion2_image_id"].duplicated().sum())
    if group_overlap or duplicate_ids:
        raise ValueError(
            f"Split integrity check failed: groups in multiple splits={group_overlap}, "
            f"duplicate image ids={duplicate_ids}"
        )

    per_split = {}
    for split_name in split_order:
        subset = manifest[manifest["split"] == split_name]
        total = len(subset)
        positive_counts = {label: int(subset[label].sum()) for label in LABELS}
        cardinality = subset[list(LABELS)].sum(axis=1).value_counts().sort_index()
        per_split[split_name] = {
            "images": total,
            "groups": int(subset["group_id"].nunique()),
            "positive_counts": positive_counts,
            "prevalence": {
                label: round(positive_counts[label] / total, 4) if total else 0.0
                for label in LABELS
            },
            "label_cardinality": {str(key): int(value) for key, value in cardinality.items()},
            "images_with_other_categories": int(subset["other_present"].sum()),
        }

    return {
        "total_images": int(len(manifest)),
        "splits": per_split,
        "leakage_checks": {
            "groups_in_multiple_splits": group_overlap,
            "duplicate_image_ids": duplicate_ids,
            "all_splits_nonempty": all(item["images"] > 0 for item in per_split.values()),
        },
    }


def category_statistics(instance_frame: pd.DataFrame) -> list[dict]:
    """Count retained instance rows per original category and mapping outcome."""
    counts = instance_frame["category_name_norm"].value_counts()
    rows = []
    for category in sorted(counts.index):
        if category in CATEGORY_TO_LABEL:
            mapped_label = CATEGORY_TO_LABEL[category]
            status = "mapped"
        else:
            mapped_label = "others"
            status = "excluded_as_other"
        rows.append(
            {
                "category_name": category,
                "mapped_label": mapped_label,
                "status": status,
                "instance_rows": int(counts[category]),
            }
        )
    return rows


def write_manifest_csv(manifest: pd.DataFrame, path: Path) -> None:
    split_order = {"train": 0, "validation": 1, "holdout": 2}
    ordered = manifest.copy()
    ordered["_split_order"] = ordered["split"].map(lambda value: split_order.get(value, 99))
    ordered = ordered.sort_values(["_split_order", "deepfashion2_image_id"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for _, row in ordered.iterrows():
            writer.writerow({column: row.get(column, "") for column in MANIFEST_COLUMNS})


def write_category_stats_csv(rows: list[dict], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CATEGORY_STATS_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_split_stats_json(stats: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(stats, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
