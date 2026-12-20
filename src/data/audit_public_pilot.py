"""Audit the DeepFashion2 pilot manifest and images without copying images locally.

Run on Kaggle after attaching the DeepFashion2 dataset:
    python -m src.data.audit_public_pilot \
        --images-root /kaggle/input/datasets/thusharanair/deepfashion2-original-with-dataframes/DeepFashion2 \
        --output-dir /kaggle/working/pilot_audit
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageOps

from .common import LABELS, REPO_ROOT
from .duplicate_check import DEFAULT_NEAR_THRESHOLDS, hashes_for_image

DEFAULT_MANIFEST_PATH = REPO_ROOT / "data" / "public" / "manifests" / "deepfashion2_pilot_manifest.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "audit_public_pilot"
SPLIT_COLORS = {"train": (40, 90, 200), "validation": (210, 120, 20), "holdout": (30, 150, 70)}
_POPCOUNT = np.array([bin(value).count("1") for value in range(256)], dtype=np.uint8)


def _resolve_path(path: Path | str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def _default_images_root() -> Path:
    config_path = REPO_ROOT / "configs" / "training.yaml"
    if config_path.is_file():
        with config_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        return Path(config["images_root"])
    return Path("/kaggle/input/datasets/thusharanair/deepfashion2-original-with-dataframes/DeepFashion2")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _popcount64(values: np.ndarray) -> np.ndarray:
    bytes_view = np.ascontiguousarray(values, dtype=np.uint64).view(np.uint8).reshape(-1, 8)
    return _POPCOUNT[bytes_view].sum(axis=1, dtype=np.uint16)


def _label_list(row) -> list[str]:
    return [label for label in LABELS if int(row[label]) == 1]


def _split_csv(items) -> set[str]:
    if pd.isna(items):
        return set()
    return {item for item in str(items).split(";") if item}


def audit_manifest(manifest: pd.DataFrame) -> dict:
    """Check manifest-level integrity and label consistency."""
    required = ["deepfashion2_image_id", "image_rel_path", "split", "group_id", "mapped_categories", "other_present", "other_categories", "label_count", *LABELS]
    missing = [column for column in required if column not in manifest.columns]
    if missing:
        raise ValueError(f"Manifest is missing columns: {missing}")

    issues: list[dict] = []
    for index, row in manifest.iterrows():
        image_id = str(row["deepfashion2_image_id"])
        labels = _label_list(row)
        mapped = _split_csv(row["mapped_categories"])
        others = _split_csv(row["other_categories"])
        if sorted(labels) != sorted(mapped):
            issues.append({"image_id": image_id, "issue": "labels_vs_mapped_categories"})
        if int(row["label_count"]) != len(labels):
            issues.append({"image_id": image_id, "issue": "label_count_mismatch"})
        if int(row["other_present"]) != int(bool(others)):
            issues.append({"image_id": image_id, "issue": "other_present_mismatch"})
        for label in LABELS:
            if int(row[label]) not in (0, 1):
                issues.append({"image_id": image_id, "issue": f"non_binary_label_{label}"})

    duplicate_ids = int(manifest["deepfashion2_image_id"].duplicated().sum())
    group_overlap = int((manifest.groupby("group_id")["split"].nunique() > 1).sum())
    missing_labels = int((manifest[list(LABELS)].sum(axis=1) == 0).sum())
    split_counts = {str(k): int(v) for k, v in manifest["split"].value_counts().sort_index().items()}
    per_split = {}
    for split_name in sorted(manifest["split"].unique()):
        subset = manifest[manifest["split"] == split_name]
        per_split[str(split_name)] = {
            "images": int(len(subset)),
            "positive_counts": {label: int(subset[label].sum()) for label in LABELS},
            "label_cardinality": {str(k): int(v) for k, v in subset[list(LABELS)].sum(axis=1).value_counts().sort_index().items()},
        }
    combinations = defaultdict(int)
    for _, row in manifest.iterrows():
        active = tuple(_label_list(row))
        combinations[";".join(active) if active else "(none)"] += 1

    return {
        "rows": int(len(manifest)),
        "duplicate_image_ids": duplicate_ids,
        "groups_in_multiple_splits": group_overlap,
        "images_without_labels": missing_labels,
        "manifest_consistency_issues": issues,
        "split_counts": split_counts,
        "per_split": per_split,
        "label_combinations": dict(sorted(combinations.items(), key=lambda item: (-item[1], item[0]))),
        "images_with_other_categories": int(manifest["other_present"].sum()),
    }


def validate_images(manifest: pd.DataFrame, images_root: Path) -> tuple[list[dict], list[dict]]:
    """Read every image, record metadata and perceptual hashes, and report issues."""
    records: list[dict] = []
    issues: list[dict] = []
    for _, row in manifest.iterrows():
        image_id = str(row["deepfashion2_image_id"])
        relative = str(row["image_rel_path"]).replace("\\", "/")
        path = images_root / relative
        record = {
            "image_id": image_id,
            "split": str(row["split"]),
            "relative_path": relative,
            "readable": False,
            "format": "",
            "mode": "",
            "width": 0,
            "height": 0,
            "file_size_bytes": 0,
            "sha256": "",
            "ahash": 0,
            "dhash": 0,
            "phash": 0,
        }
        if not path.is_file():
            issues.append({"image_id": image_id, "relative_path": relative, "severity": "error", "issue": "missing_file"})
            records.append(record)
            continue
        try:
            record["file_size_bytes"] = int(path.stat().st_size)
            record["sha256"] = _sha256(path)
            with Image.open(path) as handle:
                handle.verify()
            with Image.open(path) as handle:
                record["format"] = str(handle.format or "")
                record["mode"] = str(handle.mode)
                record["width"], record["height"] = handle.size
            hashes = hashes_for_image(path)
            record.update(hashes)
            record["readable"] = True
        except Exception as exc:  # noqa: BLE001 - keep auditing every file
            issues.append({"image_id": image_id, "relative_path": relative, "severity": "error", "issue": f"unreadable: {type(exc).__name__}"})

        if record["readable"]:
            if record["mode"] != "RGB":
                issues.append({"image_id": image_id, "relative_path": relative, "severity": "warning", "issue": f"mode_{record['mode']}"})
            expected_width = row.get("img_width")
            expected_height = row.get("img_height")
            if pd.notna(expected_width) and pd.notna(expected_height):
                if int(expected_width) != record["width"] or int(expected_height) != record["height"]:
                    issues.append({
                        "image_id": image_id,
                        "relative_path": relative,
                        "severity": "warning",
                        "issue": f"manifest_size_mismatch: manifest={int(expected_width)}x{int(expected_height)} actual={record['width']}x{record['height']}",
                    })
        records.append(record)
    return records, issues


def find_duplicates(records: list[dict], manifest: pd.DataFrame, thresholds: dict | None = None) -> dict:
    """Find exact and perceptual near duplicates, including cross-split pairs."""
    settings = dict(DEFAULT_NEAR_THRESHOLDS)
    if thresholds:
        settings.update(thresholds)
    labels_by_id = {
        str(row["deepfashion2_image_id"]): tuple(int(row[label]) for label in LABELS)
        for _, row in manifest.iterrows()
    }

    by_sha: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        if record["sha256"]:
            by_sha[record["sha256"]].append(record)
    exact_groups = []
    exact_group_rows = []
    group_number = 0
    for sha256, group in sorted(by_sha.items()):
        if len(group) < 2:
            continue
        group_number += 1
        group_id = f"dup_{group_number:03d}"
        splits = sorted({item["split"] for item in group})
        cross_split = len(splits) > 1
        ordered = sorted(group, key=lambda item: item["image_id"])
        exact_groups.append({
            "group_id": group_id,
            "sha256": sha256,
            "count": len(ordered),
            "cross_split": cross_split,
            "splits": ";".join(splits),
            "image_ids": ";".join(item["image_id"] for item in ordered),
        })
        for item in ordered:
            exact_group_rows.append({
                "group_id": group_id,
                "cross_split": cross_split,
                "sha256": sha256,
                "image_id": item["image_id"],
                "split": item["split"],
                "labels": ";".join(label for label, bit in zip(LABELS, labels_by_id[item["image_id"]]) if bit),
            })

    readable = [record for record in records if record["readable"]]
    if not readable:
        return {"exact_groups": exact_groups, "exact_group_rows": exact_group_rows, "near_candidates": [], "closest_cross_split": [], "thresholds": settings, "pairs_compared": 0}

    ids = [record["image_id"] for record in readable]
    splits = [record["split"] for record in readable]
    shas = [record["sha256"] for record in readable]
    ahash = np.array([record["ahash"] for record in readable], dtype=np.uint64)
    dhash = np.array([record["dhash"] for record in readable], dtype=np.uint64)
    phash = np.array([record["phash"] for record in readable], dtype=np.uint64)

    near_candidates = []
    top_cross_split: list[tuple[int, int, int]] = []
    pairs_compared = 0
    for index in range(len(readable) - 1):
        other_indices = np.arange(index + 1, len(readable))
        xor_a = np.bitwise_xor(ahash[index], ahash[index + 1:])
        xor_d = np.bitwise_xor(dhash[index], dhash[index + 1:])
        xor_p = np.bitwise_xor(phash[index], phash[index + 1:])
        da = _popcount64(xor_a)
        dd = _popcount64(xor_d)
        dp = _popcount64(xor_p)
        pairs_compared += len(other_indices)
        candidate_mask = (dp <= settings["phash_max"]) | (
            (da <= settings["ahash_max"]) & (dd <= settings["dhash_max"])
        )
        for offset in np.nonzero(candidate_mask)[0]:
            j = int(other_indices[offset])
            labels_a = labels_by_id[ids[index]]
            labels_b = labels_by_id[ids[j]]
            near_candidates.append({
                "image_a": ids[index],
                "split_a": splits[index],
                "image_b": ids[j],
                "split_b": splits[j],
                "cross_split": splits[index] != splits[j],
                "exact_duplicate": bool(shas[index] == shas[j]),
                "ahash_distance": int(da[offset]),
                "dhash_distance": int(dd[offset]),
                "phash_distance": int(dp[offset]),
                "same_labels": bool(labels_a == labels_b),
                "labels_a": ";".join(label for label, bit in zip(LABELS, labels_a) if bit),
                "labels_b": ";".join(label for label, bit in zip(LABELS, labels_b) if bit),
            })
        cross_mask = np.array([split != splits[index] for split in splits[index + 1:]], dtype=bool)
        if cross_mask.any():
            cross_offsets = np.nonzero(cross_mask)[0]
            best = cross_offsets[int(np.argmin(dp[cross_offsets]))]
            j = int(other_indices[best])
            item = (int(dp[best]), int(da[best]), int(dd[best]), index, j)
            if len(top_cross_split) < 20:
                heapq.heappush(top_cross_split, (-item[0], -item[1], -item[2], item))
            elif -top_cross_split[0][0] > item[0]:
                heapq.heapreplace(top_cross_split, (-item[0], -item[1], -item[2], item))

    closest_cross_split = []
    for _, _, _, item in sorted(top_cross_split, key=lambda entry: -entry[0], reverse=True):
        dp_value, da_value, dd_value, index, j = item
        closest_cross_split.append({
            "image_a": ids[index],
            "split_a": splits[index],
            "image_b": ids[j],
            "split_b": splits[j],
            "phash_distance": dp_value,
            "ahash_distance": da_value,
            "dhash_distance": dd_value,
            "exact_duplicate": bool(shas[index] == shas[j]),
            "labels_a": ";".join(label for label, bit in zip(LABELS, labels_by_id[ids[index]]) if bit),
            "labels_b": ";".join(label for label, bit in zip(LABELS, labels_by_id[ids[j]]) if bit),
        })
    closest_cross_split.sort(key=lambda row: (row["phash_distance"], row["ahash_distance"], row["dhash_distance"]))

    near_candidates.sort(key=lambda row: (not row["cross_split"], row["phash_distance"], row["ahash_distance"], row["dhash_distance"], row["image_a"], row["image_b"]))
    return {
        "exact_groups": exact_groups,
        "exact_group_rows": exact_group_rows,
        "near_candidates": near_candidates,
        "closest_cross_split": closest_cross_split[:20],
        "thresholds": settings,
        "pairs_compared": pairs_compared,
    }


def _fit_thumbnail(image: Image.Image, size: int = 160) -> Image.Image:
    return ImageOps.fit(image.convert("RGB"), (size, size), method=Image.Resampling.BILINEAR)


def _draw_caption(draw: ImageDraw.ImageDraw, position: tuple[int, int], lines: list[str], fill=(0, 0, 0)) -> None:
    x, y = position
    for line in lines:
        draw.text((x, y), line[:42], fill=fill)
        y += 12


def make_contact_sheets(manifest: pd.DataFrame, images_root: Path, output_dir: Path, seed: int = 42) -> list[Path]:
    """Create small visual audit sheets so labels can be checked in Kaggle output."""
    sheets_dir = output_dir / "contact_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows = manifest.to_dict("records")
    sheets: list[Path] = []

    def build_sheet(title: str, selected_rows: list[dict], filename: str, columns: int = 4, thumb: int = 180) -> None:
        if not selected_rows:
            return
        rows_count = (len(selected_rows) + columns - 1) // columns
        cell_w, cell_h = thumb + 10, thumb + 34
        canvas = Image.new("RGB", (columns * cell_w, rows_count * cell_h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for position, row in enumerate(selected_rows):
            row_index, col_index = divmod(position, columns)
            x = col_index * cell_w + 5
            y = row_index * cell_h + 5
            image_path = images_root / str(row["image_rel_path"])
            try:
                with Image.open(image_path) as handle:
                    thumb_image = _fit_thumbnail(handle, thumb)
            except Exception:  # noqa: BLE001 - view sheets skip broken files, audit CSV records them
                continue
            canvas.paste(thumb_image, (x, y))
            split = str(row["split"])
            draw.rectangle([x, y, x + thumb - 1, y + thumb - 1], outline=SPLIT_COLORS.get(split, (0, 0, 0)), width=4)
            active = ",".join(_label_list(row)) or "(none)"
            caption = [f"{split}: {active}", str(row["deepfashion2_image_id"])]
            _draw_caption(draw, (x, y + thumb + 2), caption)
        draw.text((5, 5), title, fill=(0, 0, 0))
        path = sheets_dir / filename
        canvas.save(path, format="JPEG", quality=88)
        sheets.append(path)

    for label in LABELS:
        label_rows = [row for row in rows if int(row[label]) == 1]
        rng.shuffle(label_rows)
        build_sheet(f"Label: {label} (N={len(label_rows)})", label_rows[:16], f"label_{label}.jpg")

    multi_rows = [row for row in rows if int(row["label_count"]) >= 2]
    rng.shuffle(multi_rows)
    build_sheet(f"Multi-label images (N={len(multi_rows)})", multi_rows[:16], "multi_label.jpg")

    other_rows = [row for row in rows if int(row["other_present"]) == 1]
    rng.shuffle(other_rows)
    build_sheet(f"Images with other categories (N={len(other_rows)})", other_rows[:16], "other_present.jpg")

    random_rows = list(rows)
    rng.shuffle(random_rows)
    build_sheet(f"Random sample (N={len(rows)})", random_rows[:16], "random_sample.jpg")

    return sheets


def make_pair_sheet(duplicates: dict, manifest: pd.DataFrame, images_root: Path, output_dir: Path) -> Path | None:
    candidates = duplicates["near_candidates"][:12]
    if not candidates:
        return None
    by_id = {str(row["deepfashion2_image_id"]): row for _, row in manifest.iterrows()}
    thumb = 160
    row_height = thumb + 28
    canvas = Image.new("RGB", (2 * thumb + 260, len(candidates) * row_height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for position, pair in enumerate(candidates):
        y = position * row_height + 4
        for col, image_id in enumerate((pair["image_a"], pair["image_b"])):
            row = by_id.get(image_id)
            if row is None:
                continue
            image_path = images_root / str(row["image_rel_path"])
            try:
                with Image.open(image_path) as handle:
                    canvas.paste(_fit_thumbnail(handle, thumb), (col * thumb + 2, y))
            except Exception:  # noqa: BLE001
                continue
            draw.text((col * thumb + 2, y + thumb + 2), image_id[:28], fill=(0, 0, 0))
        info_x = 2 * thumb + 10
        _draw_caption(draw, (info_x, y + 5), [
            f"cross_split={pair['cross_split']} exact={pair['exact_duplicate']}",
            f"phash={pair['phash_distance']} ahash={pair['ahash_distance']} dhash={pair['dhash_distance']}",
            f"A: {pair['split_a']} {pair['labels_a']}",
            f"B: {pair['split_b']} {pair['labels_b']}",
            f"same_labels={pair['same_labels']}",
        ])
    path = output_dir / "contact_sheets" / "near_duplicate_pairs.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="JPEG", quality=88)
    return path


def _write_csv(rows: list[dict], path: Path, fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_report(summary: dict, path: Path) -> None:
    manifest = summary["manifest"]
    images = summary["images"]
    duplicates = summary["duplicates"]
    lines = [
        "# DeepFashion2 pilot audit report",
        "",
        "## Manifest checks",
        "",
        f"- Rows: {manifest['rows']}",
        f"- Duplicate image ids: {manifest['duplicate_image_ids']}",
        f"- Groups in multiple splits: {manifest['groups_in_multiple_splits']}",
        f"- Images without labels: {manifest['images_without_labels']}",
        f"- Manifest consistency issues: {len(manifest['manifest_consistency_issues'])}",
        f"- Split counts: {json.dumps(manifest['split_counts'])}",
        f"- Images with other categories: {manifest['images_with_other_categories']}",
        "",
        "## Image file checks",
        "",
        f"- Images checked: {images['checked']}",
        f"- Readable: {images['readable']}",
        f"- Errors: {images['errors']}",
        f"- Warnings: {images['warnings']}",
        f"- Formats: {json.dumps(images['formats'])}",
        f"- Modes: {json.dumps(images['modes'])}",
        "",
        "## Duplicate checks",
        "",
        f"- Exact duplicate groups: {duplicates['exact_group_count']} (cross-split: {duplicates['exact_cross_split_group_count']})",
        f"- Near-duplicate candidate pairs: {duplicates['near_candidate_count']} (cross-split: {duplicates['near_cross_split_count']})",
        f"- Pairs compared: {duplicates['pairs_compared']}",
        f"- Thresholds: {json.dumps(duplicates['thresholds'])}",
        "",
        "### Closest cross-split pairs",
        "",
        "| Image A | Split A | Image B | Split B | pHash | aHash | dHash | Exact | Labels A | Labels B |",
        "|---|---|---|---|---:|---:|---:|---|---|---|",
    ]
    for row in duplicates["closest_cross_split"]:
        lines.append(
            f"| {row['image_a']} | {row['split_a']} | {row['image_b']} | {row['split_b']} | "
            f"{row['phash_distance']} | {row['ahash_distance']} | {row['dhash_distance']} | "
            f"{row['exact_duplicate']} | {row['labels_a']} | {row['labels_b']} |"
        )
    lines += [
        "",
        "## Label combinations (top 15)",
        "",
        "| Labels | Images |",
        "|---|---:|",
    ]
    for combo, count in list(manifest["label_combinations"].items())[:15]:
        lines.append(f"| {combo} | {count} |")
    lines += [
        "",
        "## Files",
        "",
        "- `audit_summary.json`",
        "- `manifest_issues.csv`",
        "- `image_issues.csv`",
        "- `exact_duplicates.csv`",
        "- `near_duplicate_candidates.csv`",
        "- `closest_cross_split_pairs.csv`",
        "- `contact_sheets/`",
        "",
        "Visual inspection: open the contact sheets in `contact_sheets/` and check whether labels match the visible garments.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_audit(
    manifest_path: Path | str,
    images_root: Path | str,
    output_dir: Path | str,
    *,
    make_sheets: bool = True,
    seed: int = 42,
) -> dict:
    manifest_path = Path(manifest_path)
    images_root = Path(images_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(manifest_path)
    manifest_summary = audit_manifest(manifest)
    records, image_issues = validate_images(manifest, images_root)
    duplicates = find_duplicates(records, manifest)

    sheets: list[Path] = []
    pair_sheet = None
    if make_sheets:
        sheets = make_contact_sheets(manifest, images_root, output_dir, seed=seed)
        pair_sheet = make_pair_sheet(duplicates, manifest, images_root, output_dir)
    if pair_sheet is not None:
        sheets.append(pair_sheet)

    readable_records = [record for record in records if record["readable"]]
    formats: dict[str, int] = defaultdict(int)
    modes: dict[str, int] = defaultdict(int)
    for record in readable_records:
        formats[record["format"]] += 1
        modes[record["mode"]] += 1

    images_summary = {
        "checked": len(records),
        "readable": len(readable_records),
        "errors": sum(1 for issue in image_issues if issue["severity"] == "error"),
        "warnings": sum(1 for issue in image_issues if issue["severity"] == "warning"),
        "formats": dict(sorted(formats.items())),
        "modes": dict(sorted(modes.items())),
        "width_min": int(min((record["width"] for record in readable_records), default=0)),
        "width_median": float(np.median([record["width"] for record in readable_records])) if readable_records else 0,
        "width_max": int(max((record["width"] for record in readable_records), default=0)),
        "height_min": int(min((record["height"] for record in readable_records), default=0)),
        "height_median": float(np.median([record["height"] for record in readable_records])) if readable_records else 0,
        "height_max": int(max((record["height"] for record in readable_records), default=0)),
    }
    duplicates_summary = {
        "exact_group_count": len(duplicates["exact_groups"]),
        "exact_cross_split_group_count": sum(1 for group in duplicates["exact_groups"] if group["cross_split"]),
        "near_candidate_count": len(duplicates["near_candidates"]),
        "near_cross_split_count": sum(1 for pair in duplicates["near_candidates"] if pair["cross_split"]),
        "pairs_compared": duplicates["pairs_compared"],
        "thresholds": duplicates["thresholds"],
        "closest_cross_split": duplicates["closest_cross_split"],
    }
    summary = {
        "manifest": manifest_summary,
        "images": images_summary,
        "duplicates": duplicates_summary,
        "contact_sheets": [path.relative_to(output_dir).as_posix() for path in sheets],
    }

    _write_csv(manifest_summary["manifest_consistency_issues"], output_dir / "manifest_issues.csv", ["image_id", "issue"])
    _write_csv(image_issues, output_dir / "image_issues.csv", ["image_id", "relative_path", "severity", "issue"])
    _write_csv(
        duplicates["exact_group_rows"],
        output_dir / "exact_duplicates.csv",
        ["group_id", "cross_split", "sha256", "image_id", "split", "labels"],
    )
    _write_csv(
        duplicates["near_candidates"],
        output_dir / "near_duplicate_candidates.csv",
        ["image_a", "split_a", "image_b", "split_b", "cross_split", "exact_duplicate", "ahash_distance", "dhash_distance", "phash_distance", "same_labels", "labels_a", "labels_b"],
    )
    _write_csv(
        duplicates["closest_cross_split"],
        output_dir / "closest_cross_split_pairs.csv",
        ["image_a", "split_a", "image_b", "split_b", "phash_distance", "ahash_distance", "dhash_distance", "exact_duplicate", "labels_a", "labels_b"],
    )
    with (output_dir / "audit_summary.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    _write_report(summary, output_dir / "audit_report.md")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit DeepFashion2 pilot manifest and images on Kaggle.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--images-root", type=Path, default=_default_images_root())
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--no-sheets", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    summary = run_audit(
        args.manifest,
        args.images_root,
        args.output_dir,
        make_sheets=not args.no_sheets,
        seed=args.seed,
    )
    print(
        f"Audit finished: rows={summary['manifest']['rows']} "
        f"exact_cross_split={summary['duplicates']['exact_cross_split_group_count']} "
        f"near_cross_split={summary['duplicates']['near_cross_split_count']} "
        f"image_errors={summary['images']['errors']}"
    )
    print(f"Report: {args.output_dir / 'audit_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
