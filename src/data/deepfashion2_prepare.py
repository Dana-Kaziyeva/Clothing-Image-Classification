"""Prepare the DeepFashion2 pilot manifest and grouped split.

Run on Kaggle/Colab with the DeepFashion2 dataset attached:
    python -m src.data.deepfashion2_prepare
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .common import LABELS, REPO_ROOT
from .deepfashion2_manifest import (
    attach_group_ids,
    build_image_index,
    category_statistics,
    load_instance_frames,
    select_pilot,
    split_pilot,
    split_statistics,
    write_category_stats_csv,
    write_manifest_csv,
    write_split_stats_json,
)

DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "deepfashion2.yaml"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "data" / "public" / "manifests" / "deepfashion2_pilot_manifest.csv"
DEFAULT_STATS_PATH = REPO_ROOT / "data" / "public" / "manifests" / "deepfashion2_split_stats.json"
DEFAULT_CATEGORY_STATS_PATH = (
    REPO_ROOT / "data" / "public" / "manifests" / "deepfashion2_category_stats.csv"
)


def load_config(path: Path | str) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def run_preparation(
    config: dict,
    *,
    dataframe_paths: dict[str, str | Path] | None = None,
    annotation_dirs: dict[str, str | Path] | None = None,
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    stats_path: Path | str = DEFAULT_STATS_PATH,
    category_stats_path: Path | str = DEFAULT_CATEGORY_STATS_PATH,
) -> dict:
    """Build pilot manifest and split statistics from DeepFashion2 DataFrames."""
    source = config["source"]
    df_paths = dataframe_paths or source["dataframes"]
    ann_dirs = annotation_dirs if annotation_dirs is not None else source.get("annotations", {})

    instance_frame = load_instance_frames(df_paths)
    image_index = build_image_index(instance_frame)

    pilot_cfg = config["pilot"]
    pilot = select_pilot(
        image_index,
        size=int(pilot_cfg["size"]),
        seed=int(pilot_cfg["seed"]),
        min_positive_per_label=int(pilot_cfg.get("min_positive_per_label", 0)),
    )
    pilot = attach_group_ids(pilot, ann_dirs)
    split_cfg = config["splits"]
    manifest = split_pilot(
        pilot,
        ratios=split_cfg["ratios"],
        seed=int(split_cfg["seed"]),
    )
    split_stats = split_statistics(manifest)

    preparation_stats = {
        "instance_rows": int(len(instance_frame)),
        "images_total": int(len(image_index)),
        "images_without_mapped_labels": int((image_index["label_count"] == 0).sum()),
        "images_with_other_categories": int((image_index["other_present"] == 1).sum()),
        "category_instance_counts": {
            str(category): int(count)
            for category, count in instance_frame["category_name_norm"]
            .value_counts()
            .sort_index()
            .items()
        },
    }
    pilot_stats = {
        "requested_size": int(pilot_cfg["size"]),
        "selected_images": int(len(manifest)),
        "seed": int(pilot_cfg["seed"]),
        "min_positive_per_label": int(pilot_cfg.get("min_positive_per_label", 0)),
        "label_counts_total": {
            label: int(manifest[label].sum()) for label in LABELS
        },
        "images_with_other_categories": int(manifest["other_present"].sum()),
        "pair_ids_found": int((manifest["pair_id"].astype(str) != "").sum()),
    }
    stats = {
        "source": {
            "id": source.get("id", ""),
            "name": source.get("name", ""),
            "kaggle_ref": source.get("kaggle_ref", ""),
            "version": source.get("kaggle_version", ""),
            "original_source": source.get("original_source", ""),
            "license": source.get("license", ""),
        },
        "preparation": preparation_stats,
        "pilot": pilot_stats,
        "splits": split_stats,
    }

    write_manifest_csv(manifest, Path(manifest_path))
    write_split_stats_json(stats, Path(stats_path))
    write_category_stats_csv(category_statistics(instance_frame), Path(category_stats_path))
    return {
        "manifest_path": Path(manifest_path),
        "stats_path": Path(stats_path),
        "category_stats_path": Path(category_stats_path),
        "stats": stats,
    }


def _display_path(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return Path(path).name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare DeepFashion2 pilot manifest and grouped split."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--train-df", type=Path)
    parser.add_argument("--validation-df", type=Path)
    parser.add_argument("--annotations-train", type=Path)
    parser.add_argument("--annotations-validation", type=Path)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS_PATH)
    parser.add_argument("--category-stats", type=Path, default=DEFAULT_CATEGORY_STATS_PATH)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    dataframe_paths = None
    if args.train_df or args.validation_df:
        dataframe_paths = {}
        if args.train_df:
            dataframe_paths["train"] = args.train_df
        if args.validation_df:
            dataframe_paths["validation"] = args.validation_df

    annotation_dirs = None
    if args.annotations_train or args.annotations_validation:
        annotation_dirs = {}
        if args.annotations_train:
            annotation_dirs["train"] = args.annotations_train
        if args.annotations_validation:
            annotation_dirs["validation"] = args.annotations_validation

    result = run_preparation(
        config,
        dataframe_paths=dataframe_paths,
        annotation_dirs=annotation_dirs,
        manifest_path=args.manifest,
        stats_path=args.stats,
        category_stats_path=args.category_stats,
    )
    stats = result["stats"]
    print(
        f"DeepFashion2 pilot: selected={stats['pilot']['selected_images']} "
        f"instances={stats['preparation']['instance_rows']} "
        f"images_total={stats['preparation']['images_total']}"
    )
    for split_name, split_info in stats["splits"]["splits"].items():
        print(f"  {split_name}: images={split_info['images']} groups={split_info['groups']}")
    print(f"  manifest: {_display_path(result['manifest_path'])}")
    print(f"  stats: {_display_path(result['stats_path'])}")
    print(f"  category stats: {_display_path(result['category_stats_path'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
