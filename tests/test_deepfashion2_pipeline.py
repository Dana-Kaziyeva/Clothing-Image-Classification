from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.common import LABELS  # noqa: E402
from src.data.deepfashion2_manifest import (  # noqa: E402
    MANIFEST_COLUMNS,
    build_image_index,
    load_instance_frames,
    select_pilot,
    split_pilot,
    split_statistics,
)
from src.data.deepfashion2_mapping import map_categories  # noqa: E402
from src.data.deepfashion2_prepare import load_config, run_preparation  # noqa: E402


def _make_instance_frames(tmp_path: Path):
    train_rows = []
    label_categories = {
        "dress": "short sleeve dress",
        "trousers": "trousers",
        "skirt": "skirt",
        "outerwear": "short sleeve outwear",
        "upper_clothing": "long sleeve top",
    }
    for index in range(50):
        label = LABELS[index % len(LABELS)]
        image_name = f"{index + 1:06d}.jpg"
        train_rows.append(
            {
                "path": f"/kaggle/input/deepfashion2/deepfashion2_original_images/train/image/{image_name}",
                "category_name": label_categories[label],
                "img_width": 500,
                "img_height": 800,
            }
        )
    train_rows.append(
        {
            "path": "/kaggle/input/deepfashion2/deepfashion2_original_images/train/image/000051.jpg",
            "category_name": "shorts",
            "img_width": 500,
            "img_height": 800,
        }
    )
    train_rows.extend(
        [
            {
                "path": "/kaggle/input/deepfashion2/deepfashion2_original_images/train/image/000052.jpg",
                "category_name": "short sleeve top",
                "img_width": 500,
                "img_height": 800,
            },
            {
                "path": "/kaggle/input/deepfashion2/deepfashion2_original_images/train/image/000052.jpg",
                "category_name": "vest",
                "img_width": 500,
                "img_height": 800,
            },
        ]
    )
    validation_rows = []
    for index in range(5):
        image_name = f"v{index + 1:05d}.jpg"
        validation_rows.append(
            {
                "path": f"/kaggle/input/deepfashion2/deepfashion2_original_images/validation/image/{image_name}",
                "category_name": label_categories[LABELS[index]],
                "img_width": 400,
                "img_height": 600,
            }
        )

    train_df = tmp_path / "train.csv"
    validation_df = tmp_path / "validation.csv"
    pd.DataFrame(train_rows).to_csv(train_df, index=False)
    pd.DataFrame(validation_rows).to_csv(validation_df, index=False)
    return train_df, validation_df


def test_mapping_excludes_short_vest_sling_as_others():
    vector, mapped, others = map_categories(["short sleeve top", "vest", "sling"])
    assert vector == (0, 0, 0, 0, 1)
    assert mapped == ("upper_clothing",)
    assert others == ("sling", "vest")
    vector, mapped, others = map_categories(["shorts"])
    assert vector == (0, 0, 0, 0, 0)
    assert mapped == ()
    assert others == ("shorts",)
    with pytest.raises(ValueError):
        map_categories(["gloves"])


def test_image_index_aggregates_multi_label_and_drops_only_other_images(tmp_path):
    train_df, validation_df = _make_instance_frames(tmp_path)
    frames = load_instance_frames({"train": train_df, "validation": validation_df})
    index = build_image_index(frames)

    assert len(index) == 57
    assert int((index["label_count"] == 0).sum()) == 1
    mixed = index[index["deepfashion2_image_id"] == "train/000052.jpg"].iloc[0]
    assert mixed["upper_clothing"] == 1
    assert mixed["other_present"] == 1
    assert mixed["other_categories"] == "vest"
    assert mixed["instance_count"] == 2
    other_only = index[index["deepfashion2_image_id"] == "train/000051.jpg"].iloc[0]
    assert other_only["label_count"] == 0
    assert other_only["other_categories"] == "shorts"


def test_unknown_category_is_rejected(tmp_path):
    bad_df = tmp_path / "bad.csv"
    pd.DataFrame([{"path": "x/1.jpg", "category_name": "gloves"}]).to_csv(bad_df, index=False)
    with pytest.raises(ValueError, match="Unknown DeepFashion2 categories"):
        load_instance_frames({"train": bad_df})


def test_pilot_selection_is_deterministic_and_enforces_minimum(tmp_path):
    train_df, validation_df = _make_instance_frames(tmp_path)
    frames = load_instance_frames({"train": train_df, "validation": validation_df})
    index = build_image_index(frames)

    first = select_pilot(index, size=30, seed=42, min_positive_per_label=1)
    second = select_pilot(index, size=30, seed=42, min_positive_per_label=1)
    assert list(first["deepfashion2_image_id"]) == list(second["deepfashion2_image_id"])
    assert len(first) == 30
    assert all(int(first[label].sum()) >= 1 for label in LABELS)
    with pytest.raises(ValueError):
        select_pilot(index, size=3, seed=42, min_positive_per_label=3)


def test_prepare_pipeline_outputs_manifest_stats_and_preserves_groups(tmp_path):
    train_df, validation_df = _make_instance_frames(tmp_path)
    annotations_train = tmp_path / "annos_train"
    annotations_train.mkdir()
    for index in (1, 2):
        (annotations_train / f"{index:06d}.json").write_text(
            json.dumps({"pair_id": 7, "source": "shop"}), encoding="utf-8"
        )

    config = load_config(REPO_ROOT / "configs" / "deepfashion2.yaml")
    config["pilot"]["size"] = 56
    config["pilot"]["min_positive_per_label"] = 1
    manifests_dir = tmp_path / "manifests"
    manifest_path = manifests_dir / "pilot_manifest.csv"
    stats_path = manifests_dir / "split_stats.json"
    category_stats_path = manifests_dir / "category_stats.csv"

    result = run_preparation(
        config,
        dataframe_paths={"train": train_df, "validation": validation_df},
        annotation_dirs={"train": annotations_train},
        manifest_path=manifest_path,
        stats_path=stats_path,
        category_stats_path=category_stats_path,
    )

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["preparation"]["images_total"] == 57
    assert stats["preparation"]["images_without_mapped_labels"] == 1
    assert stats["pilot"]["selected_images"] == 56
    assert stats["pilot"]["images_with_other_categories"] == 1
    assert stats["pilot"]["pair_ids_found"] == 2
    assert stats["splits"]["total_images"] == 56
    assert stats["splits"]["leakage_checks"] == {
        "groups_in_multiple_splits": 0,
        "duplicate_image_ids": 0,
        "all_splits_nonempty": True,
    }
    assert set(stats["splits"]["splits"]) == {"train", "validation", "holdout"}
    for split_info in stats["splits"]["splits"].values():
        assert split_info["images"] > 0
        assert split_info["positive_counts"] == {label: split_info["positive_counts"][label] for label in LABELS}

    with manifest_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == MANIFEST_COLUMNS
        rows = list(reader)
    assert len(rows) == 56
    by_id = {row["deepfashion2_image_id"]: row for row in rows}
    assert by_id["train/000001.jpg"]["split"] == by_id["train/000002.jpg"]["split"]
    assert by_id["train/000001.jpg"]["group_id"] == "train:shop:7"
    assert by_id["train/000001.jpg"]["pair_id"] == "7"
    assert by_id["train/000052.jpg"]["other_present"] == "1"
    assert by_id["train/000052.jpg"]["other_categories"] == "vest"
    assert "000051.jpg" not in "".join(by_id)

    with category_stats_path.open(encoding="utf-8", newline="") as handle:
        category_rows = {row["category_name"]: row for row in csv.DictReader(handle)}
    assert category_rows["shorts"]["status"] == "excluded_as_other"
    assert category_rows["shorts"]["mapped_label"] == "others"
    assert category_rows["trousers"]["status"] == "mapped"
    assert category_rows["trousers"]["mapped_label"] == "trousers"

    assert result["manifest_path"] == manifest_path


def test_split_statistics_detects_group_leakage(tmp_path):
    train_df, validation_df = _make_instance_frames(tmp_path)
    frames = load_instance_frames({"train": train_df, "validation": validation_df})
    index = build_image_index(frames)
    pilot = select_pilot(index, size=30, seed=42, min_positive_per_label=1)
    split = split_pilot(pilot, ratios={"train": 0.5, "validation": 0.25, "holdout": 0.25}, seed=42)
    split_stats = split_statistics(split)
    assert split_stats["leakage_checks"]["groups_in_multiple_splits"] == 0
    # Force a leakage case.
    leaked = split.copy()
    first_two = list(leaked.index[:2])
    leaked.loc[first_two[0], "group_id"] = "same_group"
    leaked.loc[first_two[1], "group_id"] = "same_group"
    leaked.loc[first_two[0], "split"] = "train"
    leaked.loc[first_two[1], "split"] = "validation"
    with pytest.raises(ValueError, match="Split integrity check failed"):
        split_statistics(leaked)
