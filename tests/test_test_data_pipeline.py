from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageEnhance

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.build_manifest import MANIFEST_COLUMNS  # noqa: E402
from src.data.common import LABELS, parse_folder_labels  # noqa: E402
from src.data.duplicate_check import detect_duplicates  # noqa: E402
from src.data.image_validation import validate_images  # noqa: E402
from src.data.run_test_data_checks import run_pipeline  # noqa: E402


def _make_image(path: Path, seed: int, size: tuple[int, int] = (256, 256)) -> Image.Image:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    image = Image.fromarray(pixels, mode="RGB")
    image.save(path, format="JPEG", quality=95)
    return image


def test_parse_folder_labels_maps_all_tokens():
    assert parse_folder_labels("dress") == (1, 0, 0, 0, 0)
    assert parse_folder_labels("dre_tro_out_ski_upp") == (1, 1, 1, 1, 1)
    assert parse_folder_labels("skirt_trousers") == (0, 1, 1, 0, 0)
    assert parse_folder_labels("outwear") == (0, 0, 0, 1, 0)
    with pytest.raises(ValueError):
        parse_folder_labels("unknown_folder")


def test_validation_detects_unreadable_and_reads_metadata(tmp_path):
    source = tmp_path / "data"
    image_path = source / "dress" / "good.jpg"
    good = _make_image(image_path, seed=1)
    bad_path = source / "skirt" / "bad.jpg"
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.write_bytes(b"not an image")

    records = validate_images(source)
    assert [r["relative_path"] for r in records] == [
        "dress/good.jpg",
        "skirt/bad.jpg",
    ]
    good_record, bad_record = records
    assert good_record["readable"] is True
    assert good_record["validation_status"] == "ok"
    assert (good_record["width"], good_record["height"]) == good.size
    assert good_record["format"] == "JPEG"
    assert good_record["sha256"] == hashlib.sha256(image_path.read_bytes()).hexdigest()
    assert bad_record["readable"] is False
    assert bad_record["validation_status"] == "error"
    assert any(issue.startswith("error:unreadable") for issue in bad_record["issues"])


def test_full_pipeline_outputs_manifest_statistics_and_duplicates(tmp_path):
    source = tmp_path / "original_test_data"
    manifests_dir = tmp_path / "manifests"
    results_dir = tmp_path / "results"

    # Two unique images; b.jpg is copied to create an exact duplicate.
    a_path = source / "dress" / "a.jpg"
    b_path = source / "dress" / "b.jpg"
    c_path = source / "dre_out_trou" / "c.jpg"
    a_image = _make_image(a_path, seed=10)
    _make_image(b_path, seed=20)
    _make_image(c_path, seed=30)

    duplicate_path = source / "outwear" / "b_copy.jpg"
    duplicate_path.parent.mkdir(parents=True, exist_ok=True)
    duplicate_path.write_bytes(b_path.read_bytes())

    # Near-duplicate of a.jpg: slightly darker and re-encoded.
    near_path = source / "upper_clothing" / "a_near.jpg"
    near_path.parent.mkdir(parents=True, exist_ok=True)
    near_image = ImageEnhance.Brightness(a_image).enhance(0.98)
    near_image.save(near_path, format="JPEG", quality=90)

    broken_path = source / "skirt" / "broken.jpg"
    broken_path.parent.mkdir(parents=True, exist_ok=True)
    broken_path.write_bytes(b"corrupt")

    result = run_pipeline(
        source_dir=source,
        manifests_dir=manifests_dir,
        results_dir=results_dir,
    )

    # Step 6 validation summary.
    validation = result["validation_summary"]
    assert validation["total_files"] == 6
    assert validation["readable_files"] == 5
    assert validation["unreadable_files"] == 1
    assert validation["error_files"] == 1
    assert validation["formats"]["JPEG"] == 5

    # Step 7 duplicates.
    duplicates = result["duplicate_summary"]
    assert duplicates["exact_duplicate_groups"] == 1
    assert duplicates["exact_duplicate_files_in_groups"] == 2
    # Exact duplicate pair and near pair (a.jpg / a_near.jpg) must be candidates.
    candidate_paths = {
        frozenset((pair["relative_path_a"], pair["relative_path_b"]))
        for pair in result["near_duplicate_candidates"]
    }
    assert frozenset(("dress/a.jpg", "upper_clothing/a_near.jpg")) in candidate_paths
    assert frozenset(("dress/b.jpg", "outwear/b_copy.jpg")) in candidate_paths

    # Step 8 manifest.
    manifest_path = manifests_dir / "test_manifest.csv"
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == MANIFEST_COLUMNS
        rows = list(reader)
    assert len(rows) == 6
    by_path = {row["relative_path"]: row for row in rows}
    assert by_path["dre_out_trou/c.jpg"]["dress"] == "1"
    assert by_path["dre_out_trou/c.jpg"]["trousers"] == "1"
    assert by_path["dre_out_trou/c.jpg"]["outerwear"] == "1"
    assert by_path["dre_out_trou/c.jpg"]["skirt"] == "0"
    assert by_path["dre_out_trou/c.jpg"]["upper_clothing"] == "0"
    assert by_path["upper_clothing/a_near.jpg"]["upper_clothing"] == "1"
    assert by_path["skirt/broken.jpg"]["validation_status"] == "error"
    assert len(by_path["dress/a.jpg"]["sha256"]) == 64

    # Step 8 statistics JSON.
    stats_path = manifests_dir / "test_statistics.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["dataset"]["total_images"] == 6
    assert stats["dataset"]["folder_count"] == 5
    assert stats["dataset"]["labels_order"] == list(LABELS)
    assert stats["class_distribution"]["positive_counts"] == {
        "dress": 3,
        "trousers": 1,
        "skirt": 1,
        "outerwear": 2,
        "upper_clothing": 1,
    }
    assert stats["validation"]["error_files"] == 1
    assert stats["duplicates"]["exact_duplicate_groups"] == 1
    assert stats["artifact_paths"]["manifest"].endswith("test_manifest.csv")
    assert "generated_at_utc" not in stats

    # All output files exist and are non-empty.
    for path in result["paths"].values():
        assert path.exists()
        assert path.stat().st_size > 0
    report_text = (results_dir / "report.md").read_text(encoding="utf-8")
    assert report_text.startswith("# Test data checks report")
    assert "Source directory" not in report_text
    assert "Generated" not in report_text


def test_duplicate_detection_ignores_empty_sha():
    records = [
        {
            "image_id": "mall_001",
            "relative_path": "dress/x.jpg",
            "folder": "dress",
            "sha256": "",
            "readable": False,
        }
    ]
    duplicate_result = detect_duplicates(records)
    assert duplicate_result["summary"]["exact_duplicate_groups"] == 0
    assert duplicate_result["summary"]["near_duplicate_candidate_pairs"] == 0
    assert duplicate_result["summary"]["total_pairs_compared"] == 0
