"""Single entry point for test processing plan steps 6, 7 and 8.

Run from the repository root:
    python -m src.data.run_test_data_checks
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .build_manifest import (
    build_statistics,
    write_manifest_csv,
    write_statistics_json,
)
from .common import DEFAULT_MANIFESTS_DIR, DEFAULT_RESULTS_DIR, DEFAULT_SOURCE_DIR, LABELS
from .duplicate_check import DEFAULT_NEAR_THRESHOLDS, detect_duplicates
from .image_validation import summarize_validation, validate_images

ISSUE_COLUMNS = ["image_id", "relative_path", "folder", "validation_status", "issues"]
DUPLICATE_GROUP_COLUMNS = [
    "group_id",
    "sha256",
    "image_id",
    "relative_path",
    "folder",
    "width",
    "height",
    "file_size_bytes",
]
NEAR_CANDIDATE_COLUMNS = [
    "pair_rank",
    "image_a",
    "relative_path_a",
    "folder_a",
    "image_b",
    "relative_path_b",
    "folder_b",
    "same_folder",
    "exact_duplicate",
    "ahash_distance",
    "dhash_distance",
    "phash_distance",
    "manual_review_decision",
]


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def _md_table(headers: list[str], rows: list[list]) -> str:
    def cell(value) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(cell(item) for item in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(cell(item) for item in row) + " |")
    return "\n".join(lines)


def _display_path(path: Path) -> str:
    from .common import REPO_ROOT

    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.name


def build_markdown_report(
    *,
    statistics: dict,
    artifact_paths: dict[str, Path],
) -> str:
    validation = statistics["validation"]
    duplicates = statistics["duplicates"]
    distribution = statistics["class_distribution"]
    class_counts = distribution["positive_counts"]

    lines = [
        "# Test data checks report (steps 6-8)",
        "",
        f"- Images inspected: {validation['total_files']}",
        "",
        "## Step 6 - File validation",
        "",
        _md_table(
            ["Metric", "Value"],
            [
                ["Total files", validation["total_files"]],
                ["Readable", validation["readable_files"]],
                ["Unreadable", validation["unreadable_files"]],
                ["Status ok / warning / error", f"{validation['ok_files']} / {validation['warning_files']} / {validation['error_files']}"],
                ["Formats", ", ".join(f"{k}: {v}" for k, v in validation["formats"].items()) or "none"],
                ["Modes", ", ".join(f"{k}: {v}" for k, v in validation["modes"].items()) or "none"],
                ["Width min / median / max", f"{validation['width']['min']} / {validation['width']['median']} / {validation['width']['max']}"],
                ["Height min / median / max", f"{validation['height']['min']} / {validation['height']['median']} / {validation['height']['max']}"],
                ["File size bytes min / median / max", f"{validation['file_size_bytes']['min']} / {validation['file_size_bytes']['median']} / {validation['file_size_bytes']['max']}"],
                ["Total file size (bytes)", validation["total_file_size_bytes"]],
            ],
        ),
        "",
        "Issue counts: "
        + (", ".join(f"`{k}`: {v}" for k, v in validation["issue_counts"].items()) or "none"),
        "",
        f"Per-file issues CSV: `{_display_path(artifact_paths['validation_issues'])}`",
        "",
        "## Step 7 - Duplicate check",
        "",
        f"- Exact duplicate groups: **{duplicates['exact_duplicate_groups']}** "
        f"(files in groups: {duplicates['exact_duplicate_files_in_groups']})",
        f"- Near-duplicate candidate pairs: **{duplicates['near_duplicate_candidate_pairs']}**",
        f"- Thresholds: {duplicates['near_duplicate_thresholds']}",
        f"- Pairs compared: {duplicates['total_pairs_compared']}",
        f"- Method: {duplicates['method']}",
        "",
        f"Exact duplicate groups CSV: `{_display_path(artifact_paths['duplicate_groups'])}`",
        "",
        f"Near-duplicate candidates CSV: `{_display_path(artifact_paths['near_duplicate_candidates'])}`",
        "",
    ]

    if duplicates["exact_duplicate_groups_detail"]:
        lines += ["### Exact duplicate groups", ""]
        for group in duplicates["exact_duplicate_groups_detail"]:
            lines.append(
                f"- `{group['group_id']}` ({group['count']} files, sha256 `{group['sha256']}`): "
                + ", ".join(f"`{path}`" for path in group["relative_paths"])
            )
        lines.append("")

    closest = duplicates["closest_pairs_top10"]
    if closest:
        lines += [
            "### Closest pairs (top 10, evidence for near-duplicate check)",
            "",
            _md_table(
                ["Image A", "Image B", "Same folder", "pHash", "dHash", "aHash", "Exact"],
                [
                    [
                        pair["relative_path_a"],
                        pair["relative_path_b"],
                        pair["same_folder"],
                        pair["phash_distance"],
                        pair["dhash_distance"],
                        pair["ahash_distance"],
                        pair["exact_duplicate"],
                    ]
                    for pair in closest
                ],
            ),
            "",
        ]
    if duplicates["near_duplicate_candidate_pairs"]:
        lines += [
            f"Review each candidate pair manually and fill `manual_review_decision` in "
            f"`{_display_path(artifact_paths['near_duplicate_candidates'])}`.",
            "",
        ]

    rows = [
        [
            label,
            class_counts[label],
            distribution["negative_counts"][label],
            f"{distribution['prevalence'][label]:.4f}",
        ]
        for label in LABELS
    ]
    cardinality = statistics["label_cardinality"]["labels_per_image"]
    lines += [
        "## Step 8 - Manifest and statistics",
        "",
        f"- Manifest: `{_display_path(artifact_paths['manifest'])}` ({statistics['dataset']['total_images']} rows)",
        f"- Statistics: `{_display_path(artifact_paths['statistics'])}`",
        "",
        "### Class positives",
        "",
        _md_table(["Label", "Positive images", "Negative images", "Prevalence"], rows),
        "",
        "### Label cardinality (number of labels per image)",
        "",
        _md_table(["Labels per image", "Images"], [[k, v] for k, v in cardinality.items()]),
        "",
        f"- Positive label assignments total: {distribution['positive_label_assignments_total']}",
        f"- Imbalance ratio (max/min positives): {distribution['imbalance_ratio_max_to_min']}",
        f"- Mean labels per image: {statistics['label_cardinality']['mean_labels_per_image']}",
        "",
    ]
    return "\n".join(lines)


def run_pipeline(
    source_dir: Path | str = DEFAULT_SOURCE_DIR,
    manifests_dir: Path | str = DEFAULT_MANIFESTS_DIR,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    thresholds: dict | None = None,
) -> dict:
    """Run steps 6, 7, 8 and write all output artifacts. Original images are read-only."""
    source_dir = Path(source_dir)
    manifests_dir = Path(manifests_dir)
    results_dir = Path(results_dir)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = manifests_dir / "test_manifest.csv"
    statistics_path = manifests_dir / "test_statistics.json"
    validation_issues_path = results_dir / "validation_issues.csv"
    duplicate_groups_path = results_dir / "duplicate_groups.csv"
    near_candidates_path = results_dir / "near_duplicate_candidates.csv"
    report_path = results_dir / "report.md"

    # Step 6: validate files.
    records = validate_images(source_dir)
    validation_summary = summarize_validation(records)
    issue_rows = [
        {
            "image_id": record["image_id"],
            "relative_path": record["relative_path"],
            "folder": record["folder"],
            "validation_status": record["validation_status"],
            "issues": "; ".join(record["issues"]),
        }
        for record in records
        if record["issues"]
    ]
    _write_csv(validation_issues_path, ISSUE_COLUMNS, issue_rows)

    # Step 7: duplicate checks.
    duplicate_result = detect_duplicates(records, thresholds)
    _write_csv(
        duplicate_groups_path,
        DUPLICATE_GROUP_COLUMNS,
        duplicate_result["duplicate_group_rows"],
    )
    _write_csv(
        near_candidates_path,
        NEAR_CANDIDATE_COLUMNS,
        duplicate_result["near_duplicate_candidates"],
    )

    # Step 8: manifest and statistics.
    write_manifest_csv(records, manifest_path)
    artifact_paths = {
        "manifest": manifest_path,
        "statistics": statistics_path,
        "validation_issues": validation_issues_path,
        "duplicate_groups": duplicate_groups_path,
        "near_duplicate_candidates": near_candidates_path,
        "report": report_path,
    }
    statistics = build_statistics(
        records,
        validation_summary,
        duplicate_result["summary"],
        artifact_paths=artifact_paths,
    )
    write_statistics_json(statistics, statistics_path)

    report_text = build_markdown_report(
        statistics=statistics,
        artifact_paths=artifact_paths,
    )
    report_path.write_text(report_text, encoding="utf-8", newline="\n")

    return {
        "paths": artifact_paths,
        "validation_summary": validation_summary,
        "duplicate_summary": duplicate_result["summary"],
        "near_duplicate_candidates": duplicate_result["near_duplicate_candidates"],
        "statistics": statistics,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run own test-set checks: file validation, duplicates, manifest and statistics."
    )
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--manifests-dir", type=Path, default=DEFAULT_MANIFESTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--phash-max", type=int, default=DEFAULT_NEAR_THRESHOLDS["phash_max"])
    parser.add_argument("--ahash-max", type=int, default=DEFAULT_NEAR_THRESHOLDS["ahash_max"])
    parser.add_argument("--dhash-max", type=int, default=DEFAULT_NEAR_THRESHOLDS["dhash_max"])
    args = parser.parse_args(argv)

    result = run_pipeline(
        source_dir=args.source_dir,
        manifests_dir=args.manifests_dir,
        results_dir=args.results_dir,
        thresholds={
            "phash_max": args.phash_max,
            "ahash_max": args.ahash_max,
            "dhash_max": args.dhash_max,
        },
    )
    validation = result["validation_summary"]
    duplicates = result["duplicate_summary"]
    distribution = result["statistics"]["class_distribution"]

    print(
        "Step 6 validation: "
        f"total={validation['total_files']} readable={validation['readable_files']} "
        f"ok={validation['ok_files']} warning={validation['warning_files']} error={validation['error_files']}"
    )
    print(
        "Step 7 duplicates: "
        f"exact_groups={duplicates['exact_duplicate_groups']} "
        f"near_candidate_pairs={duplicates['near_duplicate_candidate_pairs']} "
        f"pairs_compared={duplicates['total_pairs_compared']}"
    )
    print(
        "Step 8 manifest: "
        f"rows={result['statistics']['dataset']['total_images']} positives="
        + ", ".join(f"{label}={distribution['positive_counts'][label]}" for label in LABELS)
    )
    print("Output files:")
    for name, path in result["paths"].items():
        print(f"  {name}: {_display_path(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
