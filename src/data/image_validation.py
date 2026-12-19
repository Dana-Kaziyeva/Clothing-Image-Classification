"""Step 6 - validate every own test image (readability, format, dimensions, size)."""

from __future__ import annotations

import statistics
from collections import Counter
from pathlib import Path

from PIL import Image

from .common import (
    FORMAT_TO_EXTENSIONS,
    LABELS,
    VALID_IMAGE_EXTENSIONS,
    compute_sha256,
    discover_image_files,
    make_relative_path,
)


def inspect_image(
    path: Path,
    folder: str,
    vector: tuple[int, ...],
    *,
    image_id: str,
    relative_path: str,
) -> dict:
    """Read-only inspection of one image file. Never modifies the original file."""
    path = Path(path)
    errors: list[str] = []
    warnings: list[str] = []

    try:
        file_size = path.stat().st_size
    except OSError as exc:
        file_size = 0
        errors.append(f"cannot_stat:{type(exc).__name__}")

    try:
        sha256 = compute_sha256(path)
    except OSError as exc:
        sha256 = ""
        errors.append(f"cannot_hash:{type(exc).__name__}")

    extension = path.suffix.lower()
    if extension not in VALID_IMAGE_EXTENSIONS:
        errors.append(f"unexpected_extension:{extension or '(none)'}")
    if file_size == 0:
        errors.append("empty_file")

    readable = False
    image_format = None
    mode = None
    width = None
    height = None
    try:
        with Image.open(path) as image:
            image_format = image.format
            mode = image.mode
            width, height = image.size
            image.verify()
        # verify() closes/invalidates the image object, so reopen and fully load it.
        with Image.open(path) as image:
            image.load()
        readable = True
    except Exception as exc:  # Pillow raises several exception types for bad files.
        errors.append(f"unreadable:{type(exc).__name__}:{exc}")

    if readable:
        allowed_extensions = FORMAT_TO_EXTENSIONS.get(image_format or "")
        if allowed_extensions is not None and extension not in allowed_extensions:
            errors.append(
                f"extension_format_mismatch:extension={extension},format={image_format}"
            )
        elif allowed_extensions is None:
            warnings.append(f"uncommon_format:{image_format}")

        if width is None or height is None or width <= 0 or height <= 0:
            errors.append("invalid_dimensions")
        else:
            if width < 224 or height < 224:
                warnings.append(f"smaller_than_224:{width}x{height}")
        if mode != "RGB":
            warnings.append(f"non_rgb_mode:{mode}")

    issues = [f"error:{item}" for item in errors] + [f"warning:{item}" for item in warnings]
    status = "error" if errors else ("warning" if warnings else "ok")

    record = {
        "image_id": image_id,
        "filename": path.name,
        "relative_path": relative_path,
        "absolute_path": str(path.resolve()),
        "folder": folder,
        **{label: int(bit) for label, bit in zip(LABELS, vector)},
        "width": width,
        "height": height,
        "format": image_format,
        "mode": mode,
        "file_size_bytes": int(file_size),
        "sha256": sha256,
        "readable": readable,
        "validation_status": status,
        "issues": issues,
    }
    return record


def validate_images(source_dir: Path) -> list[dict]:
    """Inspect all files in source_dir category folders, sorted by relative path."""
    entries = discover_image_files(source_dir)
    id_width = max(3, len(str(len(entries))))
    records: list[dict] = []
    for index, (folder, path, vector) in enumerate(entries, start=1):
        image_id = f"mall_{index:0{id_width}d}"
        relative_path = make_relative_path(path, Path(source_dir))
        records.append(
            inspect_image(
                path,
                folder,
                vector,
                image_id=image_id,
                relative_path=relative_path,
            )
        )
    return records


def _number_summary(values: list[float]) -> dict:
    if not values:
        return {"min": None, "max": None, "median": None, "mean": None}
    return {
        "min": min(values),
        "max": max(values),
        "median": statistics.median(values),
        "mean": round(statistics.mean(values), 2),
    }


def issue_code(issue: str) -> str:
    """Short issue key, e.g. 'error:unreadable:OSError:...' -> 'unreadable'."""
    text = issue.split(":", 1)[1] if ":" in issue else issue
    return text.split(":", 1)[0]


def summarize_validation(records: list[dict]) -> dict:
    """Aggregate step-6 file validation results."""
    readable = [record for record in records if record["readable"]]
    widths = [record["width"] for record in readable if record["width"] is not None]
    heights = [record["height"] for record in readable if record["height"] is not None]
    sizes = [record["file_size_bytes"] for record in records]

    issue_counts: Counter[str] = Counter()
    for record in records:
        for issue in record["issues"]:
            issue_counts[issue_code(issue)] += 1

    status_counts = Counter(record["validation_status"] for record in records)
    format_counts = Counter(record["format"] or "unknown" for record in readable)
    mode_counts = Counter(record["mode"] or "unknown" for record in readable)
    extension_counts = Counter(Path(record["filename"]).suffix.lower() or "(none)" for record in records)

    error_files = [
        {
            "image_id": record["image_id"],
            "relative_path": record["relative_path"],
            "issues": record["issues"],
        }
        for record in records
        if record["validation_status"] == "error"
    ]
    warning_files = [
        {
            "image_id": record["image_id"],
            "relative_path": record["relative_path"],
            "issues": record["issues"],
        }
        for record in records
        if record["validation_status"] == "warning"
    ]

    return {
        "total_files": len(records),
        "readable_files": len(readable),
        "unreadable_files": len(records) - len(readable),
        "status_counts": dict(sorted(status_counts.items())),
        "ok_files": status_counts.get("ok", 0),
        "warning_files": status_counts.get("warning", 0),
        "error_files": status_counts.get("error", 0),
        "formats": dict(sorted(format_counts.items())),
        "modes": dict(sorted(mode_counts.items())),
        "extensions": dict(sorted(extension_counts.items())),
        "width": _number_summary(widths),
        "height": _number_summary(heights),
        "file_size_bytes": _number_summary(sizes),
        "total_file_size_bytes": int(sum(sizes)),
        "issue_counts": dict(sorted(issue_counts.items())),
        "error_file_details": error_files,
        "warning_file_details": warning_files,
    }
