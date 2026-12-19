"""Shared constants and helpers for the own test-set processing pipeline."""

from __future__ import annotations

import hashlib
from pathlib import Path

# Canonical label order used for every five-element vector and manifest column.
LABELS = ("dress", "trousers", "skirt", "outerwear", "upper_clothing")

# Folder-name tokens we used in original_test_data/. Normalize `outwear` and
# `out` to the canonical label `outerwear`.
FOLDER_TOKEN_TO_LABEL = {
    "dress": "dress",
    "dre": "dress",
    "trousers": "trousers",
    "trou": "trousers",
    "tro": "trousers",
    "skirt": "skirt",
    "ski": "skirt",
    "skir": "skirt",
    "outerwear": "outerwear",
    "out": "outerwear",
    "outwear": "outerwear",
    "upper_clothing": "upper_clothing",
    "upper": "upper_clothing",
    "clothing": "upper_clothing",
    "upp": "upper_clothing",
}

VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".jpe", ".png", ".webp", ".bmp", ".tif", ".tiff"}

FORMAT_TO_EXTENSIONS = {
    "JPEG": {".jpg", ".jpeg", ".jpe"},
    "PNG": {".png"},
    "WEBP": {".webp"},
    "BMP": {".bmp"},
    "TIFF": {".tif", ".tiff"},
}

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_DIR = REPO_ROOT / "original_test_data"
DEFAULT_MANIFESTS_DIR = REPO_ROOT / "data" / "test" / "manifests"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "test_data_checks"


def parse_folder_labels(folder_name: str) -> tuple[int, int, int, int, int]:
    """Convert one folder name into the canonical five-bit label vector."""
    tokens = [token for token in folder_name.strip().lower().split("_") if token]
    if not tokens:
        raise ValueError("Folder name is empty")

    unknown = sorted({token for token in tokens if token not in FOLDER_TOKEN_TO_LABEL})
    if unknown:
        raise ValueError(f"Unknown token(s) in folder name '{folder_name}': {unknown}")

    present = {FOLDER_TOKEN_TO_LABEL[token] for token in tokens}
    return tuple(1 if label in present else 0 for label in LABELS)  # type: ignore[return-value]


def labels_from_vector(vector) -> list[str]:
    """Return the canonical label names whose bit is 1."""
    return [label for label, bit in zip(LABELS, vector) if int(bit) == 1]


def vector_to_string(vector) -> str:
    return "[" + ",".join(str(int(bit)) for bit in vector) + "]"


def compute_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_relative_path(path: Path, source_dir: Path) -> str:
    """Path relative to the repository root when possible, else to source_dir."""
    resolved = Path(path).resolve()
    for base in (REPO_ROOT.resolve(), Path(source_dir).resolve()):
        try:
            return resolved.relative_to(base).as_posix()
        except ValueError:
            continue
    return resolved.as_posix()


def discover_image_files(source_dir: Path) -> list[tuple[str, Path, tuple[int, ...]]]:
    """Return (folder_name, absolute_path, label_vector) for all files in category folders."""
    source_dir = Path(source_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Test data directory not found: {source_dir}")

    root_files = sorted(p.name for p in source_dir.iterdir() if p.is_file())
    if root_files:
        raise ValueError(
            "Files found directly in the dataset root (expected category folders only): "
            + ", ".join(root_files)
        )

    entries: list[tuple[str, Path, tuple[int, ...]]] = []
    for folder in sorted((p for p in source_dir.iterdir() if p.is_dir()), key=lambda p: p.name.lower()):
        vector = parse_folder_labels(folder.name)
        files = sorted(
            (p for p in folder.rglob("*") if p.is_file()),
            key=lambda p: p.relative_to(source_dir).as_posix().lower(),
        )
        for path in files:
            entries.append((folder.name, path, vector))

    entries.sort(key=lambda item: make_relative_path(item[1], source_dir).lower())
    return entries
