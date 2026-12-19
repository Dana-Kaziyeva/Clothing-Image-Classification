"""Step 7 - exact duplicate check (SHA-256) and near-duplicate investigation."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_NEAR_THRESHOLDS = {
    "phash_max": 8,
    "ahash_max": 6,
    "dhash_max": 6,
}

NEAR_DUPLICATE_METHOD = (
    "Exact duplicates: equal SHA-256 file digests. "
    "Near-duplicate candidates: 64-bit perceptual hashes (aHash, dHash, pHash); "
    "pair is flagged if exact duplicate, or pHash hamming distance <= phash_max, "
    "or (aHash <= ahash_max and dHash <= dhash_max)."
)


def _dct_basis(size: int = 32) -> np.ndarray:
    """Orthonormal DCT-II basis matrix."""
    k = np.arange(size)[:, None]
    i = np.arange(size)[None, :]
    basis = np.cos(np.pi * (2 * i + 1) * k / (2 * size)) * np.sqrt(1.0 / size)
    basis[0, :] *= np.sqrt(0.5)
    return basis


_PHASH_DCT = _dct_basis(32)


def _bits_to_int(bits: np.ndarray) -> int:
    value = 0
    for bit in np.asarray(bits).ravel():
        value = (value << 1) | int(bool(bit))
    return value


def hashes_for_image(path: Path) -> dict[str, int]:
    """Compute aHash, dHash and pHash with one image decode."""
    with Image.open(path) as image:
        # JPEG draft decodes at reduced scale, which is enough for 8x8/32x32 hashes.
        if image.format == "JPEG":
            image.draft("RGB", (256, 256))
        gray = image.convert("L")
        ahash_pixels = np.asarray(gray.resize((8, 8), Image.Resampling.LANCZOS), dtype=np.float64)
        ahash = _bits_to_int(ahash_pixels > ahash_pixels.mean())
        dhash_pixels = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.float64)
        dhash = _bits_to_int(dhash_pixels[:, :-1] > dhash_pixels[:, 1:])
        phash_pixels = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    dct = _PHASH_DCT @ phash_pixels @ _PHASH_DCT.T
    low_frequency = dct[:8, :8]
    phash = _bits_to_int(low_frequency > np.median(low_frequency))
    return {"ahash": ahash, "dhash": dhash, "phash": phash}


def compute_perceptual_hashes(records: list[dict]) -> dict[str, dict[str, int]]:
    """Compute perceptual hashes for every readable image."""
    hashes: dict[str, dict[str, int]] = {}
    for record in records:
        if not record["readable"]:
            continue
        path = Path(record["absolute_path"])
        hashes[record["image_id"]] = hashes_for_image(path)
    return hashes


def detect_duplicates(records: list[dict], thresholds: dict | None = None) -> dict:
    """Find exact duplicate groups and near-duplicate candidate pairs."""
    settings = dict(DEFAULT_NEAR_THRESHOLDS)
    if thresholds:
        settings.update(thresholds)

    # Exact duplicates by SHA-256 (works for any file bytes).
    by_sha: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        if record.get("sha256"):
            by_sha[record["sha256"]].append(record)

    duplicate_groups = []
    duplicate_rows = []
    group_number = 0
    for sha256, group in sorted(
        by_sha.items(),
        key=lambda item: min(r["relative_path"].lower() for r in item[1]),
    ):
        if len(group) < 2:
            continue
        group_number += 1
        group_id = f"dup_{group_number:03d}"
        ordered = sorted(group, key=lambda r: r["relative_path"].lower())
        duplicate_groups.append(
            {
                "group_id": group_id,
                "sha256": sha256,
                "count": len(ordered),
                "image_ids": [r["image_id"] for r in ordered],
                "relative_paths": [r["relative_path"] for r in ordered],
                "folders": [r["folder"] for r in ordered],
            }
        )
        for record in ordered:
            duplicate_rows.append(
                {
                    "group_id": group_id,
                    "sha256": sha256,
                    "image_id": record["image_id"],
                    "relative_path": record["relative_path"],
                    "folder": record["folder"],
                    "width": record["width"],
                    "height": record["height"],
                    "file_size_bytes": record["file_size_bytes"],
                }
            )

    # Near-duplicate candidates using perceptual hashes.
    readable = [record for record in records if record["readable"]]
    hashes = compute_perceptual_hashes(readable)
    all_pairs = []
    candidate_pairs = []
    for index_a in range(len(readable)):
        record_a = readable[index_a]
        hash_a = hashes[record_a["image_id"]]
        for index_b in range(index_a + 1, len(readable)):
            record_b = readable[index_b]
            hash_b = hashes[record_b["image_id"]]
            ahash_distance = (hash_a["ahash"] ^ hash_b["ahash"]).bit_count()
            dhash_distance = (hash_a["dhash"] ^ hash_b["dhash"]).bit_count()
            phash_distance = (hash_a["phash"] ^ hash_b["phash"]).bit_count()
            exact_duplicate = bool(
                record_a.get("sha256") and record_a["sha256"] == record_b.get("sha256")
            )
            same_folder = record_a["folder"] == record_b["folder"]
            pair = {
                "image_a": record_a["image_id"],
                "relative_path_a": record_a["relative_path"],
                "folder_a": record_a["folder"],
                "image_b": record_b["image_id"],
                "relative_path_b": record_b["relative_path"],
                "folder_b": record_b["folder"],
                "same_folder": same_folder,
                "exact_duplicate": exact_duplicate,
                "ahash_distance": int(ahash_distance),
                "dhash_distance": int(dhash_distance),
                "phash_distance": int(phash_distance),
            }
            all_pairs.append(pair)
            is_candidate = (
                exact_duplicate
                or phash_distance <= settings["phash_max"]
                or (
                    ahash_distance <= settings["ahash_max"]
                    and dhash_distance <= settings["dhash_max"]
                )
            )
            if is_candidate:
                candidate_pairs.append({**pair, "manual_review_decision": ""})

    candidate_pairs.sort(
        key=lambda p: (
            not p["exact_duplicate"],
            p["phash_distance"],
            p["dhash_distance"],
            p["ahash_distance"],
            p["relative_path_a"].lower(),
            p["relative_path_b"].lower(),
        )
    )
    for rank, pair in enumerate(candidate_pairs, start=1):
        pair["pair_rank"] = rank

    all_pairs.sort(
        key=lambda p: (
            p["phash_distance"],
            p["dhash_distance"],
            p["ahash_distance"],
            p["relative_path_a"].lower(),
            p["relative_path_b"].lower(),
        )
    )
    closest_pairs = all_pairs[:10]

    return {
        "duplicate_groups": duplicate_groups,
        "duplicate_group_rows": duplicate_rows,
        "near_duplicate_candidates": candidate_pairs,
        "summary": {
            "exact_duplicate_groups": len(duplicate_groups),
            "exact_duplicate_files_in_groups": sum(g["count"] for g in duplicate_groups),
            "exact_duplicate_groups_detail": duplicate_groups,
            "near_duplicate_candidate_pairs": len(candidate_pairs),
            "near_duplicate_thresholds": settings,
            "total_pairs_compared": len(all_pairs),
            "closest_pairs_top10": closest_pairs,
            "method": NEAR_DUPLICATE_METHOD,
        },
    }
