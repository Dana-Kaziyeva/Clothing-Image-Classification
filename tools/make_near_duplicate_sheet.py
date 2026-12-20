"""Build a local two-column table of near-duplicate image pairs.

Each row contains one candidate pair: left image and right image, with no text.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANDIDATES = REPO_ROOT / "results" / "public_data_audit" / "near_duplicate_candidates.csv"


def _load_index(index_path: Path) -> dict[str, dict]:
    with index_path.open("r", encoding="utf-8", newline="") as handle:
        return {row["deepfashion2_image_id"]: row for row in csv.DictReader(handle)}


def _resolve_image(review_dir: Path, index_row: dict) -> Path:
    candidate = review_dir / index_row["review_path"]
    if candidate.is_file():
        return candidate
    flat_id = index_row["deepfashion2_image_id"].replace("/", "_")
    matches = sorted(review_dir.rglob(f"*{flat_id}"))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Image not found for {index_row['deepfashion2_image_id']} "
        f"(looked for {index_row['review_path']})"
    )


def _thumb(path: Path, size: int) -> Image.Image:
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    return ImageOps.contain(image, (size, size), Image.Resampling.LANCZOS)


def build_table(
    pairs: list[dict],
    index: dict[str, dict],
    review_dir: Path,
    output_path: Path,
    *,
    thumb_size: int = 420,
    gap: int = 10,
) -> None:
    cell = thumb_size
    width = 2 * cell + 3 * gap
    height = len(pairs) * (cell + gap) + gap
    canvas = Image.new("RGB", (width, height), (255, 255, 255))

    for row_number, pair in enumerate(pairs):
        top = gap + row_number * (cell + gap)
        for column, side in enumerate(("image_a", "image_b")):
            image_id = pair[side]
            index_row = index.get(image_id)
            if index_row is None:
                raise KeyError(f"Missing index row for {image_id}")
            image_path = _resolve_image(review_dir, index_row)
            thumbnail = _thumb(image_path, thumb_size)
            left = gap + column * (cell + gap)
            x = left + (cell - thumbnail.width) // 2
            y = top + (cell - thumbnail.height) // 2
            canvas.paste(thumbnail, (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="JPEG", quality=92)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Show near-duplicate candidate pairs as a plain two-column table."
    )
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--thumb-size", type=int, default=420)
    parser.add_argument("--open", action="store_true", help="Open the generated image.")
    args = parser.parse_args(argv)

    review_dir = args.review_dir
    index_path = args.index or (review_dir / "review_index_v2.csv")
    output_path = args.output or (review_dir / "duplicate_review_sheets" / "duplicate_pairs_table.jpg")
    index = _load_index(index_path)
    with args.candidates.open("r", encoding="utf-8", newline="") as handle:
        pairs = list(csv.DictReader(handle))

    build_table(
        pairs,
        index,
        review_dir,
        output_path,
        thumb_size=args.thumb_size,
    )
    print(f"{output_path} ({len(pairs)} pairs)")
    if args.open and hasattr(os, "startfile"):
        os.startfile(output_path)  # type: ignore[attr-defined]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
