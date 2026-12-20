"""Build visual contact sheets from error-analysis candidate rows."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from ..data.common import REPO_ROOT
from ..data.public_dataset import resolve_path


def _image_index(manifest_path: Path | str, images_root: Path | str | None) -> dict[str, Path]:
    frame = pd.read_csv(manifest_path)
    root = Path(images_root) if images_root is not None else REPO_ROOT
    if not root.is_absolute():
        root = resolve_path(root)
    if "deepfashion2_image_id" in frame.columns and "image_rel_path" in frame.columns:
        id_column, path_column = "deepfashion2_image_id", "image_rel_path"
    elif "image_id" in frame.columns and "relative_path" in frame.columns:
        id_column, path_column = "image_id", "relative_path"
    else:
        raise ValueError("Manifest must contain image id and relative path columns")
    return {
        str(row[id_column]): root / str(row[path_column]).replace("\\", "/")
        for _, row in frame.iterrows()
    }


def _read_error_rows(path: Path | str) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Error CSV contains no rows")
    missing = [column for column in ("image_id", "true_labels", "predicted_labels") if column not in rows[0]]
    if missing:
        raise ValueError(f"Error CSV is missing columns: {missing}")
    return rows


def _fit_thumbnail(image: Image.Image, size: int) -> Image.Image:
    return ImageOps.fit(image.convert("RGB"), (size, size), method=Image.Resampling.BILINEAR)


def _make_sheet(rows: list[dict], image_index: dict[str, Path], path: Path, *, columns: int, thumb_size: int) -> dict:
    caption_height = 72
    cell_width = thumb_size
    cell_height = thumb_size + caption_height
    row_count = max(1, (len(rows) + columns - 1) // columns)
    canvas = Image.new("RGB", (columns * cell_width, row_count * cell_height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    missing = []
    for position, row in enumerate(rows):
        column = position % columns
        line = position // columns
        left = column * cell_width
        top = line * cell_height
        image_path = image_index.get(str(row["image_id"]))
        if image_path is None or not image_path.is_file():
            missing.append(str(row["image_id"]))
            draw.rectangle((left, top, left + thumb_size - 1, top + thumb_size - 1), outline=(200, 0, 0))
            draw.text((left + 4, top + 4), "missing", fill=(200, 0, 0))
        else:
            with Image.open(image_path) as handle:
                thumbnail = _fit_thumbnail(handle, thumb_size)
            canvas.paste(thumbnail, (left, top))
        caption = [
            f"id: {row['image_id']}",
            f"true: {row.get('true_labels', '')}",
            f"pred: {row.get('predicted_labels', '')}",
            f"FP: {row.get('false_positives', '')}  FN: {row.get('false_negatives', '')}",
        ]
        if row.get("cause"):
            caption.append(f"cause: {row['cause']}")
        for line_number, text in enumerate(caption[:5]):
            draw.text((left + 4, top + thumb_size + 4 + line_number * 13), text[:50], fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="JPEG", quality=90)
    return {"path": path, "rows": len(rows), "missing": missing}


def make_error_gallery(
    error_rows_csv: Path | str,
    manifest_path: Path | str,
    images_root: Path | str | None,
    output_dir: Path | str,
    *,
    columns: int = 3,
    thumb_size: int = 220,
    max_rows: int | None = None,
) -> dict:
    """Create one gallery sheet, or one sheet per `cause` if that column exists."""
    if columns <= 0 or thumb_size <= 0:
        raise ValueError("columns and thumb_size must be positive")
    rows = _read_error_rows(error_rows_csv)
    if max_rows is not None:
        rows = rows[: int(max_rows)]
    image_index = _image_index(manifest_path, images_root)
    output_dir = Path(output_dir)
    if rows and "cause" in rows[0] and any(str(row.get("cause", "")).strip() for row in rows):
        causes = []
        grouped: dict[str, list[dict]] = {}
        for row in rows:
            cause = str(row.get("cause", "")).strip() or "uncategorized"
            if cause not in grouped:
                causes.append(cause)
                grouped[cause] = []
            grouped[cause].append(row)
        sheets = []
        for cause in causes:
            safe_name = "".join(character if character.isalnum() or character in ("-", "_") else "_" for character in cause)
            sheet = _make_sheet(
                grouped[cause],
                image_index,
                output_dir / f"errors_{safe_name}.jpg",
                columns=columns,
                thumb_size=thumb_size,
            )
            sheets.append({"cause": cause, **sheet})
        return {"sheets": sheets, "total_rows": len(rows)}
    sheet = _make_sheet(rows, image_index, output_dir / "errors_gallery.jpg", columns=columns, thumb_size=thumb_size)
    return {"sheets": [{"cause": "", **sheet}], "total_rows": len(rows)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build contact sheets from error-analysis CSV rows.")
    parser.add_argument("--errors", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--thumb-size", type=int, default=220)
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args(argv)
    result = make_error_gallery(
        args.errors,
        args.manifest,
        args.images_root,
        args.output_dir,
        columns=args.columns,
        thumb_size=args.thumb_size,
        max_rows=args.max_rows,
    )
    print(f"Built {len(result['sheets'])} gallery sheet(s) from {result['total_rows']} error rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
