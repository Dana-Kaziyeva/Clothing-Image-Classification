"""Data loading for the DeepFashion2 pilot manifest."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .common import LABELS, REPO_ROOT

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LETTERBOX_FILL = (124, 116, 104)
PREPROCESS_MODES = ("crop", "letterbox")

REQUIRED_MANIFEST_COLUMNS = (
    "deepfashion2_image_id",
    "image_rel_path",
    "split",
    *LABELS,
)

SPLITS = ("train", "validation", "holdout")


def resolve_path(path: Path | str) -> Path:
    """Resolve a path relative to the repository root when not absolute."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return REPO_ROOT / candidate


def load_public_manifest(manifest_path: Path | str) -> pd.DataFrame:
    """Load and validate the DeepFashion2 pilot manifest."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Public manifest not found: {path}")
    frame = pd.read_csv(path)
    missing = [column for column in REQUIRED_MANIFEST_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Public manifest is missing columns: {missing}")
    unknown_splits = sorted(set(frame["split"].astype(str)) - set(SPLITS))
    if unknown_splits:
        raise ValueError(f"Unknown splits in public manifest: {unknown_splits}")
    if frame["deepfashion2_image_id"].duplicated().any():
        raise ValueError("Public manifest contains duplicate image ids")
    for label in LABELS:
        values = frame[label]
        if not values.isin([0, 1]).all():
            raise ValueError(f"Label column {label} must contain only 0/1 values")
    return frame


def _pil_resize_shorter(image: Image.Image, shorter_size: int) -> Image.Image:
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("Image has zero width or height")
    if width < height:
        new_width = shorter_size
        new_height = max(1, int(round(height * shorter_size / width)))
    else:
        new_height = shorter_size
        new_width = max(1, int(round(width * shorter_size / height)))
    return image.resize((new_width, new_height), Image.Resampling.BILINEAR)


def _center_crop(image: Image.Image, size: int) -> Image.Image:
    width, height = image.size
    left = max(0, (width - size) // 2)
    top = max(0, (height - size) // 2)
    return image.crop((left, top, left + size, top + size))


def _random_crop_and_flip(
    image: Image.Image, size: int, resize_size: int, rng: random.Random
) -> Image.Image:
    image = _pil_resize_shorter(image, resize_size)
    width, height = image.size
    max_left = max(0, width - size)
    max_top = max(0, height - size)
    left = rng.randint(0, max_left) if max_left > 0 else 0
    top = rng.randint(0, max_top) if max_top > 0 else 0
    cropped = image.crop((left, top, left + size, top + size))
    if rng.random() < 0.5:
        cropped = cropped.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return cropped


def _letterbox(image: Image.Image, size: int) -> Image.Image:
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("Image has zero width or height")
    scale = size / max(width, height)
    new_width = max(1, min(size, int(round(width * scale))))
    new_height = max(1, min(size, int(round(height * scale))))
    resized = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), LETTERBOX_FILL)
    left = (size - new_width) // 2
    top = (size - new_height) // 2
    canvas.paste(resized, (left, top))
    return canvas


def prepare_image(
    image: Image.Image,
    *,
    image_size: int,
    resize_size: int,
    augment: bool,
    rng: random.Random | None = None,
    preprocess: str = "crop",
) -> torch.Tensor:
    """Preprocess, normalize and convert an RGB PIL image to a float CHW tensor."""
    if preprocess not in PREPROCESS_MODES:
        raise ValueError(f"Unsupported preprocess mode: {preprocess}")
    if preprocess == "crop" and resize_size < image_size:
        raise ValueError("resize_size must be >= image_size")
    image = image.convert("RGB")
    if preprocess == "letterbox":
        if augment and rng is None:
            raise ValueError("augment=True requires a random generator")
        image = _letterbox(image, image_size)
        if augment and rng.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    elif augment:
        if rng is None:
            raise ValueError("augment=True requires a random generator")
        image = _random_crop_and_flip(image, image_size, resize_size, rng)
    else:
        image = _center_crop(_pil_resize_shorter(image, resize_size), image_size)

    array = np.asarray(image, dtype=np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    array = (array - mean) / std
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))


class DeepFashion2Dataset(Dataset):
    """Manifest-backed multi-label image dataset for one split."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        images_root: Path | str,
        *,
        split: str,
        image_size: int = 224,
        resize_size: int = 256,
        augment: bool = False,
        seed: int = 42,
        preprocess: str = "crop",
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        if preprocess not in PREPROCESS_MODES:
            raise ValueError(f"Unsupported preprocess mode: {preprocess}")
        subset = manifest[manifest["split"] == split].reset_index(drop=True)
        if subset.empty:
            raise ValueError(f"No images found for split: {split}")
        self.frame = subset
        self.images_root = Path(images_root)
        self.split = split
        self.image_size = int(image_size)
        self.resize_size = int(resize_size)
        self.preprocess = preprocess
        self.augment = bool(augment)
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.frame)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        relative = str(row["image_rel_path"]).replace("\\", "/")
        image_path = self.images_root / relative
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing public image for {row['deepfashion2_image_id']}: {relative}")
        rng = random.Random(self.seed * 100003 + self.epoch * 10007 + int(index))
        with Image.open(image_path) as handle:
            image = handle.convert("RGB")
        tensor = prepare_image(
            image,
            image_size=self.image_size,
            resize_size=self.resize_size,
            augment=self.augment,
            rng=rng,
            preprocess=self.preprocess,
        )
        labels = torch.tensor([float(row[label]) for label in LABELS], dtype=torch.float32)
        return tensor, labels, str(row["deepfashion2_image_id"])


def collate_batch(batch):
    images = torch.stack([item[0] for item in batch], dim=0)
    labels = torch.stack([item[1] for item in batch], dim=0)
    image_ids = [item[2] for item in batch]
    return images, labels, image_ids
