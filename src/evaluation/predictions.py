"""Shared helpers for reading saved prediction CSV files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..data.common import LABELS


def load_prediction_csv(
    path: Path | str,
    *,
    labels: tuple[str, ...] = LABELS,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load a prediction CSV and return its frame, binary targets and probabilities."""
    frame = pd.read_csv(path)
    required = [f"true_{label}" for label in labels]
    required += [f"prob_{label}" for label in labels]
    required += [f"pred_{label}" for label in labels]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Prediction CSV is missing columns: {missing}")
    targets = frame[[f"true_{label}" for label in labels]].to_numpy(dtype=np.int64)
    probabilities = frame[[f"prob_{label}" for label in labels]].to_numpy(dtype=np.float64)
    if targets.size == 0:
        raise ValueError("Prediction CSV contains no rows")
    if not np.isin(targets, (0, 1)).all():
        raise ValueError("Prediction CSV targets must be 0/1")
    if (probabilities < 0.0).any() or (probabilities > 1.0).any():
        raise ValueError("Prediction CSV probabilities must be in [0, 1]")
    return frame, targets, probabilities
