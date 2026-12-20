"""Bootstrap confidence intervals for macro-F1 comparisons."""

from __future__ import annotations

import numpy as np

from ..data.common import LABELS


def _validate_arrays(targets, probabilities, *, labels: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if targets.ndim != 2 or probabilities.ndim != 2:
        raise ValueError("targets and probabilities must be 2D arrays")
    if targets.shape != probabilities.shape:
        raise ValueError("targets and probabilities must have the same shape")
    if targets.shape[1] != len(labels):
        raise ValueError("label count does not match number of columns")
    if targets.shape[0] == 0:
        raise ValueError("targets and probabilities must not be empty")
    if (probabilities < 0.0).any() or (probabilities > 1.0).any():
        raise ValueError("probabilities must be in [0, 1]")
    return targets, probabilities


def _threshold_vector(thresholds, num_classes: int) -> np.ndarray:
    if np.ndim(thresholds) == 0:
        values = np.full(num_classes, float(thresholds), dtype=np.float64)
    else:
        values = np.asarray(thresholds, dtype=np.float64)
        if values.shape != (num_classes,):
            raise ValueError("threshold vector length does not match number of classes")
    if ((values < 0.0) | (values > 1.0)).any():
        raise ValueError("thresholds must be in [0, 1]")
    return values


def macro_f1_score(targets, probabilities, *, thresholds=0.5, labels: tuple[str, ...] = LABELS) -> float:
    """Compute unrounded macro-F1 for multi-label predictions."""
    targets, probabilities = _validate_arrays(targets, probabilities, labels=labels)
    threshold_values = _threshold_vector(thresholds, targets.shape[1])
    predictions = probabilities >= threshold_values.reshape(1, -1)
    positive = targets == 1
    f1_values = []
    for index in range(targets.shape[1]):
        true_column = positive[:, index]
        pred_column = predictions[:, index]
        tp = int(np.sum(true_column & pred_column))
        fp = int(np.sum((~true_column) & pred_column))
        fn = int(np.sum(true_column & (~pred_column)))
        denominator = 2 * tp + fp + fn
        f1_values.append((2.0 * tp / denominator) if denominator > 0 else 0.0)
    return float(np.mean(f1_values))


def paired_bootstrap_macro_f1_difference(
    targets,
    probabilities_a,
    probabilities_b,
    *,
    thresholds_a=0.5,
    thresholds_b=0.5,
    n_resamples: int = 2000,
    seed: int = 42,
    confidence_level: float = 0.95,
    labels: tuple[str, ...] = LABELS,
) -> dict:
    """Paired bootstrap CI for macro-F1(A) - macro-F1(B) over the same samples."""
    targets, probabilities_a = _validate_arrays(targets, probabilities_a, labels=labels)
    targets_b, probabilities_b = _validate_arrays(targets, probabilities_b, labels=labels)
    if targets_b.shape != targets.shape:
        raise ValueError("both prediction sets must have the same shape")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must be between 0 and 1")
    threshold_a = _threshold_vector(thresholds_a, targets.shape[1])
    threshold_b = _threshold_vector(thresholds_b, targets.shape[1])
    observed_a = macro_f1_score(targets, probabilities_a, thresholds=threshold_a, labels=labels)
    observed_b = macro_f1_score(targets, probabilities_b, thresholds=threshold_b, labels=labels)
    observed_difference = observed_a - observed_b
    rng = np.random.default_rng(seed)
    differences = np.empty(int(n_resamples), dtype=np.float64)
    for index in range(int(n_resamples)):
        sample = rng.integers(0, targets.shape[0], size=targets.shape[0])
        sample_targets = targets[sample]
        differences[index] = macro_f1_score(
            sample_targets,
            probabilities_a[sample],
            thresholds=threshold_a,
            labels=labels,
        ) - macro_f1_score(
            sample_targets,
            probabilities_b[sample],
            thresholds=threshold_b,
            labels=labels,
        )
    alpha = (1.0 - confidence_level) / 2.0
    return {
        "comparison": "A_minus_B",
        "n_samples": int(targets.shape[0]),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "confidence_level": float(confidence_level),
        "macro_f1_a": round(observed_a, 6),
        "macro_f1_b": round(observed_b, 6),
        "observed_difference": round(observed_difference, 6),
        "ci_lower": round(float(np.percentile(differences, 100.0 * alpha)), 6),
        "ci_upper": round(float(np.percentile(differences, 100.0 * (1.0 - alpha))), 6),
        "bootstrap_mean": round(float(differences.mean()), 6),
        "bootstrap_std": round(float(differences.std(ddof=0)), 6),
    }


def paired_bootstrap_seed_mean_macro_f1_difference(
    targets,
    probabilities_a_list,
    probabilities_b_list,
    *,
    thresholds_a=0.5,
    thresholds_b=0.5,
    n_resamples: int = 2000,
    seed: int = 42,
    confidence_level: float = 0.95,
    labels: tuple[str, ...] = LABELS,
) -> dict:
    """Paired bootstrap CI for the seed-mean macro-F1(A) - macro-F1(B) over the same samples."""
    targets = np.asarray(targets, dtype=np.int64)
    if targets.ndim != 2 or targets.shape[0] == 0:
        raise ValueError("targets must be a non-empty 2D array")
    if targets.shape[1] != len(labels):
        raise ValueError("label count does not match number of columns")
    probabilities_a_list = list(probabilities_a_list)
    probabilities_b_list = list(probabilities_b_list)
    if not probabilities_a_list or not probabilities_b_list:
        raise ValueError("probability lists must not be empty")
    if len(probabilities_a_list) != len(probabilities_b_list):
        raise ValueError("probability lists must have the same length")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must be between 0 and 1")
    validated_a = [
        _validate_arrays(targets, probabilities, labels=labels)[1] for probabilities in probabilities_a_list
    ]
    validated_b = [
        _validate_arrays(targets, probabilities, labels=labels)[1] for probabilities in probabilities_b_list
    ]
    threshold_a = _threshold_vector(thresholds_a, targets.shape[1])
    threshold_b = _threshold_vector(thresholds_b, targets.shape[1])
    observed_a = float(
        np.mean([macro_f1_score(targets, p, thresholds=threshold_a, labels=labels) for p in validated_a])
    )
    observed_b = float(
        np.mean([macro_f1_score(targets, p, thresholds=threshold_b, labels=labels) for p in validated_b])
    )
    observed_difference = observed_a - observed_b
    rng = np.random.default_rng(seed)
    differences = np.empty(int(n_resamples), dtype=np.float64)
    for index in range(int(n_resamples)):
        sample = rng.integers(0, targets.shape[0], size=targets.shape[0])
        sample_targets = targets[sample]
        score_a = float(
            np.mean(
                [
                    macro_f1_score(sample_targets, p[sample], thresholds=threshold_a, labels=labels)
                    for p in validated_a
                ]
            )
        )
        score_b = float(
            np.mean(
                [
                    macro_f1_score(sample_targets, p[sample], thresholds=threshold_b, labels=labels)
                    for p in validated_b
                ]
            )
        )
        differences[index] = score_a - score_b
    alpha = (1.0 - confidence_level) / 2.0
    return {
        "comparison": "A_minus_B_seed_mean",
        "n_samples": int(targets.shape[0]),
        "num_seeds": int(len(validated_a)),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "confidence_level": float(confidence_level),
        "macro_f1_a": round(observed_a, 6),
        "macro_f1_b": round(observed_b, 6),
        "observed_difference": round(observed_difference, 6),
        "ci_lower": round(float(np.percentile(differences, 100.0 * alpha)), 6),
        "ci_upper": round(float(np.percentile(differences, 100.0 * (1.0 - alpha))), 6),
        "bootstrap_mean": round(float(differences.mean()), 6),
        "bootstrap_std": round(float(differences.std(ddof=0)), 6),
    }


def bootstrap_domain_drop(
    validation_targets,
    validation_probabilities,
    phone_targets,
    phone_probabilities,
    *,
    validation_thresholds=0.5,
    phone_thresholds=0.5,
    n_resamples: int = 2000,
    seed: int = 42,
    confidence_level: float = 0.95,
    labels: tuple[str, ...] = LABELS,
) -> dict:
    """Independent bootstrap CI for validation macro-F1 minus phone macro-F1."""
    validation_targets, validation_probabilities = _validate_arrays(
        validation_targets, validation_probabilities, labels=labels
    )
    phone_targets, phone_probabilities = _validate_arrays(
        phone_targets, phone_probabilities, labels=labels
    )
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must be between 0 and 1")
    validation_threshold_values = _threshold_vector(validation_thresholds, validation_targets.shape[1])
    phone_threshold_values = _threshold_vector(phone_thresholds, phone_targets.shape[1])
    observed_validation = macro_f1_score(
        validation_targets,
        validation_probabilities,
        thresholds=validation_threshold_values,
        labels=labels,
    )
    observed_phone = macro_f1_score(
        phone_targets,
        phone_probabilities,
        thresholds=phone_threshold_values,
        labels=labels,
    )
    observed_drop = observed_validation - observed_phone
    rng = np.random.default_rng(seed)
    drops = np.empty(int(n_resamples), dtype=np.float64)
    for index in range(int(n_resamples)):
        validation_sample = rng.integers(0, validation_targets.shape[0], size=validation_targets.shape[0])
        phone_sample = rng.integers(0, phone_targets.shape[0], size=phone_targets.shape[0])
        validation_score = macro_f1_score(
            validation_targets[validation_sample],
            validation_probabilities[validation_sample],
            thresholds=validation_threshold_values,
            labels=labels,
        )
        phone_score = macro_f1_score(
            phone_targets[phone_sample],
            phone_probabilities[phone_sample],
            thresholds=phone_threshold_values,
            labels=labels,
        )
        drops[index] = validation_score - phone_score
    alpha = (1.0 - confidence_level) / 2.0
    return {
        "comparison": "validation_minus_phone",
        "validation_samples": int(validation_targets.shape[0]),
        "phone_samples": int(phone_targets.shape[0]),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "confidence_level": float(confidence_level),
        "validation_macro_f1": round(observed_validation, 6),
        "phone_macro_f1": round(observed_phone, 6),
        "observed_drop": round(observed_drop, 6),
        "ci_lower": round(float(np.percentile(drops, 100.0 * alpha)), 6),
        "ci_upper": round(float(np.percentile(drops, 100.0 * (1.0 - alpha))), 6),
        "bootstrap_mean": round(float(drops.mean()), 6),
        "bootstrap_std": round(float(drops.std(ddof=0)), 6),
    }
