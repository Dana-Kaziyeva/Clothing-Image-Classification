"""DeepFashion2 category mapping to our five clothing labels."""

from __future__ import annotations

from .common import LABELS

CATEGORY_TO_LABEL = {
    "short sleeve top": "upper_clothing",
    "long sleeve top": "upper_clothing",
    "short sleeve outwear": "outerwear",
    "long sleeve outwear": "outerwear",
    "trousers": "trousers",
    "skirt": "skirt",
    "short sleeve dress": "dress",
    "long sleeve dress": "dress",
    "vest dress": "dress",
    "sling dress": "dress",
}

# Excluded from the five training labels and tracked as out-of-taxonomy "others".
OTHER_CATEGORIES = ("shorts", "vest", "sling")


def normalize_category(name: str) -> str:
    return " ".join(str(name).strip().lower().split())


def map_categories(categories) -> tuple[tuple[int, ...], tuple[str, ...], tuple[str, ...]]:
    """Return (five-label vector, mapped labels, other categories) for category names."""
    mapped: set[str] = set()
    others: set[str] = set()
    for raw_category in categories:
        category = normalize_category(raw_category)
        if category in CATEGORY_TO_LABEL:
            mapped.add(CATEGORY_TO_LABEL[category])
        elif category in OTHER_CATEGORIES:
            others.add(category)
        else:
            raise ValueError(f"Unknown DeepFashion2 category: {raw_category!r}")

    vector = tuple(1 if label in mapped else 0 for label in LABELS)
    return vector, tuple(sorted(mapped)), tuple(sorted(others))
