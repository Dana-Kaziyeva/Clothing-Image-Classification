# Public data checks report (Phase 3)

Public dataset: DeepFashion2 pilot. Images stay in Kaggle storage; this repository stores code, manifests, statistics and the executed preparation notebook.

## Source

| Field | Value |
|---|---|
| Source id | `deepfashion2_kaggle` |
| Kaggle dataset | `thusharanair/deepfashion2-original-with-dataframes` version 2 |
| Original source | `https://github.com/switchablenorms/DeepFashion2` |
| License / terms | Other (specified in description); original DeepFashion2 terms apply |
| Frames used | Labelled `train.csv` and `validation.csv` DataFrames plus raw JSON annotations |
| Excluded from use | Unlabelled DeepFashion2 `test.csv` / test images |

## Preparation counts

| Metric | Value |
|---|---:|
| Instance rows | 364,676 |
| Images after aggregation | 224,114 |
| Images with no mapped label | 12,619 |
| Images with at least one other category | 54,968 |
| Eligible images for pilot | 211,495 |

### Original category mapping and instance rows

| Category | Mapped label | Status | Instance rows |
|---|---|---|---:|
| long sleeve dress | dress | mapped | 9,384 |
| long sleeve outwear | outerwear | mapped | 15,468 |
| long sleeve top | upper_clothing | mapped | 42,030 |
| short sleeve dress | dress | mapped | 20,338 |
| short sleeve outwear | outerwear | mapped | 685 |
| short sleeve top | upper_clothing | mapped | 84,201 |
| shorts | others | excluded_as_other | 40,783 |
| skirt | skirt | mapped | 37,357 |
| sling | others | excluded_as_other | 2,307 |
| sling dress | dress | mapped | 7,641 |
| trousers | trousers | mapped | 64,973 |
| vest | others | excluded_as_other | 18,208 |
| vest dress | dress | mapped | 21,301 |

Images containing only excluded categories are dropped. Mixed images keep their mapped labels and set `other_present=1` with excluded category names in `other_categories`.

## Pilot selection

| Setting | Value |
|---|---:|
| Requested size | 5,000 |
| Selected images | 5,000 |
| Seed | 42 |
| Minimum positives per label | 50 |
| Images with other categories | 998 |
| Images with `pair_id` | 5,000 |
| Groups | 4,309 |

Pilot label positives: `dress` 1,405, `trousers` 1,478, `skirt` 914, `outerwear` 336, `upper_clothing` 2,946.

## Grouped split

Split seed `42`, ratios train 0.70 / validation 0.15 / holdout 0.15. Groups come from raw JSON `pair_id` and `source`, keeping item photo shoots in one split.

| Split | Images | Groups | Other-category images | 1 label | 2 labels | 3 labels |
|---|---:|---:|---:|---:|---:|---:|
| train | 3,500 | 3,015 | 684 | 2,093 | 1,386 | 21 |
| validation | 750 | 647 | 163 | 449 | 293 | 8 |
| holdout | 750 | 647 | 151 | 416 | 326 | 8 |

### Positives and prevalence

| Label | Pilot | Train | Validation | Holdout |
|---|---:|---:|---:|---:|---:|
| dress | 1,405 | 1,010 (28.86%) | 203 (27.07%) | 192 (25.60%) |
| trousers | 1,478 | 1,037 (29.63%) | 211 (28.13%) | 230 (30.67%) |
| skirt | 914 | 604 (17.26%) | 142 (18.93%) | 168 (22.40%) |
| outerwear | 336 | 239 (6.83%) | 49 (6.53%) | 48 (6.40%) |
| upper_clothing | 2,946 | 2,038 (58.23%) | 454 (60.53%) | 454 (60.53%) |

### Leakage checks

| Check | Result |
|---|---:|
| Groups in multiple splits | 0 |
| Duplicate image ids | 0 |
| All splits non-empty | true |

## Notes for modelling

- `outerwear` is the rarest label: 239 train, 49 validation and 48 holdout positives; imbalance vs `upper_clothing` is about 8.8:1. Report per-class F1 and tune thresholds on validation.
- 998 pilot images include excluded categories; mixed images are kept with `other_present=1`.
- Pilot images have 1–3 labels per image; our mall test set has 1–5 labels per image and a different class balance, which is part of the domain shift.
- Our own test set is frozen at `test-set-v1.0` and is not used for pilot selection, thresholds or tuning.

## Outputs

- Manifest: `data/public/manifests/deepfashion2_pilot_manifest.csv` (5,000 rows, 20 columns)
- Split statistics: `data/public/manifests/deepfashion2_split_stats.json`
- Category statistics: `data/public/manifests/deepfashion2_category_stats.csv`
- Source record: `data/sources.csv`
- Pipeline: `src/data/deepfashion2_prepare.py` (run on Kaggle: `python -m src.data.deepfashion2_prepare`)
- Executed notebook: `notebooks/02_deepfashion2_prepare.ipynb`
