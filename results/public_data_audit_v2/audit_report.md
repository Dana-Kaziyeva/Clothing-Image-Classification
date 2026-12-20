# DeepFashion2 pilot audit report

## Manifest checks

- Rows: 4985
- Duplicate image ids: 0
- Groups in multiple splits: 0
- Images without labels: 0
- Manifest consistency issues: 0
- Split counts: {"holdout": 749, "train": 3488, "validation": 748}
- Images with other categories: 992

## Image file checks

- Images checked: 4985
- Readable: 4985
- Errors: 0
- Warnings: 0
- Formats: {"JPEG": 4985}
- Modes: {"RGB": 4985}

## Duplicate checks

- Exact duplicate groups: 0 (cross-split: 0)
- Near-duplicate candidate pairs: 7 (cross-split: 4)
- Pairs compared: 12422620
- Thresholds: {"phash_max": 8, "ahash_max": 6, "dhash_max": 6}

### Closest cross-split pairs

| Image A | Split A | Image B | Split B | pHash | aHash | dHash | Exact | Labels A | Labels B |
|---|---|---|---|---:|---:|---:|---|---|---|
| validation/007761.jpg | train | train/093368.jpg | holdout | 8 | 9 | 17 | False | dress | skirt |
| train/090463.jpg | train | train/147536.jpg | holdout | 8 | 24 | 23 | False | dress | trousers;upper_clothing |
| train/135580.jpg | validation | train/056087.jpg | holdout | 8 | 24 | 33 | False | upper_clothing | upper_clothing |
| train/002892.jpg | train | train/023177.jpg | holdout | 10 | 4 | 17 | False | dress | trousers;outerwear;upper_clothing |
| train/045900.jpg | train | train/111188.jpg | holdout | 10 | 5 | 27 | False | dress | upper_clothing |
| train/153527.jpg | train | train/124322.jpg | holdout | 10 | 9 | 20 | False | skirt;upper_clothing | trousers;upper_clothing |
| train/062345.jpg | train | train/015070.jpg | validation | 10 | 9 | 29 | False | outerwear | dress |
| validation/023390.jpg | train | train/134645.jpg | holdout | 10 | 13 | 21 | False | trousers;outerwear | trousers;upper_clothing |
| train/135640.jpg | train | train/056087.jpg | holdout | 10 | 17 | 21 | False | upper_clothing | upper_clothing |
| validation/023138.jpg | train | train/064653.jpg | validation | 10 | 19 | 20 | False | skirt | trousers;upper_clothing |
| train/109798.jpg | train | train/066591.jpg | validation | 10 | 21 | 19 | False | dress;upper_clothing | trousers;upper_clothing |
| train/025787.jpg | train | train/093924.jpg | validation | 10 | 21 | 28 | False | upper_clothing | trousers;upper_clothing |
| train/164588.jpg | train | train/144584.jpg | holdout | 10 | 23 | 28 | False | trousers;upper_clothing | skirt;upper_clothing |
| train/106483.jpg | train | train/093924.jpg | validation | 10 | 24 | 31 | False | upper_clothing | trousers;upper_clothing |
| train/148167.jpg | train | train/164116.jpg | holdout | 10 | 26 | 22 | False | upper_clothing | upper_clothing |
| train/047603.jpg | validation | train/042521.jpg | holdout | 10 | 27 | 23 | False | skirt;outerwear;upper_clothing | upper_clothing |
| train/071973.jpg | train | train/056087.jpg | holdout | 10 | 29 | 24 | False | dress | upper_clothing |
| train/013774.jpg | train | train/090106.jpg | holdout | 10 | 30 | 32 | False | trousers;upper_clothing | trousers;skirt;upper_clothing |
| train/157920.jpg | train | train/138313.jpg | holdout | 10 | 34 | 32 | False | upper_clothing | dress |
| train/033420.jpg | train | train/143166.jpg | holdout | 10 | 35 | 20 | False | dress | trousers;upper_clothing |

## Label combinations (top 15)

| Labels | Images |
|---|---:|
| dress | 1172 |
| upper_clothing | 1140 |
| trousers;upper_clothing | 991 |
| skirt;upper_clothing | 626 |
| trousers | 257 |
| skirt | 218 |
| dress;upper_clothing | 139 |
| outerwear | 137 |
| trousers;outerwear | 116 |
| dress;trousers | 55 |
| trousers;skirt;upper_clothing | 31 |
| dress;outerwear | 28 |
| skirt;outerwear | 23 |
| outerwear;upper_clothing | 17 |
| trousers;outerwear;upper_clothing | 15 |

## Files

- `audit_summary.json`
- `manifest_issues.csv`
- `image_issues.csv`
- `exact_duplicates.csv`
- `near_duplicate_candidates.csv`
- `closest_cross_split_pairs.csv`
- `contact_sheets/`

Visual inspection: open the contact sheets in `contact_sheets/` and check whether labels match the visible garments.
