# DeepFashion2 pilot audit report

## Manifest checks

- Rows: 5000
- Duplicate image ids: 0
- Groups in multiple splits: 0
- Images without labels: 0
- Manifest consistency issues: 0
- Split counts: {"holdout": 750, "train": 3500, "validation": 750}
- Images with other categories: 998

## Image file checks

- Images checked: 5000
- Readable: 5000
- Errors: 0
- Warnings: 0
- Formats: {"JPEG": 5000}
- Modes: {"RGB": 5000}

## Duplicate checks

- Exact duplicate groups: 0 (cross-split: 0)
- Near-duplicate candidate pairs: 17 (cross-split: 7)
- Pairs compared: 12497500
- Thresholds: {"phash_max": 8, "ahash_max": 6, "dhash_max": 6}

### Closest cross-split pairs

| Image A | Split A | Image B | Split B | pHash | aHash | dHash | Exact | Labels A | Labels B |
|---|---|---|---|---:|---:|---:|---|---|---|
| train/101104.jpg | train | train/103833.jpg | validation | 0 | 0 | 0 | False | upper_clothing | upper_clothing |
| validation/016122.jpg | train | train/047603.jpg | validation | 0 | 0 | 1 | False | skirt;upper_clothing | skirt;outerwear |
| train/013530.jpg | train | train/013534.jpg | holdout | 0 | 0 | 2 | False | trousers;upper_clothing | trousers;upper_clothing |
| validation/007761.jpg | train | train/093368.jpg | holdout | 8 | 9 | 17 | False | dress | skirt |
| train/090463.jpg | train | train/147536.jpg | holdout | 8 | 24 | 23 | False | dress | trousers;upper_clothing |
| train/135580.jpg | validation | train/056087.jpg | holdout | 8 | 24 | 33 | False | upper_clothing | upper_clothing |
| train/002892.jpg | train | train/023177.jpg | holdout | 10 | 4 | 17 | False | dress | trousers;outerwear;upper_clothing |
| train/045900.jpg | train | train/111188.jpg | holdout | 10 | 5 | 27 | False | dress | upper_clothing |
| train/153527.jpg | train | train/124322.jpg | holdout | 10 | 9 | 20 | False | skirt;upper_clothing | trousers;upper_clothing |
| train/062345.jpg | train | train/015070.jpg | validation | 10 | 9 | 29 | False | outerwear | dress |
| train/135640.jpg | train | train/056087.jpg | holdout | 10 | 17 | 21 | False | upper_clothing | upper_clothing |
| validation/023138.jpg | train | train/064653.jpg | validation | 10 | 19 | 20 | False | skirt | trousers;upper_clothing |
| train/109798.jpg | train | train/066591.jpg | validation | 10 | 21 | 19 | False | dress;upper_clothing | trousers;upper_clothing |
| train/025787.jpg | train | train/093924.jpg | validation | 10 | 21 | 28 | False | upper_clothing | trousers;upper_clothing |
| train/164588.jpg | train | train/144584.jpg | holdout | 10 | 23 | 28 | False | trousers;upper_clothing | skirt;upper_clothing |
| train/106483.jpg | train | train/093924.jpg | validation | 10 | 24 | 31 | False | upper_clothing | trousers;upper_clothing |
| train/148167.jpg | train | train/164116.jpg | holdout | 10 | 26 | 22 | False | upper_clothing | upper_clothing |
| train/071973.jpg | train | train/056087.jpg | holdout | 10 | 29 | 24 | False | dress | upper_clothing |
| train/013774.jpg | train | train/090106.jpg | holdout | 10 | 30 | 32 | False | trousers;upper_clothing | trousers;skirt;upper_clothing |
| train/157920.jpg | train | train/138313.jpg | holdout | 10 | 34 | 32 | False | upper_clothing | dress |

## Label combinations (top 15)

| Labels | Images |
|---|---:|
| dress | 1177 |
| upper_clothing | 1151 |
| trousers;upper_clothing | 995 |
| skirt;upper_clothing | 624 |
| trousers | 260 |
| skirt | 218 |
| outerwear | 152 |
| dress;upper_clothing | 141 |
| trousers;outerwear | 125 |
| dress;trousers | 57 |
| trousers;skirt;upper_clothing | 31 |
| skirt;outerwear | 29 |
| dress;outerwear | 25 |
| trousers;skirt | 5 |
| dress;skirt | 3 |

## Files

- `audit_summary.json`
- `manifest_issues.csv`
- `image_issues.csv`
- `exact_duplicates.csv`
- `near_duplicate_candidates.csv`
- `closest_cross_split_pairs.csv`
- `contact_sheets/`

Visual inspection: open the contact sheets in `contact_sheets/` and check whether labels match the visible garments.
