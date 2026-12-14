# Flow: how the pieces connect

One sentence: **crop every marked parking space out of every image, describe each crop with hand-made image features, train a classifier on some lots, test on other lots, and show the predictions back on the full image.**

Everything below is the path a single image takes.

```
                 ┌──────────────────────────────┐
                 │ data/huggingface/hub/...     │  4,197 images
                 │ data/data_N/*.jpg            │  322k spot polygons
                 │ samples.json (labels)        │  normalised 0-1
                 └──────────────┬───────────────┘
                                │  src/data.py    data.load()
                                ▼
                 ┌──────────────────────────────┐
                 │ FiftyOne dataset "PKLot"     │  sample.filepath
                 │ source / weather / date      │  sample.parking_spaces
                 └──────────────┬───────────────┘
                                │  notebooks/02   src/preprocess.py  enhance()
                                │                 src/crops.py       crop_spot()
                                ▼
                 ┌──────────────────────────────┐
                 │ data/crops/  *.png  (64x64)  │  one file per spot
                 │ data/crops.csv               │  + label, lot, day, weather
                 └──────────────┬───────────────┘
                                │  src/features.py   edge density, LBP, HSV, HOG, blob
                                ▼
                 ┌──────────────────────────────┐
                 │ feature matrix X, labels y   │  322k rows (or the slice you use)
                 └──────────────┬───────────────┘
                                │  src/models.py   threshold baseline, SVM, RF
                                │  src/data.py     get_split() R1-R5
                                ▼
                 ┌──────────────────────────────┐
                 │ trained model + predictions  │  results/models/
                 └──────────────┬───────────────┘
                                │  src/evaluate.py  accuracy, F1, confusion, count error
                                ▼
                 ┌──────────────────────────────┐
                 │ results/tables/*.csv         │  experiment table E1-E6 x R1-R5
                 │ results/figures/*.png        │  confusion matrices, error crops
                 └──────────────┬───────────────┘
                                │  src/demo.py  draw_predictions()
                                ▼
                 ┌──────────────────────────────┐
                 │ demo: full image, coloured   │  green = free, red = occupied
                 │ spots + "N free" count       │  + average count error
                 └──────────────┬───────────────┘
                                ▼
                        report/ + README results table
```

## Stages, owners and status

| # | Stage | Code | Notebook | Output | Status |
|---|---|---|---|---|---|
| 1 | Fetch + import | `src/data.py` | — | `data/huggingface/`, dataset `PKLot` | done |
| 2 | Enhance | `src/preprocess.py` | 02 | in-memory image | done |
| 3 | Crop spots | `src/crops.py` | 02 | `data/crops/*.png` | done (A3 order + warp) |
| 4 | Crop table | `src/crops.py` `build_crops()` | 02 | `data/crops.csv`, `data/crops_no_clahe.csv` | done (A5: 75,534 crops per set) |
| 5 | Split definition | `src/data.py` `get_split()` | 04 | train/test frames per run | done (A7: by lot and by day) |
| 6 | Features | `src/features.py` | 03 | `X` matrix, `data/features.npz` | done (B1–B3: 341 values, cached matrix) |
| 7 | Baseline + models | `src/models.py` | 03, 04 | fitted model, `results/models/svm.joblib` | done (B4–B6, B9) |
| 8 | Metrics | `src/evaluate.py` | 04, 05 | tables, confusion matrix | done (A8: metrics, breakdown, count error) |
| 9 | Demo overlay | `src/demo.py` | 06 | annotated image | done (A9/B9: overlay + free-space count) |
| 10 | External CNN test | `src/cnn.py` | 07 | `results/tables/cnn_cross_lot.csv` | done (A10: optional, not an E-row) |

Stubs are real files with final function names and `raise NotImplementedError`, so the interfaces are settled before the implementations are.

## Data contracts between the two halves

These are the only things the two work streams need to agree on. Details in [`WORK_SPLIT.md`](../WORK_SPLIT.md).

**`data/crops.csv`** — one row per parking space, written by notebook 02, read by everything after:

| Column | Type | Example |
|---|---|---|
| `crop_path` | string | `data/crops/pucpr_2012-10-29_16_03_23_s82.png` |
| `lot` | string | `pucpr` |
| `date` | date | `2012-10-29` |
| `weather` | string | `sunny` |
| `label` | int | `1` = occupied, `0` = not occupied (`unknown` rows are dropped) |
| `image_id` | string | source image filename, used to group splits |
| `spot_id` | int | the polygon's `space_id` |

`image_id` is what makes a leak-free split possible: split **by image or by day**, never by row, because crops from one image are near-duplicates.

The A5 table is 450 frames per lot (45/35/20 sunny/cloudy/rainy, round-robin over days, frames with fewer than 25 trainable spots skipped), **75,534 rows**: 53,030 empty, 22,504 occupied, 0 `unknown`. E5 compares against an unenhanced copy in `data/crops_no_clahe.csv` + `data/crops_no_clahe/`; it is built from the same frame list and order, so the two tables differ only in `crop_path`.

The frozen hand-off record — exact counts, SHA-256 fingerprints, a pandas-only confirmation snippet and rebuild instructions — is in [`HANDOFF.md`](HANDOFF.md).

**Crops** — `src/crops.py`:

- `order_points(pts)` returns the polygon's corners as TL, TR, BR, BL. The source mix windings (39,026 of 320,960 quads are clockwise), so the order is normalised by angle around the centroid; warping one un-reordered mirrors the crop.
- `crop_spot(img, pts, size=64)` perspective-warps exactly the annotated quad into a 64×64 BGR crop (`INTER_LINEAR`, no margin). A bay is not square, so the warp stretches it on purpose.
- CLAHE is not applied here: `preprocess.enhance()` runs before saving, which is what lets E5 rebuild the same crops without it. A5 writes the unenhanced copy to `CROPS_NO_CLAHE_DIR` / `CROPS_NO_CLAHE_CSV` from the identical frame list.
- 1,120 `ufpr04` spots have an empty polygon. They cannot be cropped and are dropped, never relabelled as empty.
- `build_crops(samples, per_image=None, apply_enhance=True, overwrite=True)` does the whole table: crops, optionally enhances, writes the PNGs and the CSV, drops and counts `unknown`, and returns the rows. `per_image` caps spots per frame for the A4 sample; A5 calls it with no cap. `apply_enhance=False` plus a different output dir is the E5 set.
- `data.select_frames(ds, per_lot=450, min_spots=25)` is the A5 selection: same weather quota and day round-robin as the fetch, but over dataset samples, skipping frames with too few trainable spots.

**Feature matrix** — `X: (n_crops, n_features) float32`, one row per `crops.csv` row, same order. `y: (n_crops,) int8` with `1 = occupied`.

**Splits** — `get_split(df, train_lots, test_lots)` returns `(train_df, test_df)` for R1–R4; `get_split(df, lot="pucpr", train_fraction=0.7)` sorts that lot's dates and trains on the first 70% of *whole days* for R5. Never a row-level random split. `data.RUNS` holds the five presets and `get_run(df, "R3")` dispatches to them. Both forms raise if an image would appear on both sides, and the split sizes are recorded in `results/tables/split_summary.csv`.

**Model artefacts** — `results/models/<experiment>_<run>_<model>.pkl`, e.g. `E4_R1_svm.pkl`, so a row of the results table traces back to a file. The CNN saves weights as `results/models/cnn_<run>.pt`; `.pt` is gitignored like the joblib files.

## Experiments and runs

| | |
|---|---|
| Runs | R1–R4 cross-lot, R5 in-lot by day |
| Experiments | E1 threshold, E2 LBP, E3 HOG, E4 all features, E5 no CLAHE, E6 Random Forest; the CNN is an external test, not an E-row |
| Reported | F1 per experiment × run, plus accuracy/precision/recall, confusion matrices, per-lot and per-weather breakdowns |
| Headline | average absolute error of the free-space count per image |

Each cell of the results table should be reproducible from a stored model file plus a stored prediction table — if a number in the report cannot be traced that way, it does not go in the report.

## Order of work

The dependency chain is strictly left to right: nothing downstream can start before the crop table exists, and the crop table needs cropping plus enhancement. That is why `01 → 02 → 03 → 04 → 05 → 06` is the notebook order and not a stylistic choice. Notebook 07 branches off after 04 and reuses the same crops and splits, which is what makes the CNN a fair comparison rather than a separate project.
