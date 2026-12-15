# Parking Occupancy Detection

Classical image-processing pipeline that decides, from a single still image of a parking lot, which spots are **empty** and which are **occupied**, then counts the free ones. No deep learning, no per-spot sensors — one camera and OpenCV.

> Image Processing course project, built by two developers. The full division of work is in [`WORK_SPLIT.md`](WORK_SPLIT.md).

![CI](https://github.com/omar-abass/Parking-occupancy-detection/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-image%20processing-green)
![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Overview

Parking Guidance and Information (PGI) systems help drivers find free spots. Sensor-based solutions need hardware and regular maintenance for every single spot. Computer vision is cheaper: one camera monitors a whole lot.

This project takes the classical route, from first principles:

- An **empty spot** is mostly flat asphalt: few edges, uniform texture, low color variation.
- A **car** adds many edges (body lines, windows, wheels), repeating texture, and color.

The pipeline turns those differences into numbers (features), and a simple classifier draws the line between the two classes.

## Pipeline

```
Full image + spot polygons
  -> enhance (CLAHE)
  -> crop each spot (perspective warp, 64x64)
  -> segmentation inside the crop (Canny + morphology + connected components)
  -> features (edge density, intensity stats, LBP, HSV, HOG, blob ratio)
  -> classifier (threshold baseline, then SVM)
  -> label per spot -> colored overlay + free-spot count
```

| Step | What it does | Course topic |
|---|---|---|
| Acquisition | Load image and spot polygons, scale normalized coordinates by the real image size, drop `unknown` spots | Image acquisition |
| Enhancement | CLAHE on the L channel (LAB), Gaussian blur | Image enhancement |
| Spot extraction | Perspective warp of each rotated spot into a fixed 64x64 crop | Region of interest |
| Segmentation | Canny edges, morphological closing, connected components, blob area ratio | Segmentation, morphology |
| Features | Edge density, intensity stats, LBP histogram, HSV stats, HOG | Representation and description |
| Classification | Threshold baseline on edge density, RBF SVM tuned with GroupKFold | Object recognition |
| Output | Green polygons on empty spots, red on occupied, "Free: X / Total" | |

## Dataset

**PKLot** (Almeida et al., 2015, *Expert Systems with Applications*), licensed CC BY 4.0.

- 12,416 images from 3 parking lots: PUCPR, UFPR04, UFPR05
- Sunny, cloudy and rainy conditions, daytime only
- About 695,900 labeled spots, each with a polygon and an occupied / not occupied label

This project uses a subset (about 400–500 images per lot, spread across days and weather types), loaded from Hugging Face through FiftyOne (`Voxel51/PKLot`). Data is not stored in the repo.

## Evaluation protocol

Splits are made **by lot or by day, never randomly by image**. Consecutive frames are almost identical, so a random split leaks data and gives fake accuracy.

| Run | Train | Test |
|---|---|---|
| R1 | PUCPR | UFPR04 |
| R2 | PUCPR | UFPR05 |
| R3 | UFPR04 | PUCPR |
| R4 | UFPR05 | PUCPR |
| R5 (in-lot) | Early days of `pucpr` (first 70% of dates) | Later days of `pucpr` |

R1–R4 are cross-lot tests and give the most honest numbers. R5 is easier, so expect higher accuracy — report both and explain the gap. R5 keeps whole days together and never splits a day across the boundary. The presets live in `data.RUNS`; `data.get_run(df, "R3")` calls the matching split. R5's later test days are also emptier than its training days (84.6% vs 72.8% empty), so compare its accuracy with the majority-class baseline rather than reading it alone.

**Metrics:** accuracy, precision, recall, F1, confusion matrix, per-lot and per-weather breakdowns, and the average absolute error of the free-spot count per image.

**Error analysis:** save 10–15 wrong crops and group them by cause:

- Shadows or strong sunlight
- A car only partly inside the spot, or a neighbor's car overlapping it
- Trees or objects partly covering the spot
- Rain or wet asphalt reflections

## Experiments

| ID | Features | Classifier | CLAHE |
|---|---|---|---|
| E1 | Edge density | Threshold | Yes |
| E2 | LBP | SVM | Yes |
| E3 | HOG | SVM | Yes |
| E4 | All features | SVM | Yes |
| E5 | All features | SVM | No |
| E6 | All features | Random Forest | Yes |

Run each on R1–R4 and report one table: rows are experiments, columns are runs, cells are F1.

## Results

Cells are F1 scores for the occupied class. Empty cells were not measured. E1–E6 are measured; E2/E3 were run on R1 only, and R5 was measured for E1/E4/E6. The E5 row is the **no-CLAHE** condition paired with E4's fixed SVM configuration; the CLAHE reference column of the ablation reproduces E4 exactly. Every value below comes from a CSV in `results/tables/`: E1 `metrics_*`, E2/E3 `r1_feature_sets.csv`, E4 `svm_cross_lot.csv`, E5 `e5_clahe_ablation.csv`, E6 `e6_random_forest_cross_lot.csv`, R5 `r5_in_lot.csv`.

| ID | R1 | R2 | R3 | R4 | R5 |
|---|---|---|---|---|---|
| E1 | 0.6633 | 0.5878 | 0.4516 | 0.5335 | 0.5316 |
| E2 | 0.7210 | | | | |
| E3 | 0.7881 | | | | |
| E4 | 0.8529 | 0.7568 | 0.5832 | 0.9398 | 0.9983 |
| E5 | 0.8671 | 0.8507 | 0.6395 | 0.9356 | |
| E6 | 0.7855 | 0.9201 | 0.6090 | 0.8112 | 0.9962 |

The clean in-lot result is the one to read against the cross-lot ones. Testing on later days of the **same** lot lifts E4 from a 0.7832 R1–R4 mean to **0.9983** and E6 from 0.7814 to **0.9962**, so most of the cross-lot loss is transfer, not model capacity. E1 barely moves (0.5590 → 0.5316), and its R5 accuracy (0.7350) is below the 84.6% always-empty baseline for those test days.

Two measured findings are worth stating plainly. Removing CLAHE improved mean occupied-class F1 by **+0.0400** across R1–R4 (better on R1–R3, slightly worse on R4), so CLAHE is not helping the cross-lot SVM on this subset. Random Forest was mixed against the E4 SVM: mean F1 change **−0.0017** (better on R2/R3, worse on R1/R4), with `hsv_value_std` (mean importance 0.1012) and `gray_std` (0.0743) as its most-used features. E5/E6 methods, output paths and full measured results are documented in [`docs/07-model-experiments.md`](docs/07-model-experiments.md).

### Deep learning (future work)

A deep-learning comparison (a small CNN or YOLO on the same 64×64 crops and R1–R4 splits) is **not** part of this submission, so it has no row in the results table and no code in `src/`. It is listed under [Future work](#future-work).

## Project structure

```
Parking-occupancy-detection/
├── README.md
├── WORK_SPLIT.md
├── AGENTS.md               rules for AI assistants working in this repo
├── requirements.txt
├── requirements-dev.txt    pytest, ruff, nbformat — not the ML stack
├── pyproject.toml          ruff and pytest configuration
├── .gitignore
├── .github/workflows/      CI: lint, tests, dependency resolution
├── data/                   not tracked by Git
│   ├── crops/              spot images saved as PNG (CLAHE)
│   ├── crops.csv           one row per spot: crop_path, lot, date, weather, label, image_id, spot_id
│   ├── crops_no_clahe/     the same crops without CLAHE, for E5
│   ├── crops_no_clahe.csv  same rows and order as crops.csv, different crop_path
│   ├── pklot_subset.json   manifest: which images were fetched and why
│   └── huggingface/        PKLot mirror (labels + images), by the fetch script
├── notebooks/
│   ├── 01_load_and_check.ipynb
│   ├── 02_build_crops.ipynb
│   ├── 03_features_baseline.ipynb
│   ├── 04_svm_and_cross_lot.ipynb
│   ├── 05_error_analysis.ipynb
│   └── 06_demo_overlay.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py           constants: seed, crop size, paths
│   ├── data.py             download subset, build the FiftyOne dataset
│   ├── preprocess.py       CLAHE enhancement
│   ├── crops.py            order_points, crop_spot, build_crops
│   ├── features.py         edge density, LBP, HSV, HOG, blob ratio
│   ├── models.py           threshold baseline, SVM training
│   ├── evaluate.py         metrics, confusion matrix, count error
│   └── demo.py             draw results on the full image
├── scripts/
│   └── fetch_pklot.py      one-time dataset fetch into data/
├── tests/                  pytest suite, runs without the dataset
├── results/
│   ├── figures/
│   ├── tables/
│   └── models/             saved models (not tracked by Git)
├── docs/                   step-by-step documentation, indexed in docs/README.md
│   ├── README.md           index + what is done vs still a stub
│   ├── FLOW.md             how the pipeline connects end to end
│   ├── 01-environment.md   venv, dependencies, Jupyter kernel
│   ├── 02-project-structure.md  folders, where code belongs, Git policy
│   ├── 03-dataset.md       PKLot, why a subset, what data_N folders are
│   ├── 04-loading-data.md  building and reading the FiftyOne dataset
│   └── 05-notebooks.md     kernel, run order, notebook → src rule
└── report/
    ├── report.md           merged final report, sections 1–13
    ├── A-half.md           Dev A draft: sections 1–4, 8, 11, 12
    └── B-half.md           Dev B draft: sections 5–7, 9, 10, 13
```

**Rule:** notebooks are for exploring and showing results, `src/` is for reusable functions. When a function works in a notebook, move it into `src/` and import it. This keeps notebooks short and the code reusable for the demo.

**Three layers, one direction:** `scripts/` → `src/` → data. A script only parses arguments and calls one `src` function; the notebooks call the same functions. That is why `scripts/fetch_pklot.py` is short and all the dataset logic lives in `src/data.py`.

## Documentation

| If you want to understand… | Read |
|---|---|
| the whole pipeline end to end, and the data contracts between stages | [`docs/FLOW.md`](docs/FLOW.md) |
| what is actually implemented and what is still a stub | [`docs/README.md`](docs/README.md) |
| the environment, dependencies, Jupyter kernel | [`docs/01-environment.md`](docs/01-environment.md) |
| where code goes and what Git tracks | [`docs/02-project-structure.md`](docs/02-project-structure.md) |
| PKLot, the download problem, the subset, the `data_N` folders | [`docs/03-dataset.md`](docs/03-dataset.md) |
| loading the dataset in Python, field names, known traps | [`docs/04-loading-data.md`](docs/04-loading-data.md) |
| notebook order and the notebook → `src/` workflow | [`docs/05-notebooks.md`](docs/05-notebooks.md) |
| who does what, and when | [`WORK_SPLIT.md`](WORK_SPLIT.md) |
| what CI checks, and how to run it locally | [`docs/06-ci.md`](docs/06-ci.md) |
| rules for an AI assistant working here | [`AGENTS.md`](AGENTS.md) |

## Setup

### 0. Prerequisites

- **Python 3.11** from [python.org](https://www.python.org/downloads/) — tick "Add python.exe to PATH"
- **Git**
- At least **4 GB free disk space** for the default subset fetch (about 1.6 GB of media, plus crops). The full mirror needs roughly 11 GB.

### 1. Clone

```bash
git clone https://github.com/omar-abass/Parking-occupancy-detection.git
cd Parking-occupancy-detection
```

### 2. Create the environment (venv)

The project uses a standard-library `venv`, not conda. From the project root:

```bash
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell
# .venv\Scripts\activate.bat      # Windows Command Prompt
# source .venv/bin/activate       # macOS / Linux
python -m pip install -U pip
```

`py -3.11` picks the 3.11 interpreter explicitly — a plain `python` may be a different version on your machine. Without the `py` launcher, use the full path to `python.exe`, or `python3.11` on macOS/Linux.

Every new terminal starts clean, so re-activate the environment before running anything:

```bash
.venv\Scripts\activate            # Windows
deactivate                        # leave it
```

If PowerShell blocks the activation script:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

or use Command Prompt with `.venv\Scripts\activate.bat`.

### 3. Install dependencies

`requirements.txt`:

```
opencv-python
numpy
scikit-image
scikit-learn
matplotlib
pandas
jupyter
tqdm
joblib
fiftyone
huggingface_hub
```

```bash
pip install -r requirements.txt
```

Check that it works:

```bash
python -c "import cv2, skimage, sklearn, fiftyone; print(cv2.__version__, skimage.__version__, sklearn.__version__)"
```

Three version numbers with no error means the environment is ready.

### 4. Register the Jupyter kernel

Jupyter does not automatically use `.venv`, and a stale `python3` kernel from another install will not have `cv2` or `fiftyone`. Register it once, from the project root with `.venv` active:

```bash
python -m ipykernel install --user --name ip-parking --display-name "Python 3.11 (ip-parking)"
```

The notebooks are already configured to use the `ip-parking` kernel. Re-run this after recreating `.venv`.

### 5. Create the folder skeleton

The files from Git are already there; create any missing folders (Command Prompt, Windows, with `.venv` active):

```
mkdir data\crops notebooks src scripts results\figures results\tables results\models report
type nul > src\__init__.py
```

### 6. Fetch the dataset

Two options. The default is a **balanced subset**: labels plus 500 images per lot, spread over sunny/cloudy/rainy days and over 30+ dates — about 400 MB. Expect 20–40 minutes on Hugging Face's anonymous rate limit, and it resumes if you interrupt it. That is enough for every experiment below.

```bash
python scripts/fetch_pklot.py
```

The whole mirror is 12,416 images (~4.2 GB, ~695k spot labels). Hugging Face throttles anonymous downloads to well under 1 MB/s, so the full set can take hours:

```bash
python scripts/fetch_pklot.py --full
```

Either way, the media lands in `data/huggingface/` (gitignored) plus a manifest of the chosen images in `data/pklot_subset.json`. Re-running is safe: images already present are skipped, so a subset can be topped up later.

Both commands end by printing the dataset size and the per-lot and per-weather breakdown. The first run also initializes FiftyOne's local MongoDB, which can take a minute; if it fails with `DatabaseService failed to bind to port`, just run it again — the database recovers faster the second time.

In Python, `src/data.py` imports whatever is on disk and never downloads at load time:

```python
from src import data
ds = data.load()                 # FiftyOne dataset "PKLot", media already local
len(ds), ds.count_values("source")
```

## Git setup

`.gitignore` is already committed. It excludes `.venv/`, `data/` (except the `crops/` and `results/` placeholders), `results/models/`, trained model files, caches, logs, and editor/OS clutter.

Add everything that is not ignored:

```bash
git add .
git commit -m "Project skeleton"
git push
```

Commit after each notebook works. Push to GitHub — it also gives you a portfolio piece.

## Run order

Run the notebooks in order from the project root, with `.venv` active:

```bash
jupyter notebook
```

Pick the **Python 3.11 (ip-parking)** kernel in each notebook. If it is missing, redo step 4.

| Notebook | Purpose |
|---|---|
| `01_load_and_check` | Load the sample, print lots/weather, draw polygons on one image |
| `02_build_crops` | Select frames, enhance, crop every spot, build `crops.csv` and the E5 copy |
| `03_features_baseline` | Features and the threshold baseline (E1) |
| `04_svm_and_cross_lot` | SVM tuning and cross-lot runs R1–R4 |
| `05_error_analysis` | Wrong predictions grouped by cause |
| `06_demo_overlay` | Full-image demo with colored spots and a free-spot count |

## Configuration

`src/config.py` — use `SEED` everywhere you sample or split, so results are repeatable:

```python
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CROPS_DIR = DATA / "crops"
CROPS_CSV = DATA / "crops.csv"
CROPS_NO_CLAHE_DIR = DATA / "crops_no_clahe"
CROPS_NO_CLAHE_CSV = DATA / "crops_no_clahe.csv"
RESULTS = ROOT / "results"

SEED = 42
CROP_SIZE = 64
```

## First notebook: `01_load_and_check.ipynb`

**Cell 1 — load the local dataset**

```python
import numpy as np
import cv2
import fiftyone as fo
from src import data

ds = data.load()                      # "PKLot": only images already on disk
print(ds)
```

No network here. `data.load()` imports what is in `data/huggingface/`, so it works offline and finishes in seconds.

**Cell 2 — inspect it**

```python
print(ds.count_values("source"))        # which lots did you get?
print(ds.count_values("weather.label"))  # sunny / cloudy / rainy
print(ds.first())                       # CONFIRM the real field names here
```

**Cell 3 — draw the polygons on one image**

```python
s = ds.first()
img = cv2.imread(s.filepath)
h, w = img.shape[:2]
print("image size:", w, h)           # do not assume 1280x720

for poly in s.parking_spaces.polylines:
    pts = np.array([(int(x * w), int(y * h)) for x, y in poly.points[0]])
    color = (0, 0, 255) if poly.occupancy_status == "occupied" else (0, 255, 0)   # BGR
    cv2.polylines(img, [pts], True, color, 2)

cv2.imwrite("check.jpg", img)
```

Draft code from the dataset card: if an attribute name is wrong (e.g. `occupancy_status` or `parking_spaces`), use the real names printed by `ds.first()`.

**Expected in `check.jpg`:** green boxes on empty spots, red on cars, sitting on the spots and not shifted.

**Notes**

- `count_values("source")` should list all three lots (`pucpr`, `ufpr04`, `ufpr05`); the cross-lot test needs all of them. The subset fetch balances lots, weather and dates for exactly this reason.
- Drop spots labeled `unknown` later.
- Polygon coordinates are normalized (0–1): multiply x by the real width and y by the real height.

## Implementation walkthrough

### 1. Enhancement (CLAHE)

The same empty spot looks different in sun, shade and rain. Equalize contrast before cropping: convert to LAB, apply CLAHE to L only, convert back.

```python
def enhance(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
```

Gaussian blur (5x5) on the grayscale crop before edge detection reduces noise.
Ablation to report: same model with and without CLAHE.

### 2. Spot extraction (region of interest)

Spot positions come from the dataset annotations, not from pixel analysis. Spots are rotated rectangles, so a plain slice would include neighboring cars; a perspective warp straightens each spot.

The corners have to be ordered first. PKLot mixes polygon windings (39,026 of the 320,960 usable quads are clockwise), and warping an un-reordered quad mirrors the crop:

```python
def order_points(pts):
    # Sort by angle around the centroid: independent of how the file wound it.
    cx = sum(x for x, _ in pts) / 4
    cy = sum(y for _, y in pts) / 4
    ring = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))

    # Start at the top-left-most corner, then force TL -> TR -> BR -> BL.
    start = min(range(4), key=lambda i: (ring[i][0] + ring[i][1], ring[i][0]))
    ring = ring[start:] + ring[:start]
    (x0, y0), (x1, y1), (x3, y3) = ring[0], ring[1], ring[3]
    if (x1 - x0) * (y3 - y0) - (y1 - y0) * (x3 - x0) < 0:
        ring = [ring[0], ring[3], ring[2], ring[1]]
    return ring

def crop_spot(img, pts, size=64):
    src = np.array(order_points(pts), dtype="float32")
    dst = np.array([[0, 0], [size-1, 0], [size-1, size-1], [0, size-1]], dtype="float32")
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (size, size), flags=cv2.INTER_LINEAR)
```

The real functions in `src/crops.py` also validate the input (exactly 4 points, no duplicates). The quad is warped exactly as annotated, with no margin, and a bay is not square, so the warp stretches it on purpose.

**Check:** draw the polygons on one image first (green empty, red occupied), then view 20 random spots across all three lots with their labels — that is `results/figures/crops_grid.png`, produced by notebook 02. If crops look rotated, mirrored, or cut off, fix the corner order before anything else.

All crops become 64x64 so every feature vector has the same length.

### 3. Segmentation inside each crop

Goal: separate "something sitting on the asphalt" from the asphalt itself.

| Type | How | Use it? |
|---|---|---|
| **Edge-based** (main) | Canny edges, morphological closing, connected components. Largest region is the candidate car body. | Yes, main segmentation. |
| **Threshold-based** (optional) | Otsu threshold on the saturation channel — asphalt has low saturation. | Optional comparison; don't use alone. |
| **Region-based** (growing, watershed, k-means) | Group similar pixels into regions. | Skip: slower, hard to tune on 64x64, little gain. |

The output is a binary mask, giving one extra feature — **blob area ratio** (largest connected region / crop area). Empty spot: tiny or fragmented blob. Car: one large blob.

```python
n, labels, stats, _ = cv2.connectedComponentsWithStats(edges)   # edges = closed Canny map
blob_ratio = stats[1:, cv2.CC_STAT_AREA].max() / edges.size if n > 1 else 0.0
```

### 4. Features

| Feature | What it measures | Details |
|---|---|---|
| **Edge density** | Structure in the spot | Canny (50, 150) on blurred gray, closing (3x3), fraction of edge pixels. Ignore a 6 px border so painted lines and neighbors don't count. |
| **Intensity stats** | Uniformity | Mean and std of gray values. Asphalt has low std. |
| **LBP histogram** | Texture | Uniform LBP, P=8, R=1, 10 bins, normalized. |
| **HSV stats** | Color variation | Saturation mean/std, value std. Asphalt has low saturation. |
| **HOG** (optional) | Shape and edge direction | 9 orientations, 16x16 cells, 2x2 blocks → 324 values on 64x64. |

```python
from skimage.feature import local_binary_pattern, hog

def features(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)

    edges = cv2.Canny(g, 50, 150)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    m = 6
    edge_density = edges[m:-m, m:-m].mean() / 255

    lbp = local_binary_pattern(g, 8, 1, 'uniform')
    lbp_hist = np.histogram(lbp, bins=10, range=(0, 10), density=True)[0]

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hsv_feat = [hsv[..., 1].mean(), hsv[..., 1].std(), hsv[..., 2].std()]

    h = hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    return np.concatenate([[edge_density, g.mean(), g.std()], lbp_hist, hsv_feat, h])
```

Total length: 3 + 10 + 3 + 324 = 340 values per spot, or 341 with the blob area ratio.

Feature sets to compare: (1) edge density only, (2) LBP only, (3) HOG only, (4) everything combined.

### 5. Classification

**Baseline (E1):** pick the edge-density threshold that maximizes F1 on the **training** set, apply it unchanged to test. This shows how far one hand-made number gets you.

**Main model (E4):** `StandardScaler` fit on training data, then `SVC(kernel='rbf', class_weight='balanced')`. Tune `C` in {0.1, 1, 10, 100} and `gamma` in {scale, 0.01, 0.001}. Use **GroupKFold** with the date as the group, so frames from the same day never sit in both training and validation folds.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold, GridSearchCV

pipe = make_pipeline(StandardScaler(), SVC(kernel='rbf', class_weight='balanced'))
grid = {'svc__C': [0.1, 1, 10, 100], 'svc__gamma': ['scale', 0.01, 0.001]}
gs = GridSearchCV(pipe, grid, cv=GroupKFold(5), scoring='f1')
gs.fit(X_train, y_train, groups=days_train)
```

**Speed warning:** an RBF SVM gets slow past 20–30k samples. Train on a balanced subsample of ~15–20k crops, or use `LinearSVC`. Say which you used.

Optional extras, cheap and good for discussion: logistic regression and Random Forest (E6) on the same features, plus Random Forest feature importance.

### 6. Evaluation and demo

Per spot: accuracy, precision, recall, F1, confusion matrix, broken down per lot and per weather. Per image: compare predicted free-spot count with the true count, report the average absolute error. `report()` saves the confusion figure and both tables under `results/figures/` and `results/tables/`.

Demo (`06_demo_overlay`): for a test image, enhance, loop its spots, crop, compute features, predict, draw green (empty) or red (occupied) polygons, write "Free: X / Total" in a corner. Include 2–3 examples in the report plus one failure case.

## Work split for two developers

The pipeline has two halves with one clean handoff: the **crop table**.

```
DEV A: data, crops, enhancement, splits, evaluation, demo  -->  crops.csv + crops/  -->  DEV B: segmentation, features, models, ablations
                                                                                              |
DEV A: evaluation code + demo overlay  <-------------- predictions from DEV B's models <-------
```

| | **Dev A: Data and Evaluation** | **Dev B: Features and Models** |
|---|---|---|
| Owns | Environment, repo, dataset loading, sampling, CLAHE, spot cropping, the crop table, split definitions (R1–R5), evaluation code, the full-image demo | Edge-based segmentation, all features, threshold baseline, SVM tuning, Random Forest, ablations (E1–E6), error analysis |
| Source files | `config.py`, `data.py`, `preprocess.py`, `crops.py`, `evaluate.py`, `demo.py` | `features.py`, `models.py` |
| Notebooks | 01, 02, 06 | 03, 04, 05 |
| Future work | A CNN/YOLO comparison on the same crops and splits (not implemented; see [Future work](#future-work)) | Supports with feature/error discussion |
| Report sections | Dataset, acquisition, enhancement, ROI extraction, evaluation protocol, demo | Segmentation, morphology, features, classification, results, error analysis |

**One owner per file and per notebook.** The other dev reads and reviews it but doesn't edit it without asking — this prevents merge conflicts, especially in notebooks.

### Hand-offs and deadlines

| Date | What changes hands |
|---|---|
| 3 Dec | Environment, repo, folder structure and `config.py` ready (A1), both devs start |
| **5 Dec** | **Hand-off 1:** small sample table of ~300 crops from one lot → Dev B |
| **7 Dec** | **Hand-off 2:** full `crops.csv` + crops folder → Dev B |
| **11 Dec** | First working model (joblib) from Dev B → Dev A's demo |
| **13 Dec** | **Checkpoint:** are the A results and the demo working? If yes, move to report polish; the CNN/YOLO comparison is future work |
| 15 Dec | Code freeze — afterwards only bug fixes and report work |
| 18 Dec | Submit (19 Dec is a buffer, not a work day) |

The delivered snapshot, exact counts, SHA-256 hashes and a one-minute confirmation snippet are in [`docs/HANDOFF.md`](docs/HANDOFF.md).

### Steps in detail

**Dev A — Data and Evaluation**

| ID | Task | Dates | Depends on |
|---|---|---|---|
| A1 | Environment (venv), repo, folder structure, `config.py` | 3 Dec | none |
| A2 | Load sample with FiftyOne, check lots and weather, draw polygons on one image | 3–4 Dec | A1 |
| A3 | `crop_spot` + `order_points`, view 20 random crops, verify corner order | 4–5 Dec | A2 |
| A4 | **Hand-off 1:** small sample table of ~300 crops to Dev B | **5 Dec** | A3 |
| A5 | Full sampling (~400–500 images per lot across days and weather), CLAHE, save all crops, build `crops.csv`, class balance and weather tables | 5–7 Dec | A3 |
| A6 | **Hand-off 2:** full `crops.csv` and crops folder to Dev B | **7 Dec** | A5 |
| A7 | `get_split` for R1–R5 (cross-lot and by-day) | 7–8 Dec | A5 |
| A8 | `evaluate.py`: metrics, confusion matrix, per-lot and per-weather breakdown, free-spot count error | 8–10 Dec | A7 |
| A9 | Full-image demo: predict per spot, green/red polygons, "Free: X / Total" | 10–12 Dec | A8 + a model from Dev B |
| A10 | **Checkpoint review (13 Dec)**; the CNN/YOLO comparison is deferred to future work, so no extension code is written | 13 Dec | checkpoint passed |
| A11 | Report sections for the A half | 12–16 Dec | |

Also: for E5, Dev A saves a **second crop set without CLAHE**. Dev B asks for it by **9 Dec**.

**Dev B — Features and Models**

| ID | Task | Dates | Depends on |
|---|---|---|---|
| B0 | Study the topics below while waiting for crops | 3–5 Dec | none |
| B1 | Features on sample crops: edge density (Canny + closing), intensity stats, LBP, HSV | 5–6 Dec | A4 |
| B2 | Edge-based segmentation: connected components, blob area ratio | 6–7 Dec | A4 |
| B3 | HOG, the full `features()` function, batch function that builds the feature matrix | 7–8 Dec | A6 |
| B4 | Threshold baseline (E1): pick threshold on train, test on R1 | 8–9 Dec | B3, A7 |
| B5 | LBP-only, HOG-only and all-features SVM (E2–E4), scaling and class weights | 9–10 Dec | B3, A7 |
| B6 | Grouped tuning (GroupKFold by date), cross-lot runs R1–R4 | 10–12 Dec | B5, A8 |
| B7 | CLAHE ablation (E5) and Random Forest with feature importance (E6) | 11–12 Dec | B6 |
| B8 | Error analysis: 10–15 wrong crops, group by cause, per-weather results | 12–14 Dec | B6 |
| B9 | Save the final model for the demo (`joblib`) | **11 Dec** | B6 |
| B10 | Report sections for the B half | 12–16 Dec | |

### Not blocking each other

- Dev B can't compute features on crops that don't exist yet. **Day 1–2:** Dev A produces a small sample table (~300 crops from one lot) as soon as cropping works — that is A4.
- Until then, Dev B tests feature code on any 64x64 image.
- Dev A uses a dummy predictor (always "occupied") to build and test evaluation code and the demo before a real model exists.

### Contracts between the two devs

Agree on these on day 1 and don't change them without telling each other — full details and signatures in [`WORK_SPLIT.md`](WORK_SPLIT.md#2-the-four-contracts):

1. **The crop table** `data/crops.csv`: `crop_path | lot | date | weather | label | image_id | spot_id`, where `label` 1 = occupied, 0 = not occupied, `unknown` already removed, crops are 64x64 BGR PNG enhanced with CLAHE. The E5 copy (`data/crops_no_clahe.csv` + `data/crops_no_clahe/`) has the same rows and order, only `crop_path` differs.
2. **`features(crop_bgr) -> np.ndarray`** — 1D vector, same length for every crop (Dev B writes, Dev A uses).
3. **`get_split(df, train_lots, test_lots) -> (train_df, test_df)`** (Dev A writes, Dev B uses).
4. **`report(y_true, y_pred, name, *, df=None) -> dict`** — accuracy, precision, recall, F1 and the confusion matrix figure; pass the aligned test frame as `df` to add per-lot/per-weather scores and the free-spot count error (Dev A writes, Dev B uses).

### What each dev studies first

Both devs should understand the whole pipeline, since either can be asked about any part during the presentation.

- **Dev A:** images as NumPy arrays, BGR vs RGB; perspective transform; histogram equalization and CLAHE; train/val/test splits and leakage; metrics (precision, recall, F1, confusion matrix).
- **Dev B:** Gaussian blur and convolution; Canny and morphology (closing, dilation); connected components; LBP and HOG; SVM (RBF, `C`, `gamma`), scaling, GroupKFold, class imbalance.

After each hand-off, spend 15 minutes explaining your part to the other dev.

### If time runs short

Cut in this order: Random Forest (E6) → HOG → Otsu comparison. Never cut the cross-lot evaluation, the baseline, or the demo.

## Definition of done

- [ ] `crops.csv` and crops built, with class balance and weather tables reported
- [ ] Features, baseline and SVM working, experiment table E1–E6 filled for R1–R4
- [ ] Evaluation includes F1, confusion matrix, per-weather results and count error
- [ ] Error analysis with 10–15 failure examples
- [ ] Demo: at least 2 images with colored spots and a free-spot count, plus one failure case
- [ ] README with setup steps and run order
- [ ] Report and slides finished and reviewed by both devs

## Troubleshooting

| Problem | Try this |
|---|---|
| `pip install fiftyone` fails or the database won't start | Update pip (`python -m pip install -U pip`), reinstall, make sure `.venv` is activated |
| `.venv\Scripts\Activate.ps1` is blocked ("running scripts is disabled") | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.venv\Scripts\activate.bat` from Command Prompt |
| `python` or `pip` is not recognized | Python 3.11 is not on PATH. Reinstall with "Add python.exe to PATH" ticked, or recreate `.venv` using the full path to `python.exe` |
| `load_from_hub` is slow or stalls | The dataset is large. Keep `max_samples` small while testing and check the connection |
| Polygons are shifted or tilted wrong | Multiply by the image's real width and height; don't mix up x and y |
| Only one lot in the sample | `max_samples` took the first rows. Load more and filter with `ds.match(...)` / `ds.take(...)` |
| Colors look swapped | OpenCV uses BGR, not RGB. Red is `(0, 0, 255)` |
| Notebook can't import from `src` | Run Jupyter from the project root and add `import sys; sys.path.append("..")` in the first cell |
| Out of memory | Process images in a loop and save crops to disk; don't keep everything in a list |

## Limitations

- Daytime images only, 3 lots, fixed cameras
- Needs spot positions (polygons) to crop each spot — they are not detected automatically
- Sensitive to strong shadows, wet asphalt reflections, partly visible cars
- Accuracy usually drops on lots the model was not trained on, which is why cross-lot tests are the main numbers

## Future work

- Automatic detection of spot positions
- Better shadow handling
- A deep-learning comparison on the same data and R1–R4 splits: a small CNN on the 64×64 crops or a YOLO detector on the full frames, evaluated with the existing `report()` so it is directly comparable to E1–E6

## Authors

- **Omar Abass**: [@omar-abass](https://github.com/omar-abass)
- **Mahmoud Sayed**: [@Mahmoud7111](https://github.com/Mahmoud7111)

## Acknowledgments

- Almeida, P. R. L., Oliveira, L. S., Britto Jr., A. S., Silva Jr., E. J., Koerich, A. L. (2015). *PKLot: A robust dataset for parking lot classification.* Expert Systems with Applications.

## License

Released under the MIT License.
