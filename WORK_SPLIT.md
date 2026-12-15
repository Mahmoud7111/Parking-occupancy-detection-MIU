# Work Split — 2 Developers

Companion to [`README.md`](README.md). This file is the operational plan: who owns what, the code contracts between the halves, the task-by-task schedule, sync points, and the rules that keep two people from colliding in the same repo. Step-by-step setup docs are in [`docs/`](docs/README.md); rules for AI assistants are in [`AGENTS.md`](AGENTS.md).

**Method:** classical image processing + SVM; a deep-learning comparison (small CNN or YOLO) is future work, not part of this submission.
**Dataset:** PKLot via Hugging Face / FiftyOne — a balanced subset (500 images per lot) by default, see README step 6.
**Dates:** 3 Dec → 18 Dec (submit on the 18th; 19 Dec is a buffer).
**Status:** tracked in the `Status` column of the two task tables. A task becomes `done` only when the "Done when" column is verifiably true, and the status is updated in the same change that finishes it.

---

## 1. Who owns what

The pipeline has two halves with one clean handoff: **the crop table** (`data/crops.csv` + `data/crops/`).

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
| Future work | A CNN/YOLO comparison on the same data and splits (deferred; see README Future work) | Supports with feature/error discussion |
| Report sections | Dataset, acquisition, enhancement, ROI extraction, evaluation protocol, demo | Segmentation, morphology, features, classification, results, error analysis |

**One owner per file and per notebook.** The other dev reads and reviews it but doesn't edit it without asking. This is what prevents Git merge conflicts, especially in notebooks.

---

## 2. The four contracts

Agree on these four things on day 1 and don't change them without telling each other. If both sides keep to these signatures, the two halves plug together on integration day with no rewrites.

**1. The crop table** — `data/crops.csv`, one row per spot crop:

| crop_path | lot | date | weather | label | image_id | spot_id |
|---|---|---|---|---|---|---|
| | | | | | | |

- `label`: 1 = occupied, 0 = not occupied. `unknown` spots are already removed.
- `lot`: `pucpr`, `ufpr04`, `ufpr05`.
- Crops are 64x64 BGR PNG files, already enhanced with CLAHE.
- A second, **non-CLAHE** crop set is needed for experiment E5 (see B7).

**2. The feature function** — Dev B writes it, Dev A uses it in the demo:

```python
def features(crop_bgr) -> np.ndarray   # 1D vector, same length for every crop
```

Expected length: 340 values, or 341 with the blob area ratio.

**3. The split function** — Dev A writes it, Dev B uses it:

```python
def get_split(df, train_lots, test_lots) -> (train_df, test_df)       # R1-R4, by lot
def get_split(df, *, lot, train_fraction=0.7) -> (train_df, test_df)  # R5, by day
```

Presets: `data.RUNS` maps `R1`–`R5` to those arguments, and `data.get_run(df, name)` returns the pair. No image may appear on both sides; the function checks this and raises.

**4. The evaluation function** — Dev A writes it, Dev B uses it:

```python
def report(y_true, y_pred, name, *, df=None) -> dict
# core metrics + confusion figure; df adds by-lot/by-weather scores and the
# per-image free-spot count error. name becomes a filename, so pass it
# through evaluate.slug("R1 RBF SVC (tuned)") first.
```

**5. The model file** — Dev B writes it, Dev A's demo reads it:

```python
from src.models import save_model      # defaults to results/models/svm.joblib
from src.demo import load_model        # same default; raises if missing
```

The saved artifact must provide `predict(X)` for an `(n, 341)` float matrix.
The demo checks `n_features_in_` and `classes_` before using it.

---

## 3. How to not block each other

Dev B can't compute features on crops that don't exist yet. To avoid waiting:

- **Day 1–2:** Dev A produces a **small sample table** (~300 crops from one lot) as soon as the crop function works, before full sampling is done (task A4). Dev B builds and tests features on that sample.
- Dev B can also test the feature code on any 64x64 image in the meantime.
- Dev A uses a dummy predictor (always "occupied") to test the evaluation code and the demo before the real model exists.

---

## 4. Dev A — Data and Evaluation: task details

| ID | Task | Dates | Depends on | Done when | Status |
|---|---|---|---|---|---|
| A1 | Environment (venv), repo, folder structure, `config.py` | 3 Dec | none | Both devs can `python -c "import cv2, skimage, sklearn, fiftyone"`; skeleton committed and pushed | done |
| A2 | Load sample with FiftyOne, check lots and weather, draw polygons on one image | 3–4 Dec | A1 | `check.jpg` shows green/red polygons on the right spots; lot and weather counts printed | done |
| A3 | `crop_spot` + `order_points`, view 20 random crops, verify corner order | 4–5 Dec | A2 | 20 crops look upright, not mirrored or twisted; labels match the crop contents | done |
| A4 | **Hand-off 1:** small sample table (~300 crops, one lot) to Dev B | **5 Dec** | A3 | Dev B has `crops.csv` + `crops/` for the sample | done |
| A5 | Full sampling (~400–500 images per lot, spread over days and weather), CLAHE, save all crops, build `crops.csv`, class balance and weather tables | 5–7 Dec | A3 | All 3 lots present; no `unknown`; balance tables saved in `results/tables/` | done |
| A6 | **Hand-off 2:** full `crops.csv` and crops folder to Dev B | **7 Dec** | A5 | Dev B confirms row count and lot distribution | done |
| A7 | `get_split` for R1–R5 (cross-lot and by-day) | 7–8 Dec | A5 | No image appears in both train and test of any run; a unit check proves it | done |
| A8 | `evaluate.py`: metrics, confusion matrix, per-lot and per-weather breakdown, free-spot count error | 8–10 Dec | A7 | `report()` returns the metric dict and saves the figure; tested with the dummy predictor | done |
| A9 | Full-image demo: predict per spot, green/red polygons, "Free: X / Total" | 10–12 Dec | A8 + model from B | 2–3 demo images produced with the real model | done |
| A10 | **Checkpoint review (13 Dec)**; the CNN/YOLO comparison is deferred to future work and no extension code is written | 13 Dec | checkpoint passed | Checkpoint passed; the comparison is documented under Future work in README | future work |
| A11 | Report sections for the A half | 12–16 Dec | | Sections reviewed by Dev B | reviewed and merged into `report/report.md` |

**Notes**

- For E5, save a **second crop set without CLAHE**. Dev B asks for it by 9 Dec — have it ready before B7 starts.
- A9 is the first place both halves meet; integrate with a dummy first, then swap in B's model on 11 Dec.

---

## 5. Dev B — Features and Models: task details

| ID | Task | Dates | Depends on | Done when | Status |
|---|---|---|---|---|---|
| B0 | Study the topics in section 6 while waiting for crops | 3–5 Dec | none | Can explain Canny, morphology, LBP, HOG, and the SVM kernel parameters | done |
| B1 | Features on sample crops: edge density (Canny + closing), intensity stats, LBP, HSV | 5–6 Dec | A4 | `features()` runs on the sample; vector length is constant | done |
| B2 | Edge-based segmentation: connected components, blob area ratio | 6–7 Dec | A4 | `blob_ratio` separates obvious empty/occupied cases visually | done |
| B3 | HOG, the full `features()` function, batch function that builds the feature matrix | 7–8 Dec | A6 | Feature matrix shape is `(n_crops, 340/341)`; one row per crop, no NaNs | done |
| B4 | Threshold baseline (E1): pick threshold on train, test on R1 | 8–9 Dec | B3, A7 | E1 F1 recorded; threshold never tuned on test | done |
| B5 | LBP-only, HOG-only, all-features SVM (E2–E4), scaling and class weights | 9–10 Dec | B3, A7 | E2–E4 rows filled for at least R1 | done |
| B6 | Grouped tuning (GroupKFold by date), cross-lot runs R1–R4 | 10–12 Dec | B5, A8 | Best `C`/`gamma` recorded; E4 results for R1–R4 complete | done |
| B7 | CLAHE ablation (E5) and Random Forest with feature importance (E6) | 11–12 Dec | B6 | E5 uses A's non-CLAHE crops; E6 row plus an importance plot | done — E5/E6 measured on R1–R4; tables and figures saved in `results/` |
| B8 | Error analysis: 10–15 wrong crops, group by cause, per-weather results | 12–14 Dec | B6 | Failure grid saved; causes grouped into the four categories | done |
| B9 | Save the final model for the demo (`joblib`) | **11 Dec** | B6 | Dev A can load the model and run the demo | done |
| B10 | Report sections for the B half | 12–16 Dec | | Sections reviewed by Dev A | draft merged into `report/report.md`; Dev A review pending |

**Notes**

- If the RBF SVM is too slow, train on a 15–20k balanced subsample or switch to `LinearSVC`, and say which you used.
- B9 is a hard deadline: the demo (A9) depends on it.
- Keep one row per experiment in `results/tables/` so the final table is assembly, not re-running.

---

## 6. What each dev studies first

Both devs should understand the whole pipeline at a basic level, because either can be asked about any part during the presentation.

**Dev A**

1. Images as NumPy arrays, BGR vs RGB
2. Perspective transform (`getPerspectiveTransform`, `warpPerspective`)
3. Histogram equalization and CLAHE
4. Train/validation/test splits and data leakage
5. Metrics: precision, recall, F1, the confusion matrix

**Dev B**

1. Gaussian blur and convolution
2. Canny and morphological operations (closing, dilation)
3. Connected components
4. LBP and HOG: what each one measures
5. SVM (RBF kernel, `C`, `gamma`), feature scaling, GroupKFold, class imbalance

**Cross-teaching:** after each hand-off, spend 15 minutes explaining your part to the other dev. You are both graded on the same project.

---

## 7. Report and presentation ownership

| Section | Owner |
|---|---|
| 1. Problem and dataset | Dev A |
| 2. Image acquisition and sampling | Dev A |
| 3. Enhancement (CLAHE) | Dev A |
| 4. Region of interest: spot extraction | Dev A |
| 5. Segmentation and morphology | Dev B |
| 6. Features | Dev B |
| 7. Classification (baseline, SVM) | Dev B |
| 8. Evaluation protocol | Dev A |
| 9. Results table and discussion | Both |
| 10. Error analysis | Dev B |
| 11. Demo | Dev A |
| 12. Future work: deep-learning comparison (not implemented) | Dev A |
| 13. Limitations and conclusion | Both |

Slides: each dev presents the sections they wrote and prepares one question about the other's part.

---

## 8. Sync points and milestones

- **Daily (10 min):** what's done, what's blocking, what's next.
- **5 Dec:** sample crops handed to Dev B (A4).
- **7 Dec:** full crop table handed to Dev B (A6).
- **11 Dec:** first working model handed to Dev A for the demo (B9).
- **13 Dec checkpoint (both):** are the A results and the demo working? If yes, move to report polish; the CNN/YOLO comparison is future work.
- **15 Dec:** code freeze. After this, only bug fixes and report work.
- **18 Dec:** submit. 19 Dec is a buffer, not a work day.

---

## 9. Git workflow

- One repo, both devs push to it.
- `main` always runs. Each dev works on a branch (`dev-a`, `dev-b`) and merges into `main` when a task is finished and tested.
- Commit after each finished task, with a clear message ("Add crop_spot with corner ordering").
- Only edit files you own. If you need a change in the other dev's file, ask for it or open an issue in the repo.
- Don't commit data, crops, models, or `.venv` (they are in `.gitignore`). Share crops by re-running the notebooks or through a shared drive link.
- Keep outputs cleared from notebooks before committing, to avoid huge diffs.
- Integrate early: run A's evaluation code on B's model the moment B9 lands (11 Dec), not on the last day.

---

## 10. Risks and cut order

| Risk | Plan |
|---|---|
| Dev B is blocked waiting for crops | Use the small sample (A4) and the 5 Dec hand-off |
| Polygons or corner order are wrong, so every crop is bad | Dev A verifies visually on 20 crops before the hand-off. This is the most important check |
| Data leakage in the split | Dev A defines splits by lot and by day only; Dev B never makes its own random split |
| SVM is too slow | Train on a 15–20k balanced subsample, or use `LinearSVC` |
| One dev falls behind | The other takes over the lowest-priority tasks (E6, HOG) |
| Integration fails on the last days | Keep the four contracts in section 2 and integrate early, on 11 Dec |

**If time runs short, cut in this order:** Random Forest (E6) → HOG → Otsu comparison. Never cut the cross-lot evaluation, the baseline, or the demo.

---

## 11. Definition of done

- [ ] `crops.csv` and crops built, with class balance and weather tables reported
- [ ] Features, baseline and SVM working, with the experiment table E1–E6 filled in for R1–R4
- [ ] Evaluation includes F1, the confusion matrix, per-weather results, and the count error
- [ ] Error analysis with 10–15 failure examples
- [ ] Demo: at least 2 images with colored spots and a free-spot count, plus one failure case
- [ ] README with setup steps and the run order
- [ ] Report and slides finished and reviewed by both devs
