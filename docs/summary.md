# Parking Occupancy Detection — project summary

## The one-sentence version
Take a still camera image of a parking lot with each spot's quadrilateral already annotated, crop every spot to 64×64, describe each crop with hand-made image features (edges, texture, colour, shape, blobs), and let a classical classifier decide **empty vs occupied** — then count the free spots. No deep learning, no per-spot sensors.

---

## What "E" and "R" mean

- **E = Experiment** (the model/feature setup being tested): **E1–E6**.
- **R = Run** (the train/test split being tested on): **R1–R5**.

So the results table is a grid: each row is an experiment, each column is a run, and each cell is the **F1 score of the occupied class**. E.g. "E4 on R1 = 0.8529" = the all-feature SVM trained on `pucpr` and tested on `ufpr04` scored 0.8529 F1.

---

## The data

**PKLot** (Almeida et al., 2015, CC BY 4.0) via the `Voxel51/PKLot` Hugging Face mirror, loaded with FiftyOne.

- Full dataset: 12,416 images, ~719k spot labels, 3 camera views (`pucpr`, `ufpr04`, `ufpr05`), sunny/cloudy/rainy, daytime only.
- On disk here: 4,197 images, 322,080 labels, 320,960 usable polygons.
- Balanced selection: **500 images/lot**, 45% sunny / 35% cloudy / 20% rainy, round-robin over dates so no lot is represented by a few days only.
- Frames used for the crop table: **450 per lot** (frames with <25 trainable spots skipped), **1,350 frames** total.
- Dropped, not guessed: **25,201 `unknown` labels** and **1,120 `ufpr04` spots with empty polygons**.

**Final crop table: 75,534 crops** — 53,030 empty (70.2%), 22,504 occupied (29.8%).
Per lot: `pucpr` 44,979 (76.3% empty), `ufpr04` 12,583 (53.1% empty), `ufpr05` 17,972 (66.9% empty).

The class mix is the real one, not balanced — so **accuracy alone is misleading**. An always-empty predictor already gets 76.3% on `pucpr`, 53.1% on `ufpr04`, 66.9% on `ufpr05`. That is why the headline metric is **F1 on the occupied class**, always read against those baselines.

---

## The pipeline / flow (and why each step is there)

```
image + spot polygons
  → enhance (CLAHE)
  → crop each spot (perspective warp to 64×64)
  → segment inside crop (Canny + morphology + connected components)
  → features (341 values)
  → classifier (threshold baseline → SVM / Random Forest)
  → label per spot → green/red overlay + free-spot count
```

| Stage | What happens | Why this choice |
|---|---|---|
| 1. Acquisition | Fetch/import with FiftyOne; balanced sample by lot, weather, date | Avoid one-lot/one-day model; data not committed |
| 2. Enhancement | **CLAHE** in LAB, on the **L channel only** (`clipLimit=2.0`, `8×8` tiles), applied **after** cropping | CLAHE works tile-by-tile and preserves local edges better than global equalisation; L-only avoids shifting colour (HSV features). After-crop prevents neighbours' light leaking in. *Spoiler: E5 later shows it doesn't actually help here.* |
| 3. ROI extraction | Normalise polygon winding (`order_points` — ~12% of quads are clockwise), perspective-warp the exact annotated quad to **64×64**, no margin, stretch | Spots are rotated quads; plain slicing includes neighbouring cars; a mirrored winding gives a flipped crop; 64×64 gives fixed-length feature vectors. Bays aren't square, so the warp stretches on purpose |
| 4. Segmentation | Inside the crop: gray → Gaussian 5×5 blur → **Canny (50,150)** → **morphological closing 3×3** → connected components → **blob area ratio** (largest region / area) | Gives one cue: "are the edges organised into one car-shaped object?" Closing fills small gaps without inflating the outline; largest component used because total edge area is already covered by edge density. Region-growing/Otsu were skipped (slow/tuning-heavy/little gain) |
| 5. Features | **341-value vector**: edge density (1), gray mean/std (2), LBP histogram (10), HSV stats (3), **HOG (324)**, blob area ratio (1) | Edge density = structure; gray/std = uniformity; LBP = texture; HSV = colour variation; HOG = shape/orientation; blob = compact object. No feature uses label/lot/weather/date (no leakage); scaling learned on train only |
| 6. Classification | E1 threshold on edge density; main model = `StandardScaler` + **RBF SVM** (`class_weight="balanced"`), tuned C/gamma by `GroupKFold` by **date**, on a balanced ≤15,000-row training sample; E6 = **Random Forest**; E5 = same SVM without CLAHE | Threshold = floor/baseline; RBF SVM handles non-linear boundary; grouped CV prevents same-day leakage; balanced sample keeps SVM fast and handles imbalance. Random Forest as a cheaper interpretable alternative; CLAHE ablation tests whether enhancement earns its place |
| 7. Evaluation | Accuracy, precision, recall, **F1 (occupied)**, confusion matrix, per-lot/per-weather breakdowns, and **free-space count MAE** per image | F1 on occupied class punishes the costly error (calling an occupied spot free); count MAE matches the actual product use ("Free: X / Total") |
| 8. Demo | Run saved R1 SVM on full frames, draw **green = empty / red = occupied** polygons + "Free: X / Total" | Shows the classifier on whole images — not a spot detector: polygons still come from annotations |
| 9. Error analysis | Review wrong crops, group by cause | Explain where and why it fails |

**Notebook order reflects dependency:** `01_load_and_check` → `02_build_crops` → `03_features_baseline` → `04_svm_and_cross_lot` → `05_error_analysis` → `06_demo_overlay`.

---

## The runs (R1–R5) — why cross-lot matters

Splits are **by lot or by whole day, never randomly by row** — consecutive frames are near-identical, so a random split leaks data and fakes accuracy.

| Run | Train | Test | Test rows | Note |
|---|---|---|---:|---|
| **R1** | `pucpr` | `ufpr04` | 12,583 | cross-lot |
| **R2** | `pucpr` | `ufpr05` | 17,972 | cross-lot |
| **R3** | `ufpr04` | `pucpr` | 44,979 | cross-lot |
| **R4** | `ufpr05` | `pucpr` | 44,979 | cross-lot |
| **R5** | `pucpr` early days (first 70%) | `pucpr` later days (last 30%) | 13,594 | in-lot, by whole days |

- **R1–R4 are the honest headline**: train on one lot, test on another (different camera, markings, lighting).
- **R5 is the in-lot check**: same lot, later days. Its test days are also emptier (84.6% empty vs 72.8% in training), so read its accuracy against that baseline.

---

## The experiments (E1–E6)

| ID | Features | Classifier | CLAHE | Ran on | Purpose |
|---|---|---|---|---|---|
| **E1** | Edge density only | Single threshold | Yes | R1–R5 | Floor / sanity baseline |
| **E2** | LBP only | SVM | Yes | R1 only | Does texture alone carry signal? |
| **E3** | HOG only | SVM | Yes | R1 only | Does shape alone carry signal? |
| **E4** | All 341 | **RBF SVM** | Yes | R1–R5 | **Main model** |
| **E5** | All 341 | RBF SVM | **No** | R1–R4 | Paired CLAHE ablation |
| **E6** | All 341 | **Random Forest** | Yes | R1–R5 | Alternative model + feature importance |

E2/E3 are R1-only probes; E5 stays R1–R4; R5 covers E1/E4/E6 only. Empty cells mean "not measured", not hidden.

---

## The results (occupied-class F1)

| ID | R1 | R2 | R3 | R4 | R5 | R1–R4 mean |
|---|---:|---:|---:|---:|---:|---:|
| E1 edge threshold | 0.6633 | 0.5878 | 0.4516 | 0.5335 | 0.5316 | 0.5590 |
| E2 LBP SVM | 0.7210 | | | | | — |
| E3 HOG SVM | 0.7881 | | | | | — |
| **E4 all-feature SVM** | **0.8529** | **0.7568** | **0.5832** | **0.9398** | **0.9983** | **0.7832** |
| E5 no-CLAHE SVM | 0.8671 | 0.8507 | 0.6395 | 0.9356 | — | 0.8232 |
| E6 Random Forest | 0.7855 | 0.9201 | 0.6090 | 0.8112 | 0.9962 | 0.7814 |

### Is it good or bad? Honest reading

**Good:**
- E4 beats the threshold baseline on **every run** (by +0.13 to +0.41 F1).
- R4 is very strong (0.9398 F1, only 2.74 spots wrong per image).
- R1 is solid (0.8529).
- **R5 in-lot is near-perfect** (E4 0.9983, E6 0.9962, count error 0.04 spots) — proves the representation/classifier are strong.
- On R1, tuned RBF SVM (0.8529) beats default RBF (0.8170) and Linear SVC (0.8481); LBP-only 0.721 and HOG-only 0.788 show feature families are complementary.

**Bad / limitations (the honest part):**
- **Cross-lot transfer is uneven and is the real difficulty.** R3 is the worst at 0.5832 F1; its accuracy (0.6682) is actually **below the 76.3% always-empty baseline** for `pucpr`. E4 gets there by being recall-heavy (14,718 false positives, only 206 false negatives).
- R2 is mediocre (0.7568), R1 good, R4 excellent — so performance depends heavily on the source→target lot direction.
- **CLAHE doesn't help**: E5's no-CLAHE beats CLAHE on R1–R3, mean **+0.0400 F1** (only slightly worse on R4) and improves count error on R1–R3. So CLAHE stays a documented preprocessing choice, not a claimed win.
- **Random Forest is mixed, not better**: mean −0.0017 vs E4; wins R2/R3, loses R1/R4. Its grouped-CV is ~0.99 while cross-lot is 0.61–0.92 — showing in-lot validation can't predict transfer.
- **E1 baseline is weak**: high recall, very low precision — it over-predicts "occupied".
- **Accuracy is a trap** under class imbalance; always read F1 + count error, compare accuracy against the majority-class baseline.

### Count error (mean absolute free-space count error per image)

| Run | E4 / CLAHE ref | E5 no-CLAHE | E6 RF |
|---|---:|---:|---:|
| R1 | 4.12 | 3.76 | 6.94 |
| R2 | 8.38 | 4.60 | 2.18 |
| R3 | 32.28 | 24.71 | 27.34 |
| R4 | 2.74 | 2.85 | 10.42 |
| R5 | 0.04 | — | 0.10 |

R4 is nearly solved; R3 is hard (24–32 spots wrong per image); R5 collapses to 0.04. Count-error rank doesn't always match F1 rank (E6 has best R2 count error but worst R4).

### Error analysis (24 manually reviewed wrong crops, 32 model/run error rows)

| Cause | Crops | Pattern |
|---|---:|---|
| Objects/vegetation occluding the spot | 9 | mostly false positives (rails, kerbs, painted lines, grass read as car) |
| Car partly inside / neighbour's car | 7 | all false negatives (clipped car has too few edges) |
| Shadows / strong sunlight | 7 | mixed (5 FN, 2 FP) |
| Rain / wet reflection | 1 | false positive |

Small purposive sample — a qualitative map of failures, not population error rates. The costliest real-world failure is the **partial/neighbouring car false negative** (occupied shown as free).

### Demo

Notebook 06 on three full frames, one per lot:
- `pucpr` → Free 32 / 100
- `ufpr04` → Free 19 / 28
- `ufpr05` → Free 27 / 40

The saved model is the R1 artifact (trained on `pucpr`), so the `pucpr` demo is **in-lot**; `ufpr04`/`ufpr05` are cross-lot single frames. The demo is an overlay on annotated polygons, **not** a parking-space detector. The `pucpr` frame marks 68/100 occupied vs a 23.7% lot-average — the balanced class weights bias toward "occupied".

---

## Limitations & future work

- Classical pipeline only; **CNN/YOLO is future work** — no code, no results, no accuracy claims.
- Needs annotated spot polygons (doesn't find spaces itself).
- Daytime, 3 fixed camera views only; different height/markings/night untested.
- Deployment on a new lot needs a labelled sample from that lot.
- R5 0.9983 is not a deployment result — it's a same-lot upper bound.
- CLAHE not justified; RF not superior; error review small.
- **Future work:** more lots/days, shadow/wet handling, per-lot calibration, and a CNN/YOLO comparison scored with the same `report()` so it sits beside E1–E6.

---

## What was used (stack)

Python 3.11 in `.venv` · OpenCV (CLAHE, warp, Canny, morphology, HSV) · NumPy · scikit-image (LBP, HOG) · scikit-learn (SVM, RF, GroupKFold, GridSearchCV, metrics) · matplotlib · pandas · FiftyOne + Hugging Face mirror · joblib. Everything measured traces to `results/tables/` and `results/figures/`; the full write-up is `report/report.md`.

---

# Metrics, CLAHE, and the final results — in detail

## 1. Start here: the confusion matrix

Every per-spot metric is built from four counts. "Occupied" is the **positive** class throughout.

| | Predicted empty | Predicted occupied |
|---|---:|---:|
| **Actually empty** | TN (true negative) | FP (false positive — false alarm) |
| **Actually occupied** | FN (false negative — missed car) | TP (true positive) |

Real example, **E4 on R1** (`pucpr → ufpr04`, 12,583 test spots):

| | Pred empty | Pred occupied |
|---|---:|---:|
| Actually empty | **4,893** | **1,790** |
| Actually occupied | **182** | **5,718** |

Everything below is just arithmetic on those four numbers.

---

## 2. The metrics — what each one does and why we used it

### Accuracy
**Formula:** `(TP + TN) / total`
**Plain meaning:** fraction of all spots classified correctly.
**R1 E4:** `(4,893 + 5,718) / 12,583 = 0.8433` → 84.3%.

**Why we used it:** it's the intuitive "percent right", and it's reported for completeness.
**Why it's NOT the headline:** with class imbalance it lies. `pucpr` is 76.3% empty, so a model that says "empty" to everything scores 76.3% accuracy while being useless. We therefore always compare accuracy against the **majority-class baseline** (always-empty): 76.3% `pucpr`, 53.1% `ufpr04`, 66.9% `ufpr05`.

### Precision (occupied)
**Formula:** `TP / (TP + FP)`
**Plain meaning:** of all spots we *called* occupied, how many really were. It measures **false alarms**.
**R1 E4:** `5,718 / (5,718 + 1,790) = 0.7616` → 76.2%. So ~24% of "occupied" calls were wrong (empty spots flagged as cars).

**Why we used it:** a low precision means the system keeps crying "occupied" at empty bays — annoying and erodes trust.

### Recall (occupied)
**Formula:** `TP / (TP + FN)`
**Plain meaning:** of all *actually occupied* spots, how many we caught. It measures **missed cars**.
**R1 E4:** `5,718 / (5,718 + 182) = 0.9692` → 96.9%. Only ~3% of real cars were missed.

**Why we used it:** this is the costly error. A missed car = an occupied spot reported **free**, which sends a driver to a taken space. For a guidance system, recall is the safety-critical number.

### F1 (occupied) — the headline
**Formula:** `2 × (precision × recall) / (precision + recall)` (harmonic mean)
**Plain meaning:** one number that balances false alarms and missed cars. It can't be gamed by predicting one class.
**R1 E4:** `2 × (0.7616 × 0.9692) / (0.7616 + 0.9692) = 0.8529`.

**Why it's the headline:** it punishes both failure modes and is not inflated by the empty majority the way accuracy is. Every results table in the project is **occupied-class F1** for exactly this reason.

### Majority-class baseline
**Formula:** accuracy of always predicting "empty".
**Why we used it:** it's the "do nothing" score. If accuracy doesn't beat it, accuracy is meaningless. E.g. **R3 E4 accuracy is 0.6682, below `pucpr`'s 0.763 baseline** — the model is worse than "always empty" on raw accuracy, even though its F1 (0.5832) shows it does find cars.

### Free-space count MAE — the product metric
**Formula:** for each image, `|predicted free − true free|`, then average over images.
**Plain meaning:** "on average, how many spots off is the free-space count?"
**R1 E4:** **4.12** spots wrong per image. R4: **2.74**. R3: **32.28**. R5: **0.04**.

**Why we used it:** this is what the user actually sees ("Free: 32 / 100"). A per-spot F1 can look fine while the count is off by 30 — and an off-by-30 count is what breaks the product. It's the metric a deployment would have to fix first.

### Summary of the metric logic
- **F1** = the honest model-quality number (main claim).
- **Accuracy** = reported but only meaningful against the majority baseline.
- **Precision/recall** = explain *how* the model fails (false alarms vs missed cars).
- **Count MAE** = the real-world usefulness number.

---

## 3. What CLAHE is (and why it's in the pipeline)

**CLAHE = Contrast Limited Adaptive Histogram Equalization.**

**Histogram equalization, the basic idea:** an image's pixel intensities are spread out to use the full brightness range, boosting contrast. On a normal photo it looks better. On a parking crop it's bad: the crop is dominated by one flat region (asphalt or a car roof), so *global* equalization stretches everything around that one region and **washes out local detail** — painted lines, wheel edges, shadows.

**Adaptive:** instead of one histogram for the whole image, CLAHE splits it into small **tiles (8×8 here)** and equalizes each tile locally. Local contrast survives, so painted lines and car outlines stay visible.

**Contrast limited:** equalizing a nearly uniform tile (pure asphalt) would amplify noise. `clipLimit=2.0` caps the histogram peak before equalizing, so noise in flat areas isn't blown up.

**Why on the L channel only:** the image is converted to **LAB** colour space (L = lightness, a/b = colour), CLAHE is applied to **L only**, then converted back. This improves lighting contrast without shifting colour, which matters because the HSV colour features must stay meaningful.

**Where it runs:** after the perspective crop (so a neighbouring spot's light can't leak into the crop), in `src/preprocess.py`, deterministically.

**Why we tested it (E5):** it's a plausible preprocessing win, so we ran a paired ablation — same SVM config, same training rows, CLAHE vs its raw twin. **Result: no-CLAHE won** by +0.0400 mean F1 across R1–R4 (better on R1–R3, slightly worse on R4) and improved count error on R1–R3. So CLAHE stays a documented preprocessing choice, **not a demonstrated improvement** on this subset. That's an honest negative result, not a failure — the project reports it plainly.

---

## 4. The final results, explained

Cells are **occupied-class F1**; empty cells were not measured.

| ID | R1 | R2 | R3 | R4 | R5 |
|---|---:|---:|---:|---:|---:|
| E1 edge threshold | 0.6633 | 0.5878 | 0.4516 | 0.5335 | 0.5316 |
| E2 LBP SVM | 0.7210 | | | | |
| E3 HOG SVM | 0.7881 | | | | |
| **E4 all-feature SVM** | **0.8529** | **0.7568** | **0.5832** | **0.9398** | **0.9983** |
| E5 no-CLAHE SVM | 0.8671 | 0.8507 | 0.6395 | 0.9356 | — |
| E6 Random Forest | 0.7855 | 0.9201 | 0.6090 | 0.8112 | 0.9962 |

Remember what each run is: **R1** `pucpr→ufpr04`, **R2** `pucpr→ufpr05`, **R3** `ufpr04→pucpr`, **R4** `ufpr05→pucpr` (all cross-lot), **R5** `pucpr` early days → later days (in-lot).

### Row by row

**E1 — the one-threshold baseline.** 0.6633 / 0.5878 / 0.4516 / 0.5335. It picks a single edge-density cut on the training lot and applies it blindly. High recall, low precision: it labels too many empty spots as occupied. It's the floor every other model must beat — and E4 beats it on **every run**.

**E2 (LBP, 0.7210) and E3 (HOG, 0.7881) on R1.** Texture alone and shape alone both beat E1's 0.6633 on R1. Combining everything (E4, 0.8529) adds **+0.0648** over HOG alone — so the feature families are complementary. (R1-only probes, so this is an R1 claim, not cross-lot.)

**E4 — the main model (all features + tuned RBF SVM).**
- **R1 0.8529** — solid.
- **R2 0.7568** — mediocre; `pucpr→ufpr05` is a harder transfer.
- **R3 0.5832** — the worst. `ufpr04→pucpr`, and `pucpr` is 76.3% empty, so the model over-predicts occupied: **14,718 false positives vs only 206 false negatives**. Its accuracy (0.6682) is even below the always-empty baseline (0.763) — a textbook example of why accuracy is a trap.
- **R4 0.9398** — excellent; `ufpr05→pucpr` transfers almost cleanly (only 2.74 spots wrong per image).
- **R5 0.9983** — near-perfect, same lot later days.

**E5 — no CLAHE.** 0.8671 / 0.8507 / 0.6395 / 0.9356, mean **0.8232** vs E4's 0.7832. Removing CLAHE **helps on R1–R3**, hurts slightly on R4. Net **+0.0400**. Conclusion: CLAHE isn't earning its place here.

**E6 — Random Forest.** 0.7855 / 0.9201 / 0.6090 / 0.8112, mean 0.7814 vs E4's 0.7832 → **−0.0017**, essentially tied. It wins R2 and R3, loses R1 and R4. Also telling: its in-lot grouped-CV is ~0.99 while cross-lot is 0.61–0.92 — **in-lot validation cannot predict cross-lot transfer**.

### The two big takeaways

1. **Cross-lot transfer is the real difficulty, not model capacity.** E4 and E6 jump from R1–R4 means (~0.78) to **~0.998 on R5** — roughly **+0.215 F1** just by testing on the same lot/camera they trained on. The representation is strong; the loss comes from changing lot, camera, markings, lighting.

2. **The best single number is not "the result".** R4's 0.94 and R5's 0.998 are real but flattering; R3's 0.583 is the honest worst case. That's why the report leads with the **spread** and with the count error, not one headline score.

### Count error, in plain terms

| Run | E4 / CLAHE ref | E5 no-CLAHE | E6 RF |
|---|---:|---:|---:|
| R1 | 4.12 | 3.76 | 6.94 |
| R2 | 8.38 | 4.60 | 2.18 |
| R3 | 32.28 | 24.71 | 27.34 |
| R4 | 2.74 | 2.85 | 10.42 |
| R5 | 0.04 | — | 0.10 |

R4: ~2.7 spots off per image (basically solved). R3: 24–32 off (bad). R5: 0.04 off (same-lot, near-perfect). Notice the model with the best F1 on a run doesn't always have the best count error — E6 has the best R2 count error but the worst R4 — which is exactly why both metrics are reported.

### Is the final result good or bad?

**Good:** for a classical, CPU-only, explainable pipeline, E4 clearly beats the baseline everywhere (+0.13 to +0.41 F1), reaches 0.94 on R4, and hits ~1.0 in-lot. The features and classifier work.

**Bad / caveat:** it is **not deployable on a new lot without a labelled sample from that lot**. R3 (0.583) is below the do-nothing accuracy baseline, and the cross-lot spread (0.58–0.94) is large. CLAHE doesn't help, and Random Forest is only a tie. So the honest verdict is: **strong classical baseline with a well-understood transfer limitation** — and the next gains would come from more lots/days, shadow/wet handling, per-lot calibration, and (future work) a CNN/YOLO comparison scored under the same protocol.
