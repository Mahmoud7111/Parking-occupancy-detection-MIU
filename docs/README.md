# Docs

Step-by-step record of how this project was set up and how it fits together. `README.md` at the repo root is the short version and the entry point; these files are the detail.

Read in order the first time. Each file is self-contained afterwards.

| # | File | Covers |
|---|---|---|
| — | [`FLOW.md`](FLOW.md) | How the pieces connect end to end: data → crops → features → model → report |
| 1 | [`01-environment.md`](01-environment.md) | Python 3.11, `venv`, dependencies, the `ip-parking` Jupyter kernel |
| 2 | [`02-project-structure.md`](02-project-structure.md) | Folder layout, where code belongs, Git and `.gitignore` policy |
| 3 | [`03-dataset.md`](03-dataset.md) | PKLot, why the full mirror is slow, the subset we use, what the `data_N` folders are |
| 4 | [`04-loading-data.md`](04-loading-data.md) | Building the FiftyOne dataset offline, field names, known traps |
| 5 | [`05-notebooks.md`](05-notebooks.md) | Kernel setup, run order, the notebook → `src/` rule |
| 6 | [`06-ci.md`](06-ci.md) | What CI checks, what it deliberately skips, how to run it locally |
| 7 | [`07-model-experiments.md`](07-model-experiments.md) | E5 paired CLAHE ablation, E6 Random Forest protocol, outputs and measured status |
| — | [`08-website.md`](08-website.md) | Streamlit website plan: sections, Stitch → Streamlit design adaptation, demo options, phases |
| — | [`summary.md`](summary.md) | Whole-project summary: pipeline, E/R meaning, experiments, results, error analysis, limitations |
| — | [`HANDOFF.md`](HANDOFF.md) | What Dev B receives: counts, hashes, load/confirm snippet, caveats |

## Status

What is actually built right now, versus what is a stub waiting for you.

| Stage | Where | Status |
|---|---|---|
| Environment + kernel | `.venv`, kernel `ip-parking` | done, verified |
| Dataset download + import | `src/data.py`, `scripts/fetch_pklot.py` | done, 4,197 images in `PKLot` |
| Load + polygon check (A2) | `notebooks/01`, `results/figures/check.jpg` | done, run and verified |
| Notebook scaffolding | `notebooks/01…06` | done, cells are starting points |
| Spot cropping (A3) | `src/crops.py` | done: `order_points` + `crop_spot`, verified on 20 crops (`results/figures/crops_grid.png`) |
| CLAHE enhancement | `src/preprocess.py` | done: `enhance()` (LAB, CLAHE on L) |
| Hand-off crop table (A4) | `notebooks/02` Part 2a, `src/crops.py` `build_crops()` | done: 300 CLAHE crops from `pucpr` in `data/crops.csv` + `data/crops/` |
| Full crop table (A5) | `notebooks/02` Part 2b, `src/data.py` `select_frames()` | done: 450 frames/lot, 75,534 CLAHE crops, plus the E5 no-CLAHE copy |
| Balance / weather tables | `results/tables/crops_full_*.csv` | done: 3 tables from the full table |
| Hand-off 2 (A6) | `docs/HANDOFF.md`, `results/tables/crops_handoff.csv` | done: 75,534 rows per set, 450 images/lot, hashes and confirmation recorded |
| Split definition (R1–R5) | `src/data.py` `get_split()` / `get_run()` | done: by-lot and by-day, presets in `RUNS`, image-level leak check; sizes in `results/tables/split_summary.csv` |
| Features | `src/features.py` | done: 341 values (edge density, gray stats, 10-bin LBP, HSV stats, 324 HOG, blob area ratio) and `feature_matrix()` with a rebuild-on-change cache |
| Threshold baseline + SVM | `src/models.py` | done: train-only edge-density threshold, grouped-CV tuned RBF SVM, `save_model()` |
| E5 CLAHE ablation + E6 Random Forest (B7) | `src/models.py`, `notebooks/04_svm_and_cross_lot.ipynb` | done: E5 measured on R1–R4 (`e5_clahe_ablation.csv`, no-CLAHE beats CLAHE by +0.0400 mean F1) and E6 measured (`e6_random_forest_cross_lot.csv`, `e6_feature_importance.csv`, mean F1 −0.0017 vs E4) |
| R5 in-lot check | `notebooks/04` section 15 | done: E1/E4/E6 on later `pucpr` days (`r5_in_lot.csv`; E4 0.9983, E6 0.9962, E1 0.5316 F1) |
| Metrics | `src/evaluate.py` | done: `report()` writes the confusion figure, `metrics_<name>.csv` and the per-image `count_error_<name>.csv` |
| Error analysis (B8) | `notebooks/05`, `results/tables/error_review.csv` | done: 24 unique reviewed crops grouped into the four README causes, with per-lot/per-weather tables |
| Full-image demo | `src/demo.py` | done: `load_model`, `predict_spots`, `draw_results`, `run_demo` with a free-space count |
| Streamlit website | `website/`, `requirements-website.txt` | done: 6-page showcase adapted from Stitch with real `results/` data and CSS reveal animations; see [`08-website.md`](08-website.md) |
| CI (lint, tests, docs, notebooks) | `.github/workflows/ci.yml` | done, see [`06-ci.md`](06-ci.md) |

"Stub" means the file exists with the right function names and docstrings, and the body is `raise NotImplementedError`. That is deliberate: you prototype in a notebook, then move the working version into `src/`.

B7's protocol and measured results are described in [`07-model-experiments.md`](07-model-experiments.md). Both experiments ran on the real crop assets and their tables and figures are in `results/`. The R5 in-lot check was measured for E1/E4/E6 in notebook 04 and is stored in `results/tables/r5_in_lot.csv`.

## Keeping these docs true

When you change how something works, change the matching file here in the same commit. See `AGENTS.md` for the rules.
