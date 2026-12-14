# 5. Notebooks

## Running

```bash
jupyter notebook        # from the repo root, .venv activated
```

Open a notebook and check the kernel indicator (top right): it must say **Python 3.11 (ip-parking)**. If it says `python3`, the kernel belongs to miniforge and `import cv2` will fail — see [`01-environment.md`](01-environment.md).

Run from the repo root so the relative paths in `src/config.py` resolve. The notebooks live in `notebooks/` but are opened by Jupyter with the repo root as the server root, so `from src import data` works.

## Order and purpose

| Notebook | Purpose | Produces | Blocked on |
|---|---|---|---|
| `01_load_and_check` | load the dataset, confirm lots/weather, draw polygons on one image | `results/figures/check.jpg` | nothing |
| `02_build_crops` | crop every spot, enhance, write the crop table | `results/figures/crops_{grid,pair,sample_crops,full_crops_grid}.png`, `data/crops/`, `data/crops.csv`, the E5 no-CLAHE set, `results/tables/crops_*` | nothing |
| `03_features_baseline` | features + threshold baseline | `results/tables/metrics_E1_R1_edge-density_threshold.csv`, the count-error table and the confusion figure | notebook 02 output |
| `04_svm_and_cross_lot` | SVM tuning, E2–E4, cross-lot runs R1–R4, saves the demo model | `results/tables/r1_model_comparison.csv`, `r1_feature_sets.csv`, `svm_cross_lot.csv`, `results/models/svm.joblib` | notebook 02 output |
| `05_error_analysis` | wrong predictions grouped by cause | `results/tables/error_{analysis_metrics,by_lot,by_weather,examples,review,review_summary}.csv`, `results/figures/{error_examples,error_causes}.png` | notebook 04 |
| `06_demo_overlay` | full-frame occupancy predictions on annotated PKLot polygons | annotated images in `results/figures/` | local PKLot images/annotations and a compatible saved model |
| `07_extension_cnn` | CNN external test on the same crops and R1–R4 splits, kept out of E1–E6 | `results/tables/cnn_cross_lot.csv`, `results/figures/cnn_{training_curves,errors_R1}.png`, `results/models/cnn_R1-4.pt` (ignored) | PyTorch (`requirements-cnn.txt`) and notebook 02 output |

`feature_matrix()` accepts `cache=`; the notebooks pass `config.FEATURES_NPZ` (`data/features.npz`, not tracked). The first run extracts all 75,534 crops, later runs load the matrix, and a changed `crops.csv` invalidates it. OpenCV and scikit-image are required for this step, not for CI.

Notebooks 01 and 02 have saved outputs. Notebook 03 calls the implemented `feature_matrix()` and train-only threshold; 04 adds the tuned grouped SVM, E2–E4 and R1–R4, and saves the demo model; 05 replays the runs for error analysis; 06 runs only when local PKLot images/annotations and the saved model are available. Notebook 07 is the optional CNN external test: it needs PyTorch from `requirements-cnn.txt` and the same crop table, and it writes its own table instead of touching the E1–E6 results.

## The notebook → `src` rule

Notebooks are for trying things and for producing the figures and numbers the report cites. They are not where logic lives.

1. Prototype in a cell.
2. When it works, move the function into the matching `src/` module.
3. Replace the cell body with a call to the imported function.

To make that loop painless, start each session with autoreload so edits to `src/` are picked up without restarting the kernel:

```python
%load_ext autoreload
%autoreload 2
```

Do not use `%%writefile` to write `src/` files from a notebook: the file then exists twice, the notebook output goes stale, and diffs become unreadable. Use the editor.

The benefit is concrete: `scripts/fetch_pklot.py` and notebook 01 both call `data.fetch()`, so a fix to the loader helps both.

## Output hygiene

- Clear outputs before committing a notebook you did not intend to publish results in; a 5 MB base64 PNG in a diff is unmergeable.
- Keep the outputs that *are* results (the confusion matrix, the annotated image).
- Re-run the notebook top to bottom before you commit — a notebook that only works because of stale state in the kernel is not reproducible.
- Notebooks are nbformat 4.5; every cell needs an `id`. Editing the JSON by hand can drop them, and `nbformat.validate` will warn. `nbformat.validator.normalize()` re-adds them.

## Writing a notebook cell

Keep cells short and readable at presentation time. The test: could you explain this cell in one sentence to a marker? If not, split it.

```python
# good: one idea, one call into src/
from src.data import load

ds = load()
print(ds.count_values("source"))
```
