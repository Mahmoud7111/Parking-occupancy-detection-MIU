# 2. Project structure

## Layout

```
Parking-occupancy-detection/
├── README.md                 entry point: setup, plan, results table
├── AGENTS.md                 rules for AI assistants working in this repo
├── WORK_SPLIT.md             who owns what, contracts, schedule
├── requirements.txt
├── requirements-dev.txt      pytest, ruff, nbformat — not the ML stack
├── requirements-cnn.txt      optional PyTorch for the E7 CNN extension
├── pyproject.toml            ruff and pytest configuration
├── .github/workflows/ci.yml  CI: lint, tests, dependency resolution
├── .gitignore
├── docs/                     step-by-step documentation (start at docs/README.md)
│   ├── README.md             index + implementation status
│   ├── FLOW.md               how the pipeline connects
│   ├── 01-environment.md
│   ├── 02-project-structure.md
│   ├── 03-dataset.md
│   ├── 04-loading-data.md
│   └── 05-notebooks.md
├── data/                     everything downloaded or generated. NOT tracked
│   ├── crops/                one PNG per parking spot
│   ├── crops.csv             the crop table: path, lot, date, weather, label
│   ├── pklot_subset.json     which 1,500 images the subset fetch chose
│   └── huggingface/          the PKLot mirror (labels + images)
├── notebooks/                01…07, exploration and results
├── src/                      reusable code
│   ├── config.py             paths, SEED, CROP_SIZE
│   ├── data.py               download, subset selection, FiftyOne dataset
│   ├── preprocess.py         CLAHE
│   ├── crops.py              order_points, crop_spot, build_crops (crop table)
│   ├── features.py           edge density, LBP, HSV, HOG, blob ratio
│   ├── models.py             threshold baseline, SVM, Random Forest
│   ├── cnn.py                optional E7 CNN (lazy PyTorch import)
│   ├── evaluate.py           metrics, confusion matrix, count error
│   └── demo.py               draw predictions on a full image
├── scripts/
│   └── fetch_pklot.py        CLI: fetch the dataset, build the dataset
├── tests/                    pytest suite that runs without the dataset
│   ├── test_data.py          subset selection logic
│   ├── test_docs.py          documentation links and indexing
│   └── test_notebooks.py     notebook validity and kernel
├── results/
│   ├── figures/              plots and annotated images
│   ├── tables/               CSV/Markdown tables used in the report
│   └── models/               serialised models. NOT tracked
└── report/
```

## Where code goes

Three layers, and the direction of dependency only goes one way: `scripts` → `src` → `data`.

| Layer | Job | Does **not** do |
|---|---|---|
| `notebooks/` | explore, visualise, produce the figures and numbers for the report | hold the only copy of any logic |
| `src/` | reusable functions, imported by notebooks **and** scripts | print a lot, parse CLI args, contain a `if __name__ == "__main__"` |
| `scripts/` | parse arguments, call one `src` function, print a result | implement algorithms |
| `tests/` | prove logic still behaves, without the dataset | need media, a model, or a database |

This is the answer to "shouldn't the scripts just run the `src` files": yes, and that is what they do. `scripts/fetch_pklot.py` is about 30 lines — argument parsing plus one call to `data.fetch()`. All selection, downloading and importing lives in `src/data.py`, so the notebook path and the CLI path cannot drift apart.

The same rule applies to everything you build: if a function works in a notebook, move it to `src/`, import it back, and keep the notebook cell short.

## Why `data/` is not tracked

The media is ~1.6 GB and regenerable from a script; committing it would make the repo unusable to clone. `.gitignore` excludes `data/` and `results/models/` but keeps the empty-folder placeholders (`.gitkeep`) so the structure survives a fresh clone.

`results/figures/` and `results/tables/` **are** tracked: those are the artefacts the report cites, and they are small.

## Adding something new

| You want to… | Put it in |
|---|---|
| try an idea out | a notebook cell |
| reuse a function in two notebooks | `src/<module>.py` |
| run something from the terminal | `scripts/<name>.py`, thin |
| pin behaviour that must not regress | `tests/`, see [`06-ci.md`](06-ci.md) |
| explain a step | `docs/<step>.md`, linked from `docs/README.md` |
| store a trained model | `results/models/` (ignored by Git) |
| store a figure or table for the report | `results/figures/`, `results/tables/` |

Keep the number of top-level `.md` files fixed at four: `README.md`, `WORK_SPLIT.md`, `AGENTS.md`, and whatever lives in `docs/`. A new top-level doc should be a new `docs/` file instead.
