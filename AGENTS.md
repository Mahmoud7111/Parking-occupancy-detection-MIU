# AGENTS.md

Rules for any AI assistant working in this repo. Read this before touching code. If an instruction here conflicts with a chat request, ask — do not silently pick one.

## 1. What this repo is

Course project, two developers: classify parking spaces as occupied or empty from PKLot crops, using classical features (edge density, LBP, HOG, colour, blob) and SVM / Random Forest, evaluated **cross-lot** (train on one lot, test on another) so the numbers are honest. A CNN/YOLO comparison is listed as future work and is not part of this submission.

Python 3.11, `venv` (never conda), FiftyOne for the dataset, notebooks for exploration, `src/` for reusable code.

Key entry points: `scripts/fetch_pklot.py` (fetch the dataset), `src/data.py` (dataset access, subset selection, splits), `docs/FLOW.md` (the pipeline end to end).

## 2. Read before acting

In this order, and only what the task needs:

1. `README.md` — setup, evaluation protocol, experiment table (E1–E6 × R1–R5)
2. `docs/FLOW.md` — how data becomes crops becomes features becomes a number
3. `docs/README.md` — status table: what is done, what is still a stub
4. The `docs/0N-*.md` file for the step you are touching
5. `WORK_SPLIT.md` — who owns the file you are about to edit

Do not infer the dataset layout, the split definitions, or the field names. They are documented; guessed values have already caused two wasted runs in this project.

## 3. Hard rules

| Rule | Why |
|---|---|
| **Never `git commit`, `git push`, or amend without explicit permission** | the user reviews every commit |
| **Never use conda**; use `.venv` and `pip` | reproducibility, and it is what the docs promise |
| **Never commit data or large models** (`data/`, `results/models/` except `svm.joblib`) | ~1.6 GB and regenerable; only the ~1 MB demo `results/models/svm.joblib` is allowlisted for the website |
| **Never start the full 4.2 GB download unprompted** | it takes hours; the subset is approved |
| **Never invent numbers** for the report or the README results table | every cell must trace to `results/tables/` |
| **Never do a random row-level train/test split** | consecutive frames are near-duplicates; it fakes accuracy |
| **Never put algorithm logic in `scripts/` or notebooks only** | `scripts/` and notebooks both call `src/` |
| **Never add a top-level `.md` file** | new docs go in `docs/`, indexed from `docs/README.md` |
| **Never assume the `data_N` folder is a lot** | it is a 1,000-file storage chunk; the lot is `source` |
| **Never silence a CI check to get a green build** | a disabled check is a bug; fix the cause or change the check deliberately |

## 4. Where things live

| Target | Location |
|---|---|
| Prototype, figure, result | `notebooks/0N_*.ipynb` |
| Reusable function | `src/<module>.py` |
| CLI entry point (thin) | `scripts/<name>.py` |
| Paths, seed, crop size | `src/config.py` only |
| Trained model | `results/models/` (ignored) |
| Table or figure for the report | `results/tables/`, `results/figures/` |
| Step documentation | `docs/<step>.md` |
| A test that must not regress | `tests/` (no dataset, no fiftyone) |
| Plan, ownership, schedule | `WORK_SPLIT.md` |

## 5. Code conventions

- **Layering:** `scripts` → `src` → `data`. A script parses arguments and calls one function; it does not implement anything. `scripts/fetch_pklot.py`'s `main()` stays under ~30 lines.
- **No `__main__` in `src/`.** If it needs a CLI, it needs a script.
- **Paths come from `config`.** No relative-path strings in notebooks or modules.
- **Seeds from `config.SEED`.** Any sampling, split or shuffle takes `seed=config.SEED`.
- **Public functions get type hints and a one-line docstring.** Keep the existing style: short sentences, no restating the obvious.
- **Leave stubs as stubs until implemented.** A `raise NotImplementedError` with the final signature is useful; a half-written body is not. When you implement one, delete the `NotImplementedError`.
- **Fail loud.** Missing media, empty selection, or a name clash should raise with a message that says what to do.
- Dataset names are fixed: `PKLot` (local build). Do not create `PKLot-2`, `pklot_full`, etc.

## 6. Dataset rules

- `data.load()` reads only what is on disk, and only samples with existing media. Keep it that way — never add a download to the load path, or a notebook cell becomes a multi-hour job.
- The default fetch is the balanced subset (`--per-lot 500`); the full mirror is `--full` and only on request.
- Re-running the fetch is idempotent: skip files that exist, rebuild the dataset at the end.
- Selection must stay balanced across lots, weather and days. If you change `select_subset`, update `docs/03-dataset.md` with the new counts.
- `samples.json` is the source of truth for labels. Parse it through FiftyOne's importer; do not hand-roll polygon parsing.
- `weather` is a `Classification` label: always `weather.label`, never `weather`.

## 7. Verification before you report back

Run the ones that apply to what you changed, and paste the result rather than claiming success:

```bash
python -m py_compile src/*.py scripts/*.py
python -m pip check
python -c "from src import data; ds = data.load(); print(len(ds), ds.count_values('source'))"
python scripts/fetch_pklot.py            # idempotent; 0 downloads if complete
python -c "import glob, nbformat; [nbformat.validate(nbformat.read(p, 4)) for p in glob.glob('notebooks/*.ipynb')]"
```

The CI checks are the subset that runs without the dataset. Run them before saying a change is done:

```bash
pip install -r requirements-dev.txt      # once
ruff check .
python -m pytest
```

Expect `4,197` images and all three lots. Fewer means media is missing; `ValueError: Dataset name 'PKLot' is not available` means a killed process left a dataset document behind — `fo.delete_dataset('PKLot')` then rebuild.

## 8. Documentation upkeep

Documentation is part of the change, not a follow-up.

| If you changed | Update |
|---|---|
| setup, dependencies, kernel | `docs/01-environment.md` and `README.md` setup steps |
| folder layout, file placement, Git policy | `docs/02-project-structure.md` |
| dataset source, subset logic, counts | `docs/03-dataset.md` |
| loader behaviour, field names, dataset traps | `docs/04-loading-data.md` |
| notebook workflow | `docs/05-notebooks.md` |
| pipeline stages, contracts, table columns | `docs/FLOW.md` |
| CI, tests, lint config | `docs/06-ci.md` |
| a stub became implemented | status table in `docs/README.md` |
| who owns what, dates | `WORK_SPLIT.md` |
| a rule in this file became wrong | this file |

Keep the docs describing **the repo as it is now**, not the history of attempts. If a workaround exists because of one machine's quirk, say so explicitly.

## 9. Known pitfalls

- A bare `python` on this machine is miniforge 3.13; use `py -3.11` or activate `.venv`.
- Jupyter's `python3` kernel does not have the dependencies. Use `Python 3.11 (ip-parking)`.
- First FiftyOne call in a process is slow (MongoDB start); the second is fast. A port-bind failure usually passes on retry.
- huggingface.co throttles anonymous downloads to ~0.2–0.8 MB/s regardless of the tool or browser. Do not "speed it up" by retrying in a browser.
- Notebook cells must keep `id` fields (nbformat 4.5). Editing notebook JSON by hand can drop them; re-normalise and re-validate.
- Polygon points are normalised 0–1; scale by the actual image size (1280×720, but read it).
- `unknown` occupancy labels exist (25,201 of them) and must be dropped before training, not mapped to empty.
- Some spots have no geometry: 1,120 `ufpr04` spots are labelled `not occupied` with `points: [[]]`. They cannot be cropped; drop and count them, never treat them as empty crops.
- Some `pucpr` frames are almost entirely `unknown` (one sunny frame has 99/100). Sampling frames by weather alone can return far fewer crops than expected; filter candidate frames by how many spots are actually trainable before capping spots per image.
- E5 compares CLAHE against no CLAHE, so both crop sets must come from the same frame list and order. Build them in one run and assert the two tables match except `crop_path`; a second independent selection would confound the ablation.
- A killed process leaves its dataset document behind, and on this machine MongoDB then reports 0 or a stale count (e.g. 12,416) for it, so `len(ds)` lies. `data.load()` detects the mismatch and rebuilds; never set `dataset.persistent = True` here.

## 10. Definition of done

A change is done when:

1. It runs end to end from a clean kernel, not just from stale state.
2. The verification command for its stage passes, and so do `ruff check .` and `python -m pytest`.
3. Any number it produces is stored in `results/` and referenced from the report or README.
4. The matching doc file is updated, and `docs/README.md` status is accurate.
5. `git status` shows only the intended files, and nothing from `data/` or `results/models/`.
6. Nothing is committed until the user says so.
