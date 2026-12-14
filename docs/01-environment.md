# 1. Environment

**Produces:** a `.venv` folder with every dependency, plus a Jupyter kernel named `ip-parking` that points at that environment.

## Why `venv` and not conda

The course machines and the marker's checklist assume a plain Python environment, and `pip install -r requirements.txt` is the reproducibility story we can actually hand in. Conda would add a second package resolver and an `environment.yml` nobody asked for. Everything here is pip-installable, so `venv` is enough.

## Install

From the repo root, Windows PowerShell:

```bash
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
```

Command Prompt uses `.venv\Scripts\activate.bat`; macOS/Linux uses `source .venv/bin/activate`.

`py -3.11` matters. On this machine a bare `python` resolves to **miniforge's Python 3.13**, so `python -m venv .venv` silently builds the wrong environment. The `py` launcher picks the 3.11 install explicitly.

## Register the Jupyter kernel

```bash
python -m ipykernel install --user --name ip-parking --display-name "Python 3.11 (ip-parking)"
```

**Why this is a separate step:** installing Jupyter does not create a kernel for your venv. The only kernel present before this was `python3` from miniforge, so a notebook would open, import `cv2`, and fail even though `pip list` showed opencv installed. The kernel is a pointer to an interpreter, and it was pointing at the wrong one.

The notebooks in `notebooks/` are already configured to use `ip-parking`.

## Verify

```bash
python -c "import cv2, numpy, skimage, sklearn, pandas, fiftyone; print(cv2.__version__, fiftyone.__version__)"
python -m pip check
python -m jupyter kernelspec list
```

Expected: version numbers with no error, `No broken requirements found.`, and `ip-parking` pointing at `.venv\Scripts\python.exe`.

## Versions that were installed

| Package | Version |
|---|---|
| Python | 3.11.9 |
| opencv-python | 5.1.0 |
| numpy | 2.4.6 |
| scikit-image | 0.26.0 |
| scikit-learn | 1.9.1 |
| pandas | 3.1.2 |
| matplotlib | 3.11.2 |
| fiftyone | 1.22.1 |
| huggingface_hub | 2.6.0 |

Exact pins are not in `requirements.txt` on purpose — the lower bounds are what matter, and pinning 3.1.2 of pandas would make the project unbuildable on another machine for no benefit.

## Gotchas

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: cv2` in a notebook | kernel is `python3` (miniforge 3.13) | redo the kernel step, pick `Python 3.11 (ip-parking)` |
| `python` is 3.13 | miniforge is first on PATH | use `py -3.11`, or activate the venv first |
| `pip install` lands in the wrong place | venv not activated in this terminal | re-activate; every new terminal starts clean |
| Kernel broken after recreating `.venv` | kernel stores an absolute path to `python.exe` | re-run the `ipykernel install` command |
| Odd OpenCV errors | 5.1.0 is a very new major version | `pip install "opencv-python<5"` if something misbehaves |

## CNN external test

PyTorch is **not** in `requirements.txt`. It is only needed for notebook 07, which is an optional external test rather than an E-row, and keeping it out means CI, the tests and the classical pipeline stay light. Install the CPU build (about 130 MB) on top of the base environment:

```bash
pip install -r requirements-cnn.txt
```

The extra index in that file serves the CPU wheels, so Linux does not download the CUDA libraries. Without PyTorch, notebook 07 prints a skip message and the external-test table stays empty; nothing else changes.

`requirements-cnn.txt` has no companion dev file: the CNN tests use `pytest.importorskip("torch")`, so CI skips them instead of installing a deep-learning stack.
