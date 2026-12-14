"""Notebooks must stay valid and keep using the project kernel."""

from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
KERNEL = "ip-parking"


def test_all_notebooks_are_present():
    names = [path.name for path in NOTEBOOKS]
    for expected in ("01_load_and_check.ipynb", "02_build_crops.ipynb", "04_svm_and_cross_lot.ipynb"):
        assert expected in names


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_valid_nbformat(path):
    nbformat.validate(nbformat.read(path, as_version=4))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_uses_project_kernel(path):
    nb = nbformat.read(path, as_version=4)
    assert nb.metadata.kernelspec.name == KERNEL, (
        f"{path.name} uses {nb.metadata.kernelspec.name!r}; a plain 'python3' kernel "
        "does not have cv2 or fiftyone installed"
    )


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_every_cell_has_an_id(path):
    nb = nbformat.read(path, as_version=4)
    missing = [i for i, cell in enumerate(nb.cells) if not cell.get("id")]
    assert not missing, f"{path.name}: cells without id at {missing}"
