# Contributing to conformetrics

Thanks for your interest! This document explains how to set up a
development environment, run the tests, and submit a change.

## Development setup

```bash
git clone https://github.com/<your-username>/conformetrics.git
cd conformetrics

# install in editable mode plus dev extras (pytest, ruff)
pip install -e ".[dev]"

# RDKit is best installed via conda
conda install -c conda-forge rdkit
```

## Running the tests

```bash
pytest -q
```

The test suite is intentionally light on optional dependencies: it works
without RDKit (it skips RDKit-only tests) and without scipy (the
pure-numpy LAP fallback is used).

## Code style

* Python ≥ 3.9.
* No external formatter is enforced, but please keep lines under ~100
  characters and prefer explicit names.
* Public API additions should come with a docstring (numpydoc style),
  a unit test, and a `DOCUMENTATION.md` update.

## Adding a parser, generator, matcher or metric

The package is strictly layered. Adding a new component is a one-file
change in the appropriate subpackage; see the *Extending* section of
`DOCUMENTATION.md` for a worked example.

## Releasing

1. Bump the version in `pyproject.toml` and `conformetrics/__init__.py`.
2. Add a new heading to `CHANGELOG.md` summarising the changes.
3. `git tag -a v<x.y.z> -m "release v<x.y.z>"` and `git push --tags`.
4. (Optional) build wheels with `python -m build` and publish to PyPI:
   `twine upload dist/*`.
