# Contributing to hltdot

How to work on the client, and how to build and publish a release to PyPI. To install and use hltdot, see the [README](README.md).

## Project layout

```
hltdot-client/
├── pyproject.toml         # package details, dependencies, the `hltdot` command
├── README.md              # also the PyPI project page
├── reqs.txt               # the exact tested environment, including CUDA torch
└── src/hltdot/
    ├── client.py          # the command-line client
    ├── protocol.py        # the wire format; keep it identical to the server's copy
    ├── models.yml         # the model keys --model accepts
    └── demo/*.json        # demo conversations for --replay
```

Every file under `src/hltdot/` is shipped in the package. To add a model, add a line to `models.yml`. To add a demo, add a `.json` file to `demo/`.

## Set up a development environment

1. Create and activate an environment with Python 3.11 or newer:

   ```
   conda create -n hltdot-dev python=3.12
   conda activate hltdot-dev
   ```

2. Install the exact tested dependencies, including CUDA torch:

   ```
   pip install -r reqs.txt
   ```

3. Install the package in editable mode, so the `hltdot` command runs the code in `src/` and your changes apply without reinstalling:

   ```
   pip install -e .
   ```

## Build and publish a release

1. Raise `version` in `pyproject.toml`. PyPI never accepts the same version twice.

2. Build and check:

   ```
   pip install build twine
   python -m build                  # writes dist/hltdot-<version>.tar.gz and .whl
   twine check dist/*
   ```

3. Upload to TestPyPI, then install from there in a fresh environment to check it works:

   ```
   twine upload --repository testpypi dist/*
   pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ hltdot
   ```

4. Upload to PyPI:

   ```
   twine upload dist/*
   ```
