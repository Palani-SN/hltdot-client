# hltdot

Source: [github.com/Palani-SN/hltdot-client](https://github.com/Palani-SN/hltdot-client)

The HLT-DOT client. The model generates on your machine. Each prompt and each finished sentence goes to a registry server as the mean of its token states, and the server stores what it makes of them under a random device id.

## Install

For GPU generation, install the CUDA build of torch first. PyPI only has the CPU build, which runs without any error but is many times slower:

```
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
pip install hltdot
```

For a CPU-only setup, `pip install hltdot` on its own is enough.

## Run

Once installed, `hltdot` works from any folder:

```
hltdot                                  # type prompts at '> '
hltdot --replay demo.a_long_day_base    # replay a demo conversation shipped with the package
hltdot --registry 10.0.0.4:8000         # remember a registry to stream to
hltdot --help                           # every option
```

`python -m hltdot` does the same thing.

## Files

The client reads its files from its own installed folder (`hltdot/` inside site-packages), not from the folder you run it in:

| File | Purpose |
|---|---|
| `models.yml` | the model keys `--model` accepts |
| `demo/`, `convo/` | conversations for `--replay` (`convo/` is optional) |
| `registries.json` | the registries this machine remembers (written on first run) |
| `.device_id` | this machine's random id (written on first run) |

A relative path given to `--replay` or `--system` is looked up in the current folder first, then in the package folder.

## Develop

```
pip install -e .                 # an editable install: `hltdot` runs the code in src/
pip install -r reqs.txt          # or: the exact env, including CUDA torch
```

## Build and publish

```
pip install build twine
python -m build                  # writes dist/hltdot-<version>.tar.gz and .whl
twine check dist/*
twine upload --repository testpypi dist/*   # try TestPyPI first
twine upload dist/*
```
