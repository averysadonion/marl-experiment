# MARL experiment

Compare IQL, VDN, and QMIX on cooperative Level-Based Foraging (LBF) with two observation ranges and a common team reward. This scaffold provides environment setup and a headless reset/step check.

## Local setup

Run from the repository root with Python 3.11.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/smoke_lbf.py
```

The check runs one seeded episode per visibility setting with sampled joint actions. It verifies the per-agent observations, rewards, and episode boundary. Use `--seed 123` to try another starting layout.

## Check the EPyMARL environment wrapper

The wrapper check uses the pinned EPyMARL checkout. Its imports require PyTorch, SMAClite, and the native `libspatialindex` library. On macOS with Homebrew, install the library and point Rtree at it.

```sh
brew install spatialindex
export SPATIALINDEX_C_LIBRARY="$(brew --prefix spatialindex)/lib"
```

For the project-local `libspatialindex` build, use `export SPATIALINDEX_C_LIBRARY="$PWD/.upstream/spatialindex/lib"`.

With the virtual environment active:

```sh
git clone --no-checkout https://github.com/uoe-agents/epymarl.git .upstream/epymarl
git -C .upstream/epymarl checkout --detach cbc38c09588064eab978501d0f12c2cf58fa7fc2
python -m pip install -r requirements-epymarl.txt
PYTHONPATH=.upstream/epymarl/src python scripts/smoke_lbf.py --epymarl
```

The `gymma` wrapper replays the same actions and checks observations, episode endings, and the summed team reward. Optional PettingZoo and VMAS warnings are expected. The dependency list here supports environment checks only. [EPyMARL](https://github.com/uoe-agents/epymarl)

## Repository layout

| Path | Purpose |
| --- | --- |
| [`configs/lbf.toml`](configs/lbf.toml) | Provisional variants using the same cooperative 8×8 task, two agents, up to two food items, and a 50-step limit. Sight is 8 for full visibility and 2 for reduced visibility. |
| [`configs/experiment.toml`](configs/experiment.toml) | Planned methods, comparison controls, and evaluation settings to confirm during the pilot. |
| [`scripts/smoke_lbf.py`](scripts/smoke_lbf.py) | Local LBF and EPyMARL environment checks. |
| [`runs/`](runs/README.md) | Location and layout for future run artifacts. |
