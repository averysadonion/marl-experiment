# MARL experiment

The planned comparison measures how quickly baseline deep IQL, IQL with replay fingerprints, VDN, and QMIX learn a joint pickup in Level-Based Foraging (LBF). The main experiment uses the reduced-sight, two-agent forced-cooperation task and a common team reward. This scaffold provides environment setup and a headless reset/step check for both registered sight settings.

The planning record in [configs/experiment.toml](configs/experiment.toml) defines the checkpoint schedule, cooperation threshold, and return summaries. Fingerprinted IQL and the production evaluation logger are planned additions.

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
| [`configs/experiment.toml`](configs/experiment.toml) | Four-method study design, evaluation schedule, and metric definitions. The pilot sets the common training budget. |
| [`scripts/smoke_lbf.py`](scripts/smoke_lbf.py) | Local LBF and EPyMARL environment checks. |
| [`runs/`](runs/README.md) | Location and layout for future run artifacts. |
