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
git -C .upstream/epymarl apply --check ../../patches/epymarl-study.patch
git -C .upstream/epymarl apply ../../patches/epymarl-study.patch
python -m pip install -r requirements-epymarl.txt
PYTHONPATH=.upstream/epymarl/src python scripts/smoke_lbf.py --epymarl
```

The `gymma` wrapper replays the same actions and checks observations, episode endings, and the summed team reward. Optional PettingZoo and VMAS warnings are expected. [EPyMARL](https://github.com/uoe-agents/epymarl)

## Run one experiment

All runs use the frozen settings in [configs/experiment.toml](configs/experiment.toml) and the reduced-sight task from [configs/lbf.toml](configs/lbf.toml), writing `resolved_config.json`, `manifest.json`, `models/`, `evaluation/`, and `sacred/` under `runs/<phase>/<method>/reduced/seed-<n>/`.

```sh
# Compare resolved settings and shapes without training (iql, iql_fp, vdn, qmix)
python scripts/run_experiment.py --phase pilot --method iql --seed 901 --resolve-only

# Disposable 10k integration run (independent of the frozen pilot/production budgets)
python scripts/run_experiment.py --phase integration --method iql --seed 9901

# Pilot run (validates seed against [pilot].training_seeds)
python scripts/run_experiment.py --phase pilot --method iql --seed 901

# Production run (validates seed against [production].training_seeds)
python scripts/run_experiment.py --phase production --method qmix --seed 11
```

Existing run directories are claimed exclusively and never overwritten by default. Pass `--new-attempt` to archive a completed or failed previous attempt to `seed-<n>.attempt-<k>` before launching a fresh run.

Run the launcher verification suite (config parity, patch verification, exclusive claiming, mid-episode checkpoints, and 10k integration launch):

```sh
python -m unittest -v tests/test_launch.py
```

## Repository layout

| Path | Purpose |
| --- | --- |
| [`configs/lbf.toml`](configs/lbf.toml) | Registered LBF variants using the cooperative 8×8 task, two agents, up to two food items, and a 50-step limit. Sight is 8 for full visibility and 2 for reduced visibility. |
| [`configs/experiment.toml`](configs/experiment.toml) | Frozen shared training hyperparameters, seed lists, disjoint evaluation layouts, budget rules, and metric definitions. |
| [`patches/epymarl-study.patch`](patches/epymarl-study.patch) | Minimal tracked integration patch against pinned EPyMARL `cbc38c09588064eab978501d0f12c2cf58fa7fc2`. |
| [`scripts/smoke_lbf.py`](scripts/smoke_lbf.py) | Local LBF and EPyMARL environment checks. |
| [`scripts/run_experiment.py`](scripts/run_experiment.py) | Reproducible single-run launcher and manifest writer. |
| [`study/`](study/__init__.py) | Shared study package (fingerprint, evaluation, and summary modules). |
| [`tests/test_launch.py`](tests/test_launch.py) | Launcher parity, checkpoint boundary, and attempt-preservation tests. |
| [`runs/`](runs/README.md) | Generated per-run artifact directories (`runs/<phase>/<method>/reduced/seed-<n>/`). |
