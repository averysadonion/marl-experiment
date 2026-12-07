# MARL experiment implementation handoff

The IQL, VDN and QMIX pilots each trained and saved six checkpoints on the reduced-sight LBF task. The next milestone is one baseline IQL run that produces **64 evaluation rows** at steps 0 and 10,000. Then repeat it with fingerprinted IQL. These two runs exercise the full path before committing compute to the four-method budget pilot.

| Give this brief to | Build | First piece of evidence |
| --- | --- | --- |
| [IQL lead](01-fingerprint.md) | Two extra inputs on IQL observations, preserved through replay | A replayed observation still contains its original training progress and exploration probability |
| [Johann, evaluation lead](02-evaluation.md) | One evaluator for all four methods and a summary of its episode records | A known pickup appears at step 24 and a timeout produces an empty pickup list |
| [Adam, configuration and integration lead](03-launcher.md) | One reproducible launch command, shared settings and checkpoint timing | A baseline run produces exactly 32 rows at each of the first two checkpoints |

Give each coding agent **this page and its own brief**. Use the current working copies of the two TOML files. At inspection, the revised plan in `configs/experiment.toml` was an uncommitted change. A worktree based only on the scaffold commit would miss it.

## How the pieces connect

```mermaid
flowchart TD
    C["Shared settings, method and seeds"] --> L["Adam: launch one run"]
    L --> T["EPyMARL trains on cooperative LBF"]
    T --> O["Local observations"]
    O --> F{"Fingerprinted IQL?"}
    F -->|Yes| P["IQL lead: append progress and training epsilon"]
    F -->|No| B["Episode replay"]
    P --> B
    B --> U["Existing IQL, VDN or QMIX learner"]
    U -->|Updated policy| T
    L -->|Step zero policy| E["Johann: evaluate a frozen policy"]
    T -->|Policy every 10,000 training steps| E
    E -->|32 held-out layouts| R["Episode rows with pickup times and return"]
    R --> S["Pickup curves, threshold, return summaries"]
    S --> D["Pilot budget decision, then matched production runs"]
```

## Repository map

Paths are relative to `~/Documents/marl-experiment`. **+** marks proposed implementation files. **~** marks existing files to extend. The four documents under `docs/implementation/` are the handoff itself. Generated directories show representative contents.

```text
marl-experiment/
├── .gitignore                       # Existing exclusions for local dependencies and run data
├── README.md                       ~ # Add the verified single-run and setup commands
├── requirements.txt                  # Existing LBF environment dependencies
├── requirements-epymarl.txt        ~ # Record the working trainer dependencies as well
├── configs/
│   ├── lbf.toml                      # Registered variants and team reward rule
│   └── experiment.toml             ~ # Shared training settings, seed lists and frozen protocol
├── scripts/
│   ├── smoke_lbf.py                  # Existing reset/step and reward parity check
│   └── run_experiment.py           + # Launch one method, seed and phase
├── study/
│   ├── __init__.py                 + # Empty package marker
│   ├── fingerprint.py              + # Append two collection-time values to each local observation
│   ├── evaluate.py                 + # Play and record a greedy checkpoint evaluation
│   └── summarize.py                + # Calculate study metrics from completed episode records
├── patches/
│   └── epymarl-study.patch         + # Versioned, minimal changes to the pinned training loop
├── tests/
│   ├── test_fingerprint.py         + # Feature values and replay alignment
│   ├── test_evaluation.py          + # Pickup timing, timeouts, evaluation isolation and summaries
│   └── test_launch.py              + # Settings parity, checkpoint timing and output paths
├── docs/
│   ├── MARL_LBF_Project_Proposal.md  # Research question, methods and evaluation protocol
│   ├── MARL_Project_Weekly_Roadmap.md # Responsibilities and milestones
│   └── implementation/               # This overview and three independent agent briefs
├── runs/
│   ├── README.md                     # Existing run-directory notes
│   ├── pilot/models/                 # Existing 5k pilot checkpoints
│   └── <phase>/<method>/reduced/seed-<n>/   # Proposed generated run directory
├── .upstream/                        # Ignored local dependencies, including EPyMARL and spatialindex
└── .venv/                            # Existing Python 3.11 environment
```

The [December 3 proposal](../MARL_LBF_Project_Proposal.md) specifies the 1M horizon and the 200k/500k pilot rules. The [project roadmap](../MARL_Project_Weekly_Roadmap.md) assigns responsibilities and sets milestones. The checked-in scaffold and the short pilot commands predate those decisions.

## Integration order

1. Adam defines the resolved settings and run directory first. The other agents can implement and test their two modules independently against the interfaces in their briefs. Adam alone owns the upstream patch, including calls into both modules.
2. Wire the evaluator to ordinary IQL. Run one disposable integration seed through 10,000 steps. Compare the two sets of 32 layout IDs and inspect actual episode rows. Use this short run for plumbing only.
3. Wire fingerprinted IQL into the same path. Repeat the two-checkpoint check, verify replayed features and inspect the four resolved method configs. Run the existing environment smoke check after applying the patch.
4. Run one formal pilot per method on reserved pilot seeds/layouts, review at 200k, and apply the budget decision at 500k. Launch the balanced production matrix after recording the decision. The method, training seed and layout list must distinguish pilot evidence from production results.
