"""Summarize completed evaluation JSONL files and run manifests (02-evaluation step 5)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import tomllib


REPO_ROOT = Path(__file__).resolve().parents[1]


def load_evaluation_defaults(repo_root: Path = REPO_ROOT) -> dict:
    """Read evaluation metric thresholds and window settings from configs/experiment.toml."""
    cfg_path = repo_root / "configs" / "experiment.toml"
    with cfg_path.open("rb") as f:
        cfg = tomllib.load(f)
    ev = cfg["evaluation"]
    return {
        "episodes_per_checkpoint": int(ev["episodes_per_checkpoint"]),
        "checkpoint_interval": int(ev["checkpoint_interval_env_steps"]),
        "threshold_fraction": float(ev["joint_pickup_episode_fraction"]),
        "consecutive_checkpoints": int(ev["consecutive_checkpoints"]),
        "first_pickup_deadlines": tuple(int(d) for d in ev["first_pickup_deadlines"]),
        "late_window_checkpoints": int(ev["late_window_checkpoints"]),
    }


def load_checkpoint_file(path: Path) -> list[dict]:
    """Read one evaluation/<training_step>.jsonl file into episode dicts."""
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def discover_run_dirs(root: str | Path) -> list[Path]:
    """Find active run directories containing manifest.json or evaluation/, excluding archived attempts."""
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Path not found: {root_path}")

    if (root_path / "manifest.json").is_file() or (root_path / "evaluation").is_dir():
        return [root_path]

    found: set[Path] = set()
    for candidate in root_path.rglob("*"):
        if not candidate.is_dir():
            continue
        if any(".attempt-" in part for part in candidate.relative_to(root_path).parts):
            continue
        if (candidate / "manifest.json").is_file() or (candidate / "evaluation").is_dir():
            found.add(candidate)
    return sorted(found)


def load_runs(run_dirs: list[Path]) -> tuple[list[dict], dict[tuple[str, int], dict]]:
    """Load all evaluation rows and run manifests across the given run directories."""
    all_rows: list[dict] = []
    manifests: dict[tuple[str, int], dict] = {}

    for run_dir in run_dirs:
        manifest_path = run_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            key = (str(manifest["method"]), int(manifest["training_seed"]))
            manifests[key] = manifest

        eval_dir = run_dir / "evaluation"
        if eval_dir.is_dir():
            for jsonl_file in sorted(eval_dir.glob("*.jsonl")):
                if not jsonl_file.stem.isdigit():
                    continue
                all_rows.extend(load_checkpoint_file(jsonl_file))

    return all_rows, manifests


def compute_steps_to_reliable_cooperation(
    complete_checkpoints: list[tuple[int, float]],
    checkpoint_interval: int,
    threshold_fraction: float = 0.75,
    consecutive_checkpoints: int = 2,
) -> int | None:
    """Credit the first of `consecutive` adjacent scheduled checkpoints meeting the threshold (02-evaluation step 5)."""
    if len(complete_checkpoints) < consecutive_checkpoints:
        return None

    ordered = sorted(complete_checkpoints, key=lambda item: item[0])
    for start_idx in range(len(ordered) - consecutive_checkpoints + 1):
        window = ordered[start_idx : start_idx + consecutive_checkpoints]
        adjacent = all(
            window[i + 1][0] - window[i][0] == checkpoint_interval
            for i in range(consecutive_checkpoints - 1)
        )
        qualifies = all(rate >= threshold_fraction for _, rate in window)
        if adjacent and qualifies:
            return int(window[0][0])
    return None


def compute_normalized_pickup_auc(
    complete_checkpoints: list[tuple[int, float]],
    budget_env_steps: int | None,
) -> float | None:
    """Compute trapezoidal area under the pickup-rate curve divided by the budget (02-evaluation step 5)."""
    if len(complete_checkpoints) < 2:
        return None
    ordered = sorted(complete_checkpoints, key=lambda item: item[0])
    denominator = (
        int(budget_env_steps)
        if budget_env_steps is not None and budget_env_steps > 0
        else int(ordered[-1][0] - ordered[0][0])
    )
    if denominator <= 0:
        return None

    area = 0.0
    for (t0, r0), (t1, r1) in zip(ordered[:-1], ordered[1:]):
        area += 0.5 * (r0 + r1) * float(t1 - t0)
    return float(area / float(denominator))


def _censored_median(values: list[int | None]) -> float | None:
    """Median time-to-criterion treating unreached seeds as +inf (finite iff >= half reached for odd n)."""
    if not values:
        return None
    numeric = [float(v) if v is not None else math.inf for v in values]
    med = float(statistics.median(numeric))
    return med if math.isfinite(med) else None


def _expected_scheduled_checkpoints(
    budget: int | None, checkpoint_interval: int
) -> list[int]:
    if budget is None or budget < 0 or checkpoint_interval <= 0:
        return []
    return list(range(0, int(budget) + 1, int(checkpoint_interval)))


def _summarize_seed(
    method: str,
    seed: int,
    checkpoints_map: dict[int, list[dict]],
    manifest: dict | None,
    *,
    episodes_per_checkpoint: int,
    checkpoint_interval: int,
    budget_env_steps: int | None,
    threshold_fraction: float,
    consecutive_checkpoints: int,
    first_pickup_deadlines: tuple[int, ...],
    late_window_checkpoints: int,
) -> dict:
    """Compute all per-seed study metrics and checkpoint completeness diagnostics."""
    seed_interval = (
        int(manifest["checkpoint_interval_env_steps"])
        if manifest and manifest.get("checkpoint_interval_env_steps")
        else int(checkpoint_interval)
    )
    seed_budget = (
        int(manifest["budget_env_steps"])
        if manifest and manifest.get("budget_env_steps") is not None
        else budget_env_steps
    )
    if seed_budget is None and checkpoints_map:
        seed_budget = max(checkpoints_map.keys())

    complete_rows_by_step: dict[int, list[dict]] = {}
    incomplete_checkpoints: dict[int, dict] = {}

    for step in sorted(checkpoints_map.keys()):
        ep_rows = checkpoints_map[step]
        unique_layouts = len({int(r["evaluation_layout_seed"]) for r in ep_rows})
        if len(ep_rows) == episodes_per_checkpoint and unique_layouts == episodes_per_checkpoint:
            complete_rows_by_step[step] = ep_rows
        else:
            incomplete_checkpoints[step] = {
                "row_count": len(ep_rows),
                "unique_layout_count": unique_layouts,
                "expected_rows": episodes_per_checkpoint,
            }

    expected_steps = _expected_scheduled_checkpoints(seed_budget, seed_interval)
    observed_steps = set(checkpoints_map.keys())
    missing_checkpoints = [s for s in expected_steps if s not in observed_steps]

    pickup_rates: dict[int, float] = {}
    pickup_counts: dict[int, int] = {}
    mean_returns: dict[int, float] = {}
    max_single_ep_return: float | None = None

    for step, ep_rows in complete_rows_by_step.items():
        successes = sum(1 for r in ep_rows if len(r["pickup_steps"]) > 0)
        pickup_counts[step] = successes
        pickup_rates[step] = successes / float(len(ep_rows))
        ep_returns = [float(r["undiscounted_team_return"]) for r in ep_rows]
        mean_returns[step] = float(statistics.fmean(ep_returns))
        step_max = max(ep_returns)
        if max_single_ep_return is None or step_max > max_single_ep_return:
            max_single_ep_return = step_max

    ordered_rates = sorted(pickup_rates.items())
    steps_to_coop = compute_steps_to_reliable_cooperation(
        ordered_rates,
        checkpoint_interval=seed_interval,
        threshold_fraction=threshold_fraction,
        consecutive_checkpoints=consecutive_checkpoints,
    )
    auc = compute_normalized_pickup_auc(ordered_rates, budget_env_steps=seed_budget)

    # Final checkpoint metrics (measures 3, 4, 5) and late stability (measure 6).
    final_step = ordered_rates[-1][0] if ordered_rates else None
    final_by_deadline: dict[str, float] = {}
    final_fraction_collected: float | None = None
    final_full_clear_rate: float | None = None
    final_mean_return: float | None = None

    if final_step is not None:
        final_rows = complete_rows_by_step[final_step]
        n_final = float(len(final_rows))
        for deadline in first_pickup_deadlines:
            hits = sum(
                1
                for r in final_rows
                if len(r["pickup_steps"]) > 0 and min(r["pickup_steps"]) <= deadline
            )
            # Zero-pickup episodes stay in the denominator at every deadline.
            final_by_deadline[str(deadline)] = hits / n_final

        fractions = [
            (float(r["initial_food_count"]) - float(r["food_remaining"]))
            / float(r["initial_food_count"])
            if int(r["initial_food_count"]) > 0
            else 0.0
            for r in final_rows
        ]
        final_fraction_collected = float(statistics.fmean(fractions))
        final_full_clear_rate = (
            sum(1 for r in final_rows if int(r["food_remaining"]) == 0) / n_final
        )
        final_mean_return = mean_returns[final_step]

    late_window = ordered_rates[-late_window_checkpoints:] if ordered_rates else []
    if late_window:
        late_vals = [rate for _, rate in late_window]
        late_range = float(max(late_vals) - min(late_vals))
        late_stability = {
            "window_checkpoints": len(late_vals),
            "checkpoints": [step for step, _ in late_window],
            "mean": float(statistics.fmean(late_vals)),
            "range": late_range,
            "range_percentage_points": late_range * 100.0,
        }
    else:
        late_stability = {
            "window_checkpoints": 0,
            "checkpoints": [],
            "mean": None,
            "range": None,
            "range_percentage_points": None,
        }

    wall_time = None
    if manifest is not None:
        wall_time = {
            "status": manifest.get("status"),
            "training_elapsed_seconds": manifest.get("training_elapsed_seconds"),
            "evaluation_elapsed_seconds": manifest.get("evaluation_elapsed_seconds"),
            "total_elapsed_seconds": manifest.get("total_elapsed_seconds"),
        }

    return {
        "method": method,
        "training_seed": seed,
        "budget_env_steps": seed_budget,
        "checkpoint_interval_env_steps": seed_interval,
        "complete_checkpoints": sorted(complete_rows_by_step.keys()),
        "missing_checkpoints": missing_checkpoints,
        "incomplete_checkpoints": incomplete_checkpoints,
        "is_complete": not missing_checkpoints and not incomplete_checkpoints,
        "checkpoint_pickup_counts": pickup_counts,
        "checkpoint_pickup_rates": pickup_rates,
        "checkpoint_mean_team_returns": mean_returns,
        "steps_to_reliable_cooperation": steps_to_coop,
        "reliable_cooperation_status": (
            "reached" if steps_to_coop is not None else "unreached_by_budget"
        ),
        "normalized_joint_pickup_auc": auc,
        "final_checkpoint": final_step,
        "final_first_pickup_rate_by_episode_step": final_by_deadline,
        "final_fraction_of_items_collected": final_fraction_collected,
        "final_full_clear_rate": final_full_clear_rate,
        "final_mean_team_return": final_mean_return,
        "maximum_single_episode_team_return": max_single_ep_return,
        "late_joint_pickup_rate": late_stability,
        "wall_time": wall_time,
    }


def _summarize_method(
    method: str,
    seed_summaries: dict[int, dict],
    first_pickup_deadlines: tuple[int, ...],
) -> dict:
    """Aggregate per-seed metrics into method-level curves and return/wall-time summaries."""
    seeds_ordered = [seed_summaries[s] for s in sorted(seed_summaries.keys())]
    total_seeds = len(seeds_ordered)

    step_values = [s["steps_to_reliable_cooperation"] for s in seeds_ordered]
    reached_count = sum(1 for v in step_values if v is not None)
    aucs = [
        s["normalized_joint_pickup_auc"]
        for s in seeds_ordered
        if s["normalized_joint_pickup_auc"] is not None
    ]

    # Average episodes within each seed first, then average seeds equally at each checkpoint (02-evaluation step 5).
    all_steps = sorted(
        {
            step
            for s in seeds_ordered
            for step in s["checkpoint_mean_team_returns"].keys()
        }
    )
    checkpoint_mean_returns: dict[int, float] = {}
    checkpoint_mean_pickup_rates: dict[int, float] = {}
    checkpoints_with_partial_seeds: dict[int, int] = {}

    for step in all_steps:
        seed_rets = [
            s["checkpoint_mean_team_returns"][step]
            for s in seeds_ordered
            if step in s["checkpoint_mean_team_returns"]
        ]
        seed_rates = [
            s["checkpoint_pickup_rates"][step]
            for s in seeds_ordered
            if step in s["checkpoint_pickup_rates"]
        ]
        checkpoint_mean_returns[step] = float(statistics.fmean(seed_rets))
        checkpoint_mean_pickup_rates[step] = float(statistics.fmean(seed_rates))
        if len(seed_rets) < total_seeds:
            checkpoints_with_partial_seeds[step] = len(seed_rets)

    peak_return: float | None = None
    peak_step: int | None = None
    mean_return_across_checkpoints: float | None = None
    final_mean_return: float | None = None

    if all_steps:
        # Earliest checkpoint attaining the maximum checkpoint mean return.
        for step in all_steps:
            val = checkpoint_mean_returns[step]
            if peak_return is None or val > peak_return:
                peak_return = val
                peak_step = step
        mean_return_across_checkpoints = float(
            statistics.fmean(checkpoint_mean_returns[s] for s in all_steps)
        )
        final_mean_return = checkpoint_mean_returns[all_steps[-1]]

    single_ep_maxes = [
        s["maximum_single_episode_team_return"]
        for s in seeds_ordered
        if s["maximum_single_episode_team_return"] is not None
    ]
    max_single_ep = max(single_ep_maxes) if single_ep_maxes else None

    final_by_deadline: dict[str, float | None] = {}
    for d in first_pickup_deadlines:
        key = str(d)
        vals = [
            s["final_first_pickup_rate_by_episode_step"][key]
            for s in seeds_ordered
            if key in s["final_first_pickup_rate_by_episode_step"]
        ]
        final_by_deadline[key] = float(statistics.fmean(vals)) if vals else None

    final_fractions = [
        s["final_fraction_of_items_collected"]
        for s in seeds_ordered
        if s["final_fraction_of_items_collected"] is not None
    ]
    final_clears = [
        s["final_full_clear_rate"]
        for s in seeds_ordered
        if s["final_full_clear_rate"] is not None
    ]

    train_times = [
        s["wall_time"]["training_elapsed_seconds"]
        for s in seeds_ordered
        if s["wall_time"] and s["wall_time"].get("training_elapsed_seconds") is not None
    ]
    total_times = [
        s["wall_time"]["total_elapsed_seconds"]
        for s in seeds_ordered
        if s["wall_time"] and s["wall_time"].get("total_elapsed_seconds") is not None
    ]

    incomplete_seeds = [
        s["training_seed"] for s in seeds_ordered if not s["is_complete"]
    ]

    return {
        "method": method,
        "total_seeds": total_seeds,
        "seeds_reaching_criterion": reached_count,
        "fraction_of_seeds_reaching_criterion": (
            reached_count / float(total_seeds) if total_seeds else 0.0
        ),
        "median_steps_to_reliable_cooperation": _censored_median(step_values),
        "mean_normalized_joint_pickup_auc": (
            float(statistics.fmean(aucs)) if aucs else None
        ),
        "checkpoint_mean_pickup_rates": checkpoint_mean_pickup_rates,
        "checkpoint_mean_team_returns": checkpoint_mean_returns,
        "maximum_checkpoint_mean_team_return": peak_return,
        "training_step_of_maximum_checkpoint_mean_return": peak_step,
        "mean_team_return_across_checkpoints": mean_return_across_checkpoints,
        "final_mean_team_return": final_mean_return,
        "maximum_single_episode_team_return": max_single_ep,
        "final_first_pickup_rate_by_episode_step": final_by_deadline,
        "final_fraction_of_items_collected": (
            float(statistics.fmean(final_fractions)) if final_fractions else None
        ),
        "final_full_clear_rate": (
            float(statistics.fmean(final_clears)) if final_clears else None
        ),
        "wall_time": {
            "seeds_with_manifest": len(train_times),
            "mean_training_elapsed_seconds": (
                float(statistics.fmean(train_times)) if train_times else None
            ),
            "total_training_elapsed_seconds": (
                float(sum(train_times)) if train_times else None
            ),
            "mean_total_elapsed_seconds": (
                float(statistics.fmean(total_times)) if total_times else None
            ),
            "total_wall_elapsed_seconds": (
                float(sum(total_times)) if total_times else None
            ),
        },
        "completeness": {
            "all_seeds_complete": not incomplete_seeds and not checkpoints_with_partial_seeds,
            "incomplete_seeds": incomplete_seeds,
            "checkpoints_with_partial_seed_coverage": checkpoints_with_partial_seeds,
        },
        "seeds": {str(s): seed_summaries[s] for s in sorted(seed_summaries.keys())},
    }


def compute_matched_iql_comparison(methods_summary: dict[str, dict]) -> dict:
    """Compute matched-seed AUC differences (iql_fp - iql) for the primary hypothesis (02-evaluation step 5)."""
    iql = methods_summary.get("iql", {}).get("seeds", {})
    iql_fp = methods_summary.get("iql_fp", {}).get("seeds", {})
    matched_seeds = sorted(
        (int(s) for s in (set(iql.keys()) & set(iql_fp.keys()))),
    )

    per_seed: dict[str, dict] = {}
    diffs: list[float] = []
    for seed in matched_seeds:
        key = str(seed)
        auc_iql = iql[key]["normalized_joint_pickup_auc"]
        auc_fp = iql_fp[key]["normalized_joint_pickup_auc"]
        diff = (
            float(auc_fp - auc_iql)
            if auc_iql is not None and auc_fp is not None
            else None
        )
        if diff is not None:
            diffs.append(diff)
        per_seed[key] = {
            "iql_auc": auc_iql,
            "iql_fp_auc": auc_fp,
            "auc_diff_fp_minus_iql": diff,
            "iql_steps_to_reliable_cooperation": iql[key]["steps_to_reliable_cooperation"],
            "iql_fp_steps_to_reliable_cooperation": iql_fp[key]["steps_to_reliable_cooperation"],
        }

    return {
        "matched_seeds": matched_seeds,
        "mean_auc_diff_fp_minus_iql": (
            float(statistics.fmean(diffs)) if diffs else None
        ),
        "per_seed": per_seed,
    }


def summarize_rows(
    rows: list[dict],
    manifests: dict[tuple[str, int], dict] | None = None,
    *,
    episodes_per_checkpoint: int = 32,
    checkpoint_interval: int = 10_000,
    budget_env_steps: int | None = None,
    threshold_fraction: float = 0.75,
    consecutive_checkpoints: int = 2,
    first_pickup_deadlines: tuple[int, ...] = (10, 25, 50),
    late_window_checkpoints: int = 5,
) -> dict:
    """Group episode rows by method, training seed, and checkpoint and compute all metrics (02-evaluation step 5)."""
    manifests = manifests or {}

    # Group first by method, training seed, and checkpoint.
    grouped: dict[str, dict[int, dict[int, list[dict]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for row in rows:
        grouped[str(row["method"])][int(row["training_seed"])][
            int(row["training_env_steps"])
        ].append(row)

    # Ensure runs present in manifests with zero evaluation files still appear as incomplete.
    for method, seed in manifests:
        grouped[str(method)][int(seed)]

    methods_summary: dict[str, dict] = {}
    for method in sorted(grouped.keys()):
        seed_summaries: dict[int, dict] = {}
        for seed in sorted(grouped[method].keys()):
            seed_summaries[seed] = _summarize_seed(
                method=method,
                seed=seed,
                checkpoints_map=dict(grouped[method][seed]),
                manifest=manifests.get((method, seed)),
                episodes_per_checkpoint=episodes_per_checkpoint,
                checkpoint_interval=checkpoint_interval,
                budget_env_steps=budget_env_steps,
                threshold_fraction=threshold_fraction,
                consecutive_checkpoints=consecutive_checkpoints,
                first_pickup_deadlines=first_pickup_deadlines,
                late_window_checkpoints=late_window_checkpoints,
            )
        methods_summary[method] = _summarize_method(
            method=method,
            seed_summaries=seed_summaries,
            first_pickup_deadlines=first_pickup_deadlines,
        )

    return {
        "settings": {
            "episodes_per_checkpoint": episodes_per_checkpoint,
            "checkpoint_interval_env_steps": checkpoint_interval,
            "threshold_fraction": threshold_fraction,
            "consecutive_checkpoints": consecutive_checkpoints,
            "first_pickup_deadlines": list(first_pickup_deadlines),
            "late_window_checkpoints": late_window_checkpoints,
        },
        "methods": methods_summary,
        "matched_iql_comparison": compute_matched_iql_comparison(methods_summary),
    }


def summarize_directory(
    root: str | Path,
    *,
    budget_env_steps: int | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict:
    """Discover completed runs under `root` and produce the study summary dict."""
    defaults = load_evaluation_defaults(repo_root)
    run_dirs = discover_run_dirs(root)
    rows, manifests = load_runs(run_dirs)
    return summarize_rows(
        rows,
        manifests=manifests,
        budget_env_steps=budget_env_steps,
        **defaults,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize completed LBF evaluation JSONL files and manifests (02-evaluation)."
    )
    parser.add_argument(
        "path",
        type=Path,
        help="Run directory or phase directory (e.g., runs/pilot or runs/integration).",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="Optional fallback budget in env steps if manifests are absent.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON summary (prints to stdout otherwise).",
    )
    args = parser.parse_args(argv)

    summary = summarize_directory(args.path, budget_env_steps=args.budget)
    rendered = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
