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

# Post-production sweep constants (04-summary-metrics sections 1-4).
POST_PRODUCTION_CUTOFFS = tuple(range(24, 33))
REQUIRED_SWEEP_LAYOUTS = 32
FIRST_PAIR_LENGTH = 2
FIRST_FIVE_LENGTH = 5
UNINTERRUPTED_MIN_LENGTH = 2
NEXT_TEN_WINDOW_LENGTH = 10
THRESHOLD_EVENTS = ("first_hit", "first_pair", "first_five", "uninterrupted")
DEFAULT_EARLY_AUC_END_ENV_STEPS = 200_000


def _as_step_number(value: float | int | None) -> int | float | None:
    """Export integer training steps when exact while preserving fractional medians."""
    if value is None:
        return None
    if isinstance(value, int):
        return value
    return int(value) if float(value).is_integer() else float(value)


def load_evaluation_defaults(repo_root: Path = REPO_ROOT) -> dict:
    """Read evaluation metric thresholds and window settings from configs/experiment.toml."""
    cfg_path = repo_root / "configs" / "experiment.toml"
    with cfg_path.open("rb") as f:
        cfg = tomllib.load(f)
    ev = cfg["evaluation"]
    tr = cfg.get("training", {})
    return {
        "episodes_per_checkpoint": int(ev["episodes_per_checkpoint"]),
        "checkpoint_interval": int(ev["checkpoint_interval_env_steps"]),
        "threshold_fraction": float(ev["joint_pickup_episode_fraction"]),
        "consecutive_checkpoints": int(ev["consecutive_checkpoints"]),
        "first_pickup_deadlines": tuple(int(d) for d in ev["first_pickup_deadlines"]),
        "late_window_checkpoints": int(ev["late_window_checkpoints"]),
        "early_auc_end_env_steps": int(
            tr.get("epsilon_anneal_time", DEFAULT_EARLY_AUC_END_ENV_STEPS)
        ),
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
    seed_context_out: dict | None = None,
) -> dict:
    """Compute all per-seed study metrics and checkpoint completeness diagnostics."""
    seed_interval = (
        int(manifest["checkpoint_interval_env_steps"])
        if manifest and manifest.get("checkpoint_interval_env_steps")
        else int(checkpoint_interval)
    )
    explicit_budget = (
        int(manifest["budget_env_steps"])
        if manifest and manifest.get("budget_env_steps") is not None
        else (int(budget_env_steps) if budget_env_steps is not None else None)
    )
    seed_budget = explicit_budget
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
    full_clear_counts: dict[int, int] = {}
    full_clear_rates: dict[int, float] = {}
    mean_returns: dict[int, float] = {}
    max_single_ep_return: float | None = None

    for step, ep_rows in complete_rows_by_step.items():
        successes = sum(1 for r in ep_rows if len(r["pickup_steps"]) > 0)
        full_clears = sum(1 for r in ep_rows if int(r["food_remaining"]) == 0)
        pickup_counts[step] = successes
        pickup_rates[step] = successes / float(len(ep_rows))
        full_clear_counts[step] = full_clears
        full_clear_rates[step] = full_clears / float(len(ep_rows))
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

    if seed_context_out is not None:
        explicit_expected = _expected_scheduled_checkpoints(
            explicit_budget, seed_interval
        )
        explicit_complete = (
            explicit_budget is not None
            and len(explicit_expected) > 0
            and explicit_budget in complete_rows_by_step
            and all(s in complete_rows_by_step for s in explicit_expected)
            and not incomplete_checkpoints
        )
        seed_context_out.update(
            {
                "method": method,
                "training_seed": seed,
                "explicit_budget": explicit_budget,
                "seed_interval": seed_interval,
                "episodes_per_checkpoint": episodes_per_checkpoint,
                "pickup_counts": pickup_counts,
                "pickup_rates": pickup_rates,
                "full_clear_counts": full_clear_counts,
                "full_clear_rates": full_clear_rates,
                "incomplete_checkpoints": incomplete_checkpoints,
                "explicit_run_complete": explicit_complete,
                "late_joint_pickup_rate": late_stability,
            }
        )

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


def _steps_in_explicit_budget(
    mapping: dict[int, int] | dict[int, float], explicit_budget: int | None
) -> dict[int, int] | dict[int, float]:
    """Restrict observed complete checkpoints to <= explicit_budget when a budget is configured."""
    if explicit_budget is None:
        return dict(mapping)
    return {t: v for t, v in mapping.items() if t <= explicit_budget}


def _find_uninterrupted_through_budget(
    pickup_counts: dict[int, int],
    interval: int,
    cutoff: int,
    explicit_budget: int | None,
    min_streak: int = UNINTERRUPTED_MIN_LENGTH,
) -> tuple[int | None, int | None, int | None, str, str | None]:
    """Find the start of the final qualifying streak ending at the actual budget checkpoint (04-summary-metrics §2)."""
    if explicit_budget is None:
        return None, None, None, "incomplete_coverage", "missing_budget"
    if explicit_budget not in pickup_counts:
        return (
            None,
            None,
            None,
            "incomplete_coverage",
            "missing_or_incomplete_budget_checkpoint",
        )
    if pickup_counts[explicit_budget] < cutoff:
        return None, None, None, "unreached_by_budget", "budget_checkpoint_below_cutoff"

    start = explicit_budget
    streak_len = 1
    prev = explicit_budget - interval
    while prev >= 0 and prev in pickup_counts and pickup_counts[prev] >= cutoff:
        start = prev
        streak_len += 1
        prev -= interval

    if streak_len >= min_streak:
        return int(start), int(explicit_budget), int(streak_len), "observed", None

    # streak_len == 1: distinguish lone final hit from a missing/incomplete preceding checkpoint.
    preceding = explicit_budget - interval
    if preceding < 0:
        return None, None, None, "unreached_by_budget", "budget_shorter_than_min_streak"
    if preceding not in pickup_counts:
        return (
            None,
            None,
            None,
            "incomplete_coverage",
            "missing_or_incomplete_checkpoint_before_budget",
        )
    return None, None, None, "unreached_by_budget", "lone_final_hit_at_budget"


def _compute_variable_followup(
    pickup_counts: dict[int, int],
    interval: int,
    cutoff: int,
    explicit_budget: int | None,
    anchor_step: int | None,
    anchor_unobserved_reason: str,
) -> dict:
    """Count qualifying checkpoints strictly after `anchor_step` through `explicit_budget` (04-summary-metrics §2)."""
    if anchor_step is None:
        return {
            "hits": None,
            "denominator": 0,
            "observed_checkpoints": 0,
            "expected_checkpoints": None,
            "full_coverage": False,
            "fraction": None,
            "eligible": False,
            "unavailable_reason": anchor_unobserved_reason,
        }
    if explicit_budget is None:
        return {
            "hits": None,
            "denominator": 0,
            "observed_checkpoints": 0,
            "expected_checkpoints": None,
            "full_coverage": False,
            "fraction": None,
            "eligible": False,
            "unavailable_reason": "missing_budget",
        }

    expected_steps = list(range(anchor_step + interval, explicit_budget + 1, interval))
    observed_steps = [s for s in expected_steps if s in pickup_counts]
    expected_count = len(expected_steps)
    observed_count = len(observed_steps)
    full_coverage = observed_count == expected_count

    if expected_count == 0:
        return {
            "hits": 0,
            "denominator": 0,
            "observed_checkpoints": 0,
            "expected_checkpoints": 0,
            "full_coverage": True,
            "fraction": None,
            "eligible": False,
            "unavailable_reason": "no_followup_checkpoints",
        }
    if observed_count == 0:
        return {
            "hits": 0,
            "denominator": 0,
            "observed_checkpoints": 0,
            "expected_checkpoints": expected_count,
            "full_coverage": False,
            "fraction": None,
            "eligible": False,
            "unavailable_reason": "no_complete_followup_checkpoints",
        }

    hits = sum(1 for s in observed_steps if pickup_counts[s] >= cutoff)
    return {
        "hits": int(hits),
        "denominator": int(observed_count),
        "observed_checkpoints": int(observed_count),
        "expected_checkpoints": int(expected_count),
        "full_coverage": bool(full_coverage),
        "fraction": float(hits / float(observed_count)),
        "eligible": True,
        "unavailable_reason": None,
    }


def _compute_next_ten_followup(
    pickup_counts: dict[int, int],
    interval: int,
    cutoff: int,
    explicit_budget: int | None,
    confirm_step: int | None,
    window_length: int = NEXT_TEN_WINDOW_LENGTH,
) -> dict:
    """Count hits at precisely the next 10 scheduled checkpoints after confirmation (04-summary-metrics §2)."""
    if confirm_step is None:
        return {
            "window_start_step": None,
            "window_end_step": None,
            "hits": None,
            "denominator": window_length,
            "observed_checkpoints": 0,
            "expected_checkpoints": window_length,
            "fraction": None,
            "eligible": False,
            "unavailable_reason": "first_pair_unobserved",
        }

    window_steps = [confirm_step + k * interval for k in range(1, window_length + 1)]
    window_start = window_steps[0]
    window_end = window_steps[-1]

    if explicit_budget is None:
        return {
            "window_start_step": window_start,
            "window_end_step": window_end,
            "hits": None,
            "denominator": window_length,
            "observed_checkpoints": 0,
            "expected_checkpoints": window_length,
            "fraction": None,
            "eligible": False,
            "unavailable_reason": "missing_budget",
        }

    if window_end > explicit_budget:
        in_budget = [s for s in window_steps if s <= explicit_budget]
        observed = sum(1 for s in in_budget if s in pickup_counts)
        return {
            "window_start_step": window_start,
            "window_end_step": window_end,
            "hits": None,
            "denominator": window_length,
            "observed_checkpoints": int(observed),
            "expected_checkpoints": window_length,
            "fraction": None,
            "eligible": False,
            "unavailable_reason": "fewer_than_10_checkpoints_within_budget",
        }

    observed_steps = [s for s in window_steps if s in pickup_counts]
    if len(observed_steps) < window_length:
        return {
            "window_start_step": window_start,
            "window_end_step": window_end,
            "hits": None,
            "denominator": window_length,
            "observed_checkpoints": int(len(observed_steps)),
            "expected_checkpoints": window_length,
            "fraction": None,
            "eligible": False,
            "unavailable_reason": "incomplete_next_10_window",
        }

    hits = sum(1 for s in window_steps if pickup_counts[s] >= cutoff)
    return {
        "window_start_step": int(window_start),
        "window_end_step": int(window_end),
        "hits": int(hits),
        "denominator": window_length,
        "observed_checkpoints": window_length,
        "expected_checkpoints": window_length,
        "fraction": float(hits / float(window_length)),
        "eligible": True,
        "unavailable_reason": None,
    }


def _compute_final_five_followup(
    pickup_counts: dict[int, int],
    interval: int,
    cutoff: int,
    explicit_budget: int | None,
    window_length: int = 5,
) -> dict:
    """Count how many of the final `window_length` scheduled checkpoints through budget qualify (04-summary-metrics §2)."""
    if explicit_budget is None:
        return {
            "window_start_step": None,
            "window_end_step": None,
            "hits": None,
            "denominator": window_length,
            "observed_checkpoints": 0,
            "expected_checkpoints": window_length,
            "fraction": None,
            "eligible": False,
            "unavailable_reason": "missing_budget",
        }

    window_steps = [
        explicit_budget - k * interval for k in range(window_length - 1, -1, -1)
    ]
    window_start = window_steps[0]
    window_end = window_steps[-1]

    if window_start < 0:
        valid_steps = [s for s in window_steps if s >= 0]
        observed = sum(1 for s in valid_steps if s in pickup_counts)
        return {
            "window_start_step": None,
            "window_end_step": int(window_end),
            "hits": None,
            "denominator": window_length,
            "observed_checkpoints": int(observed),
            "expected_checkpoints": window_length,
            "fraction": None,
            "eligible": False,
            "unavailable_reason": "fewer_than_final_window_checkpoints_in_budget",
        }

    observed_steps = [s for s in window_steps if s in pickup_counts]
    if len(observed_steps) < window_length:
        return {
            "window_start_step": int(window_start),
            "window_end_step": int(window_end),
            "hits": None,
            "denominator": window_length,
            "observed_checkpoints": int(len(observed_steps)),
            "expected_checkpoints": window_length,
            "fraction": None,
            "eligible": False,
            "unavailable_reason": "incomplete_final_five_window",
        }

    hits = sum(1 for s in window_steps if pickup_counts[s] >= cutoff)
    return {
        "window_start_step": int(window_start),
        "window_end_step": int(window_end),
        "hits": int(hits),
        "denominator": window_length,
        "observed_checkpoints": window_length,
        "expected_checkpoints": window_length,
        "fraction": float(hits / float(window_length)),
        "eligible": True,
        "unavailable_reason": None,
    }


def _build_seed_threshold_record(
    seed_ctx: dict, cutoff: int, late_window_checkpoints: int
) -> dict:
    """Build one flat `seed_thresholds` record for method × training seed × cutoff (04-summary-metrics §1-2)."""
    interval = seed_ctx["seed_interval"]
    explicit_budget = seed_ctx["explicit_budget"]
    run_complete = seed_ctx["explicit_run_complete"]
    counts = _steps_in_explicit_budget(seed_ctx["pickup_counts"], explicit_budget)
    rates = _steps_in_explicit_budget(seed_ctx["pickup_rates"], explicit_budget)
    ordered_rates = sorted(rates.items())
    cutoff_fraction = cutoff / float(REQUIRED_SWEEP_LAYOUTS)

    missing_reason = (
        "missing_budget" if explicit_budget is None else "incomplete_checkpoint_coverage"
    )

    # Reuse the existing adjacency helper for first single hit, first pair, and first five.
    first_hit_step = compute_steps_to_reliable_cooperation(
        ordered_rates,
        checkpoint_interval=interval,
        threshold_fraction=cutoff_fraction,
        consecutive_checkpoints=1,
    )
    first_hit_status = (
        "observed"
        if first_hit_step is not None
        else ("unreached_by_budget" if run_complete else "incomplete_coverage")
    )
    first_hit_reason = (
        None
        if first_hit_step is not None
        else ("unreached_by_budget" if run_complete else missing_reason)
    )

    first_pair_step = compute_steps_to_reliable_cooperation(
        ordered_rates,
        checkpoint_interval=interval,
        threshold_fraction=cutoff_fraction,
        consecutive_checkpoints=FIRST_PAIR_LENGTH,
    )
    first_pair_confirm = (
        int(first_pair_step + (FIRST_PAIR_LENGTH - 1) * interval)
        if first_pair_step is not None
        else None
    )
    first_pair_status = (
        "observed"
        if first_pair_step is not None
        else ("unreached_by_budget" if run_complete else "incomplete_coverage")
    )
    first_pair_reason = (
        None
        if first_pair_step is not None
        else ("unreached_by_budget" if run_complete else missing_reason)
    )

    first_five_step = compute_steps_to_reliable_cooperation(
        ordered_rates,
        checkpoint_interval=interval,
        threshold_fraction=cutoff_fraction,
        consecutive_checkpoints=FIRST_FIVE_LENGTH,
    )
    first_five_confirm = (
        int(first_five_step + (FIRST_FIVE_LENGTH - 1) * interval)
        if first_five_step is not None
        else None
    )
    first_five_status = (
        "observed"
        if first_five_step is not None
        else ("unreached_by_budget" if run_complete else "incomplete_coverage")
    )
    first_five_reason = (
        None
        if first_five_step is not None
        else ("unreached_by_budget" if run_complete else missing_reason)
    )

    (
        unint_start,
        unint_end,
        unint_len,
        unint_status,
        unint_reason,
    ) = _find_uninterrupted_through_budget(
        counts,
        interval=interval,
        cutoff=cutoff,
        explicit_budget=explicit_budget,
        min_streak=UNINTERRUPTED_MIN_LENGTH,
    )

    after_hit = _compute_variable_followup(
        counts,
        interval=interval,
        cutoff=cutoff,
        explicit_budget=explicit_budget,
        anchor_step=first_hit_step,
        anchor_unobserved_reason="first_hit_unobserved",
    )
    after_pair = _compute_variable_followup(
        counts,
        interval=interval,
        cutoff=cutoff,
        explicit_budget=explicit_budget,
        anchor_step=first_pair_confirm,
        anchor_unobserved_reason="first_pair_unobserved",
    )

    # No-later-dip requires >= 1 later observation and full follow-up coverage for a positive finding.
    if not after_pair["eligible"]:
        no_later_dip = None
        no_later_dip_eligible = False
        no_later_dip_reason = after_pair["unavailable_reason"]
    elif after_pair["hits"] < after_pair["denominator"]:
        no_later_dip = False
        no_later_dip_eligible = True
        no_later_dip_reason = None
    elif after_pair["full_coverage"]:
        no_later_dip = True
        no_later_dip_eligible = True
        no_later_dip_reason = None
    else:
        no_later_dip = None
        no_later_dip_eligible = False
        no_later_dip_reason = "incomplete_followup_coverage"

    next_ten = _compute_next_ten_followup(
        counts,
        interval=interval,
        cutoff=cutoff,
        explicit_budget=explicit_budget,
        confirm_step=first_pair_confirm,
        window_length=NEXT_TEN_WINDOW_LENGTH,
    )
    final_five = _compute_final_five_followup(
        counts,
        interval=interval,
        cutoff=cutoff,
        explicit_budget=explicit_budget,
        window_length=late_window_checkpoints,
    )

    return {
        "method": seed_ctx["method"],
        "training_seed": seed_ctx["training_seed"],
        "cutoff_numerator": int(cutoff),
        "layout_denominator": REQUIRED_SWEEP_LAYOUTS,
        "cutoff_fraction": float(cutoff_fraction),
        "budget_env_steps": explicit_budget,
        "checkpoint_interval_env_steps": int(interval),
        "run_is_complete": bool(run_complete),
        "first_hit_step": first_hit_step,
        "first_hit_status": first_hit_status,
        "first_hit_unavailable_reason": first_hit_reason,
        "first_pair_step": first_pair_step,
        "first_pair_confirmation_step": first_pair_confirm,
        "first_pair_status": first_pair_status,
        "first_pair_unavailable_reason": first_pair_reason,
        "first_five_step": first_five_step,
        "first_five_confirmation_step": first_five_confirm,
        "first_five_status": first_five_status,
        "first_five_unavailable_reason": first_five_reason,
        "uninterrupted_start_step": unint_start,
        "uninterrupted_end_step": unint_end,
        "uninterrupted_streak_length": unint_len,
        "uninterrupted_status": unint_status,
        "uninterrupted_unavailable_reason": unint_reason,
        "after_first_hit_hits": after_hit["hits"],
        "after_first_hit_denominator": after_hit["denominator"],
        "after_first_hit_observed_checkpoints": after_hit["observed_checkpoints"],
        "after_first_hit_expected_checkpoints": after_hit["expected_checkpoints"],
        "after_first_hit_full_coverage": after_hit["full_coverage"],
        "after_first_hit_fraction": after_hit["fraction"],
        "after_first_hit_eligible": after_hit["eligible"],
        "after_first_hit_unavailable_reason": after_hit["unavailable_reason"],
        "after_first_pair_hits": after_pair["hits"],
        "after_first_pair_denominator": after_pair["denominator"],
        "after_first_pair_observed_checkpoints": after_pair["observed_checkpoints"],
        "after_first_pair_expected_checkpoints": after_pair["expected_checkpoints"],
        "after_first_pair_full_coverage": after_pair["full_coverage"],
        "after_first_pair_fraction": after_pair["fraction"],
        "after_first_pair_eligible": after_pair["eligible"],
        "after_first_pair_unavailable_reason": after_pair["unavailable_reason"],
        "no_later_dip": no_later_dip,
        "no_later_dip_eligible": no_later_dip_eligible,
        "no_later_dip_unavailable_reason": no_later_dip_reason,
        "next_ten_window_start_step": next_ten["window_start_step"],
        "next_ten_window_end_step": next_ten["window_end_step"],
        "next_ten_hits": next_ten["hits"],
        "next_ten_denominator": next_ten["denominator"],
        "next_ten_observed_checkpoints": next_ten["observed_checkpoints"],
        "next_ten_expected_checkpoints": next_ten["expected_checkpoints"],
        "next_ten_fraction": next_ten["fraction"],
        "next_ten_eligible": next_ten["eligible"],
        "next_ten_unavailable_reason": next_ten["unavailable_reason"],
        "final_five_window_start_step": final_five["window_start_step"],
        "final_five_window_end_step": final_five["window_end_step"],
        "final_five_hits": final_five["hits"],
        "final_five_denominator": final_five["denominator"],
        "final_five_observed_checkpoints": final_five["observed_checkpoints"],
        "final_five_expected_checkpoints": final_five["expected_checkpoints"],
        "final_five_fraction": final_five["fraction"],
        "final_five_eligible": final_five["eligible"],
        "final_five_unavailable_reason": final_five["unavailable_reason"],
    }


def _aggregate_event_across_seeds(
    seed_records: list[dict], step_key: str, status_key: str
) -> dict:
    """Aggregate one threshold event across seeds using the existing censored median (04-summary-metrics §3)."""
    total = len(seed_records)
    reached = sum(1 for r in seed_records if r[status_key] == "observed")
    unreached = sum(1 for r in seed_records if r[status_key] == "unreached_by_budget")
    incomplete = sum(1 for r in seed_records if r[status_key] == "incomplete_coverage")

    if total == 0:
        median_step = None
        reason = "no_seeds"
    elif incomplete > 0:
        # Flag partial coverage separately so unfinished runs are never treated as completed failures.
        median_step = None
        reason = "incomplete_coverage"
    else:
        raw_median = _censored_median([r[step_key] for r in seed_records])
        median_step = _as_step_number(raw_median)
        reason = None if median_step is not None else "fewer_than_half_reached"

    return {
        "median_step": median_step,
        "reached_seeds": int(reached),
        "unreached_seeds": int(unreached),
        "incomplete_coverage_seeds": int(incomplete),
        "total_seeds": int(total),
        "median_unavailable_reason": reason,
    }


def _build_method_threshold_record(
    method: str, cutoff: int, seed_records: list[dict]
) -> dict:
    """Build one flat `method_thresholds` record for method × cutoff (04-summary-metrics §1, §3)."""
    total_seeds = len(seed_records)
    incomplete_runs = sum(1 for r in seed_records if not r["run_is_complete"])

    event_specs = (
        ("first_hit", "first_hit_step", "first_hit_status"),
        ("first_pair", "first_pair_step", "first_pair_status"),
        ("first_five", "first_five_step", "first_five_status"),
        ("uninterrupted", "uninterrupted_start_step", "uninterrupted_status"),
    )
    record: dict = {
        "method": method,
        "cutoff_numerator": int(cutoff),
        "layout_denominator": REQUIRED_SWEEP_LAYOUTS,
        "cutoff_fraction": float(cutoff / float(REQUIRED_SWEEP_LAYOUTS)),
        "total_seeds": int(total_seeds),
        "complete_run_seeds": int(total_seeds - incomplete_runs),
        "incomplete_run_seeds": int(incomplete_runs),
    }

    for event_name, step_key, status_key in event_specs:
        agg = _aggregate_event_across_seeds(seed_records, step_key, status_key)
        record[f"{event_name}_median_step"] = agg["median_step"]
        record[f"{event_name}_reached_seeds"] = agg["reached_seeds"]
        record[f"{event_name}_unreached_seeds"] = agg["unreached_seeds"]
        record[f"{event_name}_incomplete_coverage_seeds"] = agg[
            "incomplete_coverage_seeds"
        ]
        record[f"{event_name}_median_unavailable_reason"] = agg[
            "median_unavailable_reason"
        ]

    # Equal-seed arithmetic mean for each follow-up window.
    for prefix in ("after_first_hit", "after_first_pair", "next_ten", "final_five"):
        vals = [
            r[f"{prefix}_fraction"]
            for r in seed_records
            if r[f"{prefix}_eligible"] and r[f"{prefix}_fraction"] is not None
        ]
        record[f"{prefix}_mean_fraction"] = (
            float(statistics.fmean(vals)) if vals else None
        )
        record[f"{prefix}_eligible_seeds"] = int(len(vals))
        record[f"{prefix}_total_seeds"] = int(total_seeds)
        record[f"{prefix}_unavailable_reason"] = (
            None if vals else "no_eligible_seeds"
        )

    # No-later-dip counts after confirmation.
    no_dip_seeds = sum(1 for r in seed_records if r["no_later_dip"] is True)
    dip_seeds = sum(1 for r in seed_records if r["no_later_dip"] is False)
    no_dip_eligible = no_dip_seeds + dip_seeds
    record["no_later_dip_seeds"] = int(no_dip_seeds)
    record["later_dip_seeds"] = int(dip_seeds)
    record["no_later_dip_eligible_seeds"] = int(no_dip_eligible)
    record["no_later_dip_total_seeds"] = int(total_seeds)
    record["no_later_dip_rate"] = (
        float(no_dip_seeds / float(no_dip_eligible)) if no_dip_eligible > 0 else None
    )
    record["no_later_dip_unavailable_reason"] = (
        None if no_dip_eligible > 0 else "no_eligible_seeds"
    )
    return record


def _build_paired_event_summary(
    iql_seed_map: dict[int, tuple[int | None, str]],
    fp_seed_map: dict[int, tuple[int | None, str]],
    iql_method_median: int | float | None,
    fp_method_median: int | float | None,
    *,
    extra_fields: dict | None = None,
) -> dict:
    """Build matched IQL-FP minus IQL paired event comparison (04-summary-metrics §3-4)."""
    all_seeds = sorted(set(iql_seed_map.keys()) | set(fp_seed_map.keys()))
    matched_seeds = sorted(set(iql_seed_map.keys()) & set(fp_seed_map.keys()))
    unmatched_iql_only = sorted(set(iql_seed_map.keys()) - set(fp_seed_map.keys()))
    unmatched_fp_only = sorted(set(fp_seed_map.keys()) - set(iql_seed_map.keys()))

    per_seed: dict[str, dict] = {}
    paired_diffs: list[int] = []
    iql_fp_earlier = 0
    iql_earlier = 0
    tied = 0
    only_iql_reached = 0
    only_iql_fp_reached = 0
    neither_reached = 0
    missing_or_incomplete = 0

    for seed in all_seeds:
        in_iql = seed in iql_seed_map
        in_fp = seed in fp_seed_map
        iql_step, iql_status = iql_seed_map[seed] if in_iql else (None, "missing_seed")
        fp_step, fp_status = fp_seed_map[seed] if in_fp else (None, "missing_seed")

        diff: int | None = None
        if not in_iql or not in_fp:
            outcome = "missing_seed"
            missing_or_incomplete += 1
        elif iql_status == "incomplete_coverage" or fp_status == "incomplete_coverage":
            outcome = "incomplete_coverage"
            missing_or_incomplete += 1
        elif iql_step is not None and fp_step is not None:
            diff = int(fp_step - iql_step)
            paired_diffs.append(diff)
            if diff < 0:
                outcome = "iql_fp_earlier"
                iql_fp_earlier += 1
            elif diff > 0:
                outcome = "iql_earlier"
                iql_earlier += 1
            else:
                outcome = "tied"
                tied += 1
        elif iql_step is not None and fp_step is None:
            outcome = "only_iql_reached"
            only_iql_reached += 1
        elif iql_step is None and fp_step is not None:
            outcome = "only_iql_fp_reached"
            only_iql_fp_reached += 1
        else:
            outcome = "neither_reached"
            neither_reached += 1

        per_seed[str(seed)] = {
            "training_seed": int(seed),
            "iql_step": iql_step,
            "iql_fp_step": fp_step,
            "diff_fp_minus_iql": diff,
            "outcome": outcome,
            "iql_status": iql_status,
            "iql_fp_status": fp_status,
        }

    median_paired_diff = (
        _as_step_number(statistics.median(paired_diffs)) if paired_diffs else None
    )
    median_paired_reason = None if paired_diffs else "no_doubly_observed_pairs"

    if iql_method_median is not None and fp_method_median is not None:
        method_median_diff = _as_step_number(fp_method_median - iql_method_median)
        method_median_diff_reason = None
    elif iql_method_median is None and fp_method_median is None:
        method_median_diff = None
        method_median_diff_reason = "both_method_medians_unavailable"
    elif iql_method_median is None:
        method_median_diff = None
        method_median_diff_reason = "iql_method_median_unavailable"
    else:
        method_median_diff = None
        method_median_diff_reason = "iql_fp_method_median_unavailable"

    payload: dict = {}
    if extra_fields:
        payload.update(extra_fields)
    payload.update(
        {
            "difference_direction": "iql_fp_minus_iql",
            "units": "env_steps",
            "matched_seeds": matched_seeds,
            "unmatched_iql_only_seeds": unmatched_iql_only,
            "unmatched_iql_fp_only_seeds": unmatched_fp_only,
            "doubly_observed_pairs": int(len(paired_diffs)),
            "iql_fp_earlier_count": int(iql_fp_earlier),
            "iql_earlier_count": int(iql_earlier),
            "tied_count": int(tied),
            "only_iql_reached_count": int(only_iql_reached),
            "only_iql_fp_reached_count": int(only_iql_fp_reached),
            "only_one_reached_count": int(only_iql_reached + only_iql_fp_reached),
            "neither_reached_count": int(neither_reached),
            "missing_or_incomplete_count": int(missing_or_incomplete),
            "median_paired_diff_fp_minus_iql": median_paired_diff,
            "median_paired_diff_denominator": int(len(paired_diffs)),
            "median_paired_diff_unavailable_reason": median_paired_reason,
            "iql_method_median_step": iql_method_median,
            "iql_fp_method_median_step": fp_method_median,
            "method_median_diff_fp_minus_iql": method_median_diff,
            "method_median_diff_unavailable_reason": method_median_diff_reason,
            "per_seed": per_seed,
        }
    )
    return payload


def _build_paired_reversal_record(
    cutoff: int,
    iql_by_seed: dict[int, dict],
    fp_by_seed: dict[int, dict],
) -> dict:
    """Count matched-seed ordering reversals between first_pair and uninterrupted (04-summary-metrics §3)."""
    matched_seeds = sorted(set(iql_by_seed.keys()) & set(fp_by_seed.keys()))
    all_four_observed = 0
    iql_pair_fp_unint = 0
    fp_pair_iql_unint = 0
    consistent_iql = 0
    consistent_fp = 0
    tied_on_either = 0
    per_seed: dict[str, dict] = {}

    for seed in matched_seeds:
        iql_r = iql_by_seed[seed]
        fp_r = fp_by_seed[seed]
        iql_pair = iql_r["first_pair_step"]
        fp_pair = fp_r["first_pair_step"]
        iql_unint = iql_r["uninterrupted_start_step"]
        fp_unint = fp_r["uninterrupted_start_step"]

        all_four = (
            iql_pair is not None
            and fp_pair is not None
            and iql_unint is not None
            and fp_unint is not None
        )
        if not all_four:
            category = "incomplete_or_unobserved"
            pair_diff = (
                int(fp_pair - iql_pair)
                if iql_pair is not None and fp_pair is not None
                else None
            )
            unint_diff = (
                int(fp_unint - iql_unint)
                if iql_unint is not None and fp_unint is not None
                else None
            )
        else:
            all_four_observed += 1
            pair_diff = int(fp_pair - iql_pair)
            unint_diff = int(fp_unint - iql_unint)
            if pair_diff == 0 or unint_diff == 0:
                category = "tied_on_at_least_one"
                tied_on_either += 1
            elif pair_diff > 0 and unint_diff < 0:
                category = "iql_earlier_pair_fp_earlier_uninterrupted"
                iql_pair_fp_unint += 1
            elif pair_diff < 0 and unint_diff > 0:
                category = "fp_earlier_pair_iql_earlier_uninterrupted"
                fp_pair_iql_unint += 1
            elif pair_diff > 0 and unint_diff > 0:
                category = "consistent_iql_earlier"
                consistent_iql += 1
            else:
                category = "consistent_fp_earlier"
                consistent_fp += 1

        per_seed[str(seed)] = {
            "training_seed": int(seed),
            "iql_first_pair_step": iql_pair,
            "iql_fp_first_pair_step": fp_pair,
            "first_pair_diff_fp_minus_iql": pair_diff,
            "iql_uninterrupted_start_step": iql_unint,
            "iql_fp_uninterrupted_start_step": fp_unint,
            "uninterrupted_diff_fp_minus_iql": unint_diff,
            "all_four_observed": bool(all_four),
            "classification": category,
        }

    return {
        "cutoff_numerator": int(cutoff),
        "layout_denominator": REQUIRED_SWEEP_LAYOUTS,
        "cutoff_fraction": float(cutoff / float(REQUIRED_SWEEP_LAYOUTS)),
        "difference_direction": "iql_fp_minus_iql",
        "matched_seeds": matched_seeds,
        "all_four_observed_seeds": int(all_four_observed),
        "iql_earlier_first_pair_fp_earlier_uninterrupted_count": int(iql_pair_fp_unint),
        "iql_fp_earlier_first_pair_iql_earlier_uninterrupted_count": int(
            fp_pair_iql_unint
        ),
        "consistent_iql_earlier_count": int(consistent_iql),
        "consistent_iql_fp_earlier_count": int(consistent_fp),
        "tied_on_at_least_one_count": int(tied_on_either),
        "per_seed": per_seed,
    }


def _build_late_pickup_summary(
    seed_contexts_by_method: dict[str, dict[int, dict]],
    late_window_checkpoints: int,
) -> dict:
    """Average per-seed late pickup means and percentage-point ranges across complete final-five seeds (04-summary-metrics §4)."""
    methods_out: dict[str, dict] = {}
    for method in sorted(seed_contexts_by_method.keys()):
        seed_ctxs = seed_contexts_by_method[method]
        means: list[float] = []
        ranges_pp: list[float] = []
        ranges_frac: list[float] = []
        per_seed: dict[str, dict] = {}

        for seed in sorted(seed_ctxs.keys()):
            ctx = seed_ctxs[seed]
            explicit_budget = ctx["explicit_budget"]
            interval = ctx["seed_interval"]
            counts = _steps_in_explicit_budget(ctx["pickup_counts"], explicit_budget)
            ff = _compute_final_five_followup(
                counts,
                interval=interval,
                cutoff=0,
                explicit_budget=explicit_budget,
                window_length=late_window_checkpoints,
            )
            late = ctx["late_joint_pickup_rate"]
            # Require the exact final `late_window_checkpoints` scheduled checkpoints through budget.
            expected_window = (
                list(
                    range(
                        ff["window_start_step"],
                        ff["window_end_step"] + 1,
                        interval,
                    )
                )
                if ff["eligible"]
                else []
            )
            if ff["eligible"]:
                window_rates = [ctx["pickup_rates"][s] for s in expected_window]
                seed_mean = float(statistics.fmean(window_rates))
                seed_range = float(max(window_rates) - min(window_rates))
                seed_range_pp = seed_range * 100.0
                # Use existing per-seed values when they cover the exact same scheduled window.
                if late.get("checkpoints") == expected_window:
                    seed_mean = float(late["mean"])
                    seed_range = float(late["range"])
                    seed_range_pp = float(late["range_percentage_points"])
                means.append(seed_mean)
                ranges_frac.append(seed_range)
                ranges_pp.append(seed_range_pp)
                per_seed[str(seed)] = {
                    "eligible": True,
                    "mean_pickup_rate": seed_mean,
                    "range": seed_range,
                    "range_percentage_points": seed_range_pp,
                    "unavailable_reason": None,
                }
            else:
                per_seed[str(seed)] = {
                    "eligible": False,
                    "mean_pickup_rate": None,
                    "range": None,
                    "range_percentage_points": None,
                    "unavailable_reason": ff["unavailable_reason"],
                }

        total_seeds = len(seed_ctxs)
        methods_out[method] = {
            "mean_late_pickup_rate": float(statistics.fmean(means)) if means else None,
            "mean_late_pickup_range": (
                float(statistics.fmean(ranges_frac)) if ranges_frac else None
            ),
            "mean_late_pickup_range_percentage_points": (
                float(statistics.fmean(ranges_pp)) if ranges_pp else None
            ),
            "contributing_seeds": int(len(means)),
            "total_seeds": int(total_seeds),
            "unavailable_reason": None if means else "no_eligible_seeds",
            "seeds": per_seed,
        }

    return {
        "window_checkpoints": int(late_window_checkpoints),
        "units": {
            "mean_late_pickup_rate": "fraction",
            "mean_late_pickup_range": "fraction",
            "mean_late_pickup_range_percentage_points": "percentage_points",
        },
        "methods": methods_out,
    }


def _build_reliable_full_clear(
    seed_contexts_by_method: dict[str, dict[int, dict]],
    *,
    episodes_per_checkpoint: int,
    threshold_fraction: float,
    consecutive_checkpoints: int,
) -> dict:
    """Compute per-checkpoint full-clear series, 24/32 two-checkpoint rule, and exact final-budget counts (04-summary-metrics §4)."""
    cutoff_numerator = (
        24 if episodes_per_checkpoint == REQUIRED_SWEEP_LAYOUTS else None
    )
    methods_out: dict[str, dict] = {}
    seed_event_maps: dict[str, dict[int, tuple[int | None, str]]] = {}

    for method in sorted(seed_contexts_by_method.keys()):
        seed_ctxs = seed_contexts_by_method[method]
        seeds_out: dict[str, dict] = {}
        event_records: list[dict] = []
        event_map: dict[int, tuple[int | None, str]] = {}

        all_steps: set[int] = set()
        budget_pickup_sum = 0
        budget_fc_sum = 0
        budget_denom_sum = 0
        budget_contributing = 0

        for seed in sorted(seed_ctxs.keys()):
            ctx = seed_ctxs[seed]
            explicit_budget = ctx["explicit_budget"]
            interval = ctx["seed_interval"]
            run_complete = ctx["explicit_run_complete"]
            fc_counts = _steps_in_explicit_budget(
                ctx["full_clear_counts"], explicit_budget
            )
            fc_rates = _steps_in_explicit_budget(
                ctx["full_clear_rates"], explicit_budget
            )
            pickup_counts = _steps_in_explicit_budget(
                ctx["pickup_counts"], explicit_budget
            )
            all_steps.update(fc_rates.keys())

            ordered_fc = sorted(fc_rates.items())
            step = compute_steps_to_reliable_cooperation(
                ordered_fc,
                checkpoint_interval=interval,
                threshold_fraction=threshold_fraction,
                consecutive_checkpoints=consecutive_checkpoints,
            )
            confirm = (
                int(step + (consecutive_checkpoints - 1) * interval)
                if step is not None
                else None
            )
            if step is not None:
                status = "observed"
                reason = None
            elif run_complete:
                status = "unreached_by_budget"
                reason = "unreached_by_budget"
            else:
                status = "incomplete_coverage"
                reason = (
                    "missing_budget"
                    if explicit_budget is None
                    else "incomplete_checkpoint_coverage"
                )

            budget_complete = (
                explicit_budget is not None
                and explicit_budget in pickup_counts
                and explicit_budget in fc_counts
            )
            if budget_complete:
                b_pickups = int(pickup_counts[explicit_budget])
                b_fc = int(fc_counts[explicit_budget])
                b_denom = int(episodes_per_checkpoint)
                budget_pickup_sum += b_pickups
                budget_fc_sum += b_fc
                budget_denom_sum += b_denom
                budget_contributing += 1
                budget_reason = None
            else:
                b_pickups = None
                b_fc = None
                b_denom = None
                budget_reason = (
                    "missing_budget"
                    if explicit_budget is None
                    else "missing_or_incomplete_budget_checkpoint"
                )

            seeds_out[str(seed)] = {
                "training_seed": int(seed),
                "budget_env_steps": explicit_budget,
                "checkpoint_full_clear_counts": fc_counts,
                "checkpoint_full_clear_rates": fc_rates,
                "steps_to_reliable_full_clear": step,
                "confirmation_step": confirm,
                "status": status,
                "unavailable_reason": reason,
                "final_budget_complete": bool(budget_complete),
                "final_budget_pickup_count": b_pickups,
                "final_budget_full_clear_count": b_fc,
                "final_budget_episode_denominator": b_denom,
                "final_budget_unavailable_reason": budget_reason,
            }
            event_records.append({"step": step, "status": status})
            event_map[seed] = (step, status)

        seed_event_maps[method] = event_map
        agg = _aggregate_event_across_seeds(event_records, "step", "status")

        checkpoint_mean_fc: dict[int, float] = {}
        for s in sorted(all_steps):
            vals = [
                seeds_out[str(seed)]["checkpoint_full_clear_rates"][s]
                for seed in sorted(seed_ctxs.keys())
                if s in seeds_out[str(seed)]["checkpoint_full_clear_rates"]
            ]
            checkpoint_mean_fc[s] = float(statistics.fmean(vals))

        methods_out[method] = {
            "checkpoint_mean_full_clear_rates": checkpoint_mean_fc,
            "median_steps_to_reliable_full_clear": agg["median_step"],
            "reached_seeds": agg["reached_seeds"],
            "unreached_seeds": agg["unreached_seeds"],
            "incomplete_coverage_seeds": agg["incomplete_coverage_seeds"],
            "total_seeds": agg["total_seeds"],
            "median_unavailable_reason": agg["median_unavailable_reason"],
            "final_budget_counts": {
                "pickup_numerator": int(budget_pickup_sum)
                if budget_contributing > 0
                else None,
                "full_clear_numerator": int(budget_fc_sum)
                if budget_contributing > 0
                else None,
                "episode_denominator": int(budget_denom_sum)
                if budget_contributing > 0
                else None,
                "pickup_rate": (
                    float(budget_pickup_sum / float(budget_denom_sum))
                    if budget_denom_sum > 0
                    else None
                ),
                "full_clear_rate": (
                    float(budget_fc_sum / float(budget_denom_sum))
                    if budget_denom_sum > 0
                    else None
                ),
                "contributing_seeds": int(budget_contributing),
                "total_seeds": int(len(seed_ctxs)),
                "unavailable_reason": (
                    None
                    if budget_contributing > 0
                    else "no_seeds_complete_at_budget"
                ),
            },
            "seeds": seeds_out,
        }

    iql_median = methods_out.get("iql", {}).get("median_steps_to_reliable_full_clear")
    fp_median = methods_out.get("iql_fp", {}).get("median_steps_to_reliable_full_clear")
    matched = _build_paired_event_summary(
        seed_event_maps.get("iql", {}),
        seed_event_maps.get("iql_fp", {}),
        iql_median,
        fp_median,
        extra_fields={
            "event": "reliable_full_clear",
            "cutoff_numerator": cutoff_numerator,
            "layout_denominator": int(episodes_per_checkpoint),
            "cutoff_fraction": float(threshold_fraction),
            "consecutive_checkpoints": int(consecutive_checkpoints),
        },
    )

    return {
        "cutoff_numerator": cutoff_numerator,
        "layout_denominator": int(episodes_per_checkpoint),
        "cutoff_fraction": float(threshold_fraction),
        "consecutive_checkpoints": int(consecutive_checkpoints),
        "units": {"steps": "env_steps", "rates": "fraction"},
        "methods": methods_out,
        "matched_iql_comparison": matched,
    }


def _build_early_pickup_auc(
    seed_contexts_by_method: dict[str, dict[int, dict]],
    window_end_env_steps: int,
) -> dict:
    """Integrate normalized pickup-rate AUC from step 0 through epsilon-anneal end (04-summary-metrics §4)."""
    methods_out: dict[str, dict] = {}
    for method in sorted(seed_contexts_by_method.keys()):
        seed_ctxs = seed_contexts_by_method[method]
        aucs: list[float] = []
        seeds_out: dict[str, dict] = {}

        for seed in sorted(seed_ctxs.keys()):
            ctx = seed_ctxs[seed]
            interval = ctx["seed_interval"]
            explicit_budget = ctx["explicit_budget"]
            rates = _steps_in_explicit_budget(ctx["pickup_rates"], explicit_budget)

            if window_end_env_steps <= 0 or interval <= 0:
                eligible = False
                auc_val = None
                expected_steps = []
                observed_count = 0
                reason = "invalid_window_or_interval"
            elif window_end_env_steps % interval != 0:
                eligible = False
                auc_val = None
                expected_steps = []
                observed_count = 0
                reason = "window_end_not_aligned_with_checkpoint_interval"
            elif explicit_budget is not None and window_end_env_steps > explicit_budget:
                expected_steps = list(range(0, window_end_env_steps + 1, interval))
                observed_count = sum(1 for s in expected_steps if s in rates)
                eligible = False
                auc_val = None
                reason = "window_exceeds_budget"
            else:
                expected_steps = list(range(0, window_end_env_steps + 1, interval))
                observed_steps = [s for s in expected_steps if s in rates]
                observed_count = len(observed_steps)
                if observed_count == len(expected_steps) and len(expected_steps) >= 2:
                    window_points = [(s, rates[s]) for s in expected_steps]
                    auc_val = compute_normalized_pickup_auc(
                        window_points, budget_env_steps=window_end_env_steps
                    )
                    eligible = auc_val is not None
                    reason = None if eligible else "invalid_window_duration"
                    if eligible and auc_val is not None:
                        aucs.append(auc_val)
                else:
                    eligible = False
                    auc_val = None
                    reason = "incomplete_early_window"

            seeds_out[str(seed)] = {
                "training_seed": int(seed),
                "early_pickup_auc": auc_val,
                "eligible": bool(eligible),
                "observed_checkpoints": int(observed_count),
                "expected_checkpoints": int(len(expected_steps)),
                "unavailable_reason": reason,
            }

        methods_out[method] = {
            "mean_early_pickup_auc": float(statistics.fmean(aucs)) if aucs else None,
            "contributing_seeds": int(len(aucs)),
            "total_seeds": int(len(seed_ctxs)),
            "unavailable_reason": None if aucs else "no_eligible_seeds",
            "seeds": seeds_out,
        }

    # Also compute matched-seed early AUC difference (iql_fp - iql) for convenience.
    iql_seeds = methods_out.get("iql", {}).get("seeds", {})
    fp_seeds = methods_out.get("iql_fp", {}).get("seeds", {})
    matched_seeds = sorted(int(s) for s in (set(iql_seeds) & set(fp_seeds)))
    per_seed_diff: dict[str, dict] = {}
    diffs: list[float] = []
    for seed in matched_seeds:
        k = str(seed)
        a_iql = iql_seeds[k]["early_pickup_auc"]
        a_fp = fp_seeds[k]["early_pickup_auc"]
        d = float(a_fp - a_iql) if a_iql is not None and a_fp is not None else None
        if d is not None:
            diffs.append(d)
        per_seed_diff[k] = {
            "iql_early_pickup_auc": a_iql,
            "iql_fp_early_pickup_auc": a_fp,
            "diff_fp_minus_iql": d,
        }

    return {
        "window_start_env_steps": 0,
        "window_end_env_steps": int(window_end_env_steps),
        "units": "fraction",
        "difference_direction": "iql_fp_minus_iql",
        "methods": methods_out,
        "matched_iql_comparison": {
            "matched_seeds": matched_seeds,
            "mean_diff_fp_minus_iql": float(statistics.fmean(diffs)) if diffs else None,
            "contributing_pairs": int(len(diffs)),
            "per_seed": per_seed_diff,
        },
    }


def _summarize_scripted_policy_data(
    payload: dict | list, source_path: str | None = None
) -> dict:
    """Summarize optional scripted-policy episode_data records by policy (04-summary-metrics §4)."""
    episode_data = payload["episode_data"] if isinstance(payload, dict) and "episode_data" in payload else payload
    grouped: dict[str, list[dict]] = defaultdict(list)

    if isinstance(episode_data, dict):
        for policy, records in episode_data.items():
            grouped[str(policy)].extend(records)
    elif isinstance(episode_data, list):
        for rec in episode_data:
            policy = str(
                rec.get("policy") or rec.get("policy_name") or rec.get("method") or "unknown"
            )
            grouped[policy].append(rec)
    else:
        raise ValueError("Scripted-policy JSON episode_data must be a dict or list.")

    policies_out: dict[str, dict] = {}
    for policy in sorted(grouped.keys()):
        episodes = grouped[policy]
        n_ep = len(episodes)
        with_pickup = 0
        with_two_pickups = 0
        full_clears = 0
        by_step_10 = 0

        for ep in episodes:
            pickup_steps = ep.get("pickup_steps")
            if isinstance(pickup_steps, list):
                n_pickups = len(pickup_steps)
                first_step = min(pickup_steps) if pickup_steps else None
            else:
                n_pickups = int(ep.get("pickups", ep.get("food_collected", 0)))
                first_step = ep.get("first_pickup_step")

            if n_pickups >= 1:
                with_pickup += 1
            if n_pickups >= 2:
                with_two_pickups += 1

            food_spawned = ep.get("food_spawned", ep.get("initial_food_count"))
            if food_spawned is not None and int(food_spawned) > 0:
                if "food_remaining" in ep:
                    if int(ep["food_remaining"]) == 0:
                        full_clears += 1
                elif "food_collected" in ep:
                    if int(ep["food_collected"]) >= int(food_spawned):
                        full_clears += 1
                elif n_pickups >= int(food_spawned):
                    full_clears += 1

            if first_step is not None and int(first_step) <= 10:
                by_step_10 += 1

        denom = float(n_ep)
        policies_out[policy] = {
            "episodes": int(n_ep),
            "pickup_episodes": int(with_pickup),
            "pickup_rate": float(with_pickup / denom) if n_ep > 0 else None,
            "two_pickup_episodes": int(with_two_pickups),
            "two_pickup_rate": float(with_two_pickups / denom) if n_ep > 0 else None,
            "full_clear_episodes": int(full_clears),
            "full_clear_rate": float(full_clears / denom) if n_ep > 0 else None,
            "first_pickup_by_step_10_episodes": int(by_step_10),
            "first_pickup_by_step_10_rate": (
                float(by_step_10 / denom) if n_ep > 0 else None
            ),
        }

    return {
        "included": True,
        "source_path": source_path,
        "observation_unit": "repeat_x_layout_episode",
        "policies": policies_out,
    }


def _build_post_production_summary(
    seed_contexts_by_method: dict[str, dict[int, dict]],
    *,
    episodes_per_checkpoint: int,
    checkpoint_interval: int,
    budget_env_steps: int | None,
    threshold_fraction: float,
    consecutive_checkpoints: int,
    late_window_checkpoints: int,
    early_auc_end_env_steps: int,
    scripted_policy_data: dict | list | None = None,
    scripted_policy_source: str | None = None,
) -> dict:
    """Build the plot-ready `post_production` analysis section from validated per-seed data (04-summary-metrics)."""
    sweep_applicable = episodes_per_checkpoint == REQUIRED_SWEEP_LAYOUTS
    sweep_inapplicable_reason = (
        None
        if sweep_applicable
        else f"threshold_sweep_requires_{REQUIRED_SWEEP_LAYOUTS}_layouts_got_{episodes_per_checkpoint}"
    )

    # Collect observed explicit budgets/intervals across seeds for metadata transparency.
    observed_budgets = sorted(
        {
            ctx["explicit_budget"]
            for m_ctxs in seed_contexts_by_method.values()
            for ctx in m_ctxs.values()
            if ctx["explicit_budget"] is not None
        }
    )
    observed_intervals = sorted(
        {
            ctx["seed_interval"]
            for m_ctxs in seed_contexts_by_method.values()
            for ctx in m_ctxs.values()
        }
    )
    meta_budget = (
        observed_budgets[0]
        if len(observed_budgets) == 1
        else (budget_env_steps if not observed_budgets else observed_budgets)
    )
    meta_interval = (
        observed_intervals[0]
        if len(observed_intervals) == 1
        else (checkpoint_interval if not observed_intervals else observed_intervals)
    )

    seed_thresholds: list[dict] = []
    method_thresholds: list[dict] = []
    paired_thresholds: list[dict] = []
    paired_reversals: list[dict] = []

    if sweep_applicable:
        seed_records_by_method_cutoff: dict[tuple[str, int], list[dict]] = defaultdict(list)
        seed_record_lookup: dict[tuple[str, int, int], dict] = {}

        for method in sorted(seed_contexts_by_method.keys()):
            for seed in sorted(seed_contexts_by_method[method].keys()):
                ctx = seed_contexts_by_method[method][seed]
                for cutoff in POST_PRODUCTION_CUTOFFS:
                    rec = _build_seed_threshold_record(
                        ctx, cutoff, late_window_checkpoints=late_window_checkpoints
                    )
                    seed_thresholds.append(rec)
                    seed_records_by_method_cutoff[(method, cutoff)].append(rec)
                    seed_record_lookup[(method, cutoff, seed)] = rec

        method_record_lookup: dict[tuple[str, int], dict] = {}
        for method in sorted(seed_contexts_by_method.keys()):
            for cutoff in POST_PRODUCTION_CUTOFFS:
                m_rec = _build_method_threshold_record(
                    method,
                    cutoff,
                    seed_records_by_method_cutoff[(method, cutoff)],
                )
                method_thresholds.append(m_rec)
                method_record_lookup[(method, cutoff)] = m_rec

        event_field_map = (
            ("first_hit", "first_hit_step", "first_hit_status", "first_hit_median_step"),
            (
                "first_pair",
                "first_pair_step",
                "first_pair_status",
                "first_pair_median_step",
            ),
            (
                "first_five",
                "first_five_step",
                "first_five_status",
                "first_five_median_step",
            ),
            (
                "uninterrupted",
                "uninterrupted_start_step",
                "uninterrupted_status",
                "uninterrupted_median_step",
            ),
        )
        iql_seeds = sorted(seed_contexts_by_method.get("iql", {}).keys())
        fp_seeds = sorted(seed_contexts_by_method.get("iql_fp", {}).keys())

        for cutoff in POST_PRODUCTION_CUTOFFS:
            for event_name, step_key, status_key, med_key in event_field_map:
                iql_map = {
                    s: (
                        seed_record_lookup[("iql", cutoff, s)][step_key],
                        seed_record_lookup[("iql", cutoff, s)][status_key],
                    )
                    for s in iql_seeds
                }
                fp_map = {
                    s: (
                        seed_record_lookup[("iql_fp", cutoff, s)][step_key],
                        seed_record_lookup[("iql_fp", cutoff, s)][status_key],
                    )
                    for s in fp_seeds
                }
                iql_med = (
                    method_record_lookup[("iql", cutoff)][med_key]
                    if ("iql", cutoff) in method_record_lookup
                    else None
                )
                fp_med = (
                    method_record_lookup[("iql_fp", cutoff)][med_key]
                    if ("iql_fp", cutoff) in method_record_lookup
                    else None
                )
                paired_thresholds.append(
                    _build_paired_event_summary(
                        iql_map,
                        fp_map,
                        iql_med,
                        fp_med,
                        extra_fields={
                            "cutoff_numerator": int(cutoff),
                            "layout_denominator": REQUIRED_SWEEP_LAYOUTS,
                            "cutoff_fraction": float(
                                cutoff / float(REQUIRED_SWEEP_LAYOUTS)
                            ),
                            "event": event_name,
                        },
                    )
                )

            paired_reversals.append(
                _build_paired_reversal_record(
                    cutoff,
                    {s: seed_record_lookup[("iql", cutoff, s)] for s in iql_seeds},
                    {s: seed_record_lookup[("iql_fp", cutoff, s)] for s in fp_seeds},
                )
            )

    late_pickup_summary = _build_late_pickup_summary(
        seed_contexts_by_method,
        late_window_checkpoints=late_window_checkpoints,
    )
    reliable_full_clear = _build_reliable_full_clear(
        seed_contexts_by_method,
        episodes_per_checkpoint=episodes_per_checkpoint,
        threshold_fraction=threshold_fraction,
        consecutive_checkpoints=consecutive_checkpoints,
    )
    early_pickup_auc = _build_early_pickup_auc(
        seed_contexts_by_method,
        window_end_env_steps=early_auc_end_env_steps,
    )

    out = {
        "metadata": {
            "status": "post_production",
            "original_protocol_endpoints": {
                "primary_endpoint": "24/32 two-checkpoint rule in methods.<method>.steps_to_reliable_cooperation",
                "late_stability": "per-seed final-five mean and range in methods.<method>.seeds.<seed>.late_joint_pickup_rate",
            },
            "threshold_sweep_applicable": bool(sweep_applicable),
            "threshold_sweep_inapplicable_reason": sweep_inapplicable_reason,
            "cutoffs": list(POST_PRODUCTION_CUTOFFS) if sweep_applicable else [],
            "layout_denominator": int(episodes_per_checkpoint),
            "budget_env_steps": meta_budget,
            "checkpoint_interval_env_steps": meta_interval,
            "rule_lengths": {
                "first_hit": 1,
                "first_pair": FIRST_PAIR_LENGTH,
                "first_five": FIRST_FIVE_LENGTH,
                "uninterrupted_min_length": UNINTERRUPTED_MIN_LENGTH,
                "next_ten_after_confirmation": NEXT_TEN_WINDOW_LENGTH,
                "final_five": int(late_window_checkpoints),
            },
            "early_auc_window_env_steps": [0, int(early_auc_end_env_steps)],
            "units": {
                "steps": "env_steps",
                "rates": "fraction",
                "auc": "fraction",
                "late_range_percentage_points": "percentage_points",
            },
            "difference_direction": "iql_fp_minus_iql",
        },
        "seed_thresholds": seed_thresholds,
        "method_thresholds": method_thresholds,
        "paired_thresholds": paired_thresholds,
        "paired_reversals": paired_reversals,
        "late_pickup_summary": late_pickup_summary,
        "reliable_full_clear": reliable_full_clear,
        "early_pickup_auc": early_pickup_auc,
    }
    if scripted_policy_data is not None:
        out["scripted_policy_diagnostic"] = _summarize_scripted_policy_data(
            scripted_policy_data, source_path=scripted_policy_source
        )
    else:
        out["scripted_policy_diagnostic"] = {
            "included": False,
            "source_path": None,
            "observation_unit": "repeat_x_layout_episode",
            "policies": {},
        }
    return out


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
    early_auc_end_env_steps: int = DEFAULT_EARLY_AUC_END_ENV_STEPS,
    scripted_policy_data: dict | list | None = None,
    scripted_policy_source: str | None = None,
) -> dict:
    """Group episode rows by method, training seed, and checkpoint and compute all metrics (02-evaluation & 04-summary-metrics)."""
    manifests = manifests or {}

    # Group first by method, training seed, and checkpoint (read rows once).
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
    seed_contexts_by_method: dict[str, dict[int, dict]] = {}
    for method in sorted(grouped.keys()):
        seed_summaries: dict[int, dict] = {}
        seed_contexts_by_method[method] = {}
        for seed in sorted(grouped[method].keys()):
            seed_ctx: dict = {}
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
                seed_context_out=seed_ctx,
            )
            seed_contexts_by_method[method][seed] = seed_ctx
        methods_summary[method] = _summarize_method(
            method=method,
            seed_summaries=seed_summaries,
            first_pickup_deadlines=first_pickup_deadlines,
        )

    post_production = _build_post_production_summary(
        seed_contexts_by_method,
        episodes_per_checkpoint=episodes_per_checkpoint,
        checkpoint_interval=checkpoint_interval,
        budget_env_steps=budget_env_steps,
        threshold_fraction=threshold_fraction,
        consecutive_checkpoints=consecutive_checkpoints,
        late_window_checkpoints=late_window_checkpoints,
        early_auc_end_env_steps=early_auc_end_env_steps,
        scripted_policy_data=scripted_policy_data,
        scripted_policy_source=scripted_policy_source,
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
        "post_production": post_production,
    }


def summarize_directory(
    root: str | Path,
    *,
    budget_env_steps: int | None = None,
    repo_root: Path = REPO_ROOT,
    scripted_policy_path: str | Path | None = None,
) -> dict:
    """Discover completed runs under `root` and produce the study summary dict."""
    defaults = load_evaluation_defaults(repo_root)
    run_dirs = discover_run_dirs(root)
    rows, manifests = load_runs(run_dirs)
    scripted_data = None
    scripted_source = None
    if scripted_policy_path is not None:
        sp_path = Path(scripted_policy_path)
        scripted_data = json.loads(sp_path.read_text(encoding="utf-8"))
        scripted_source = str(sp_path)
    return summarize_rows(
        rows,
        manifests=manifests,
        budget_env_steps=budget_env_steps,
        scripted_policy_data=scripted_data,
        scripted_policy_source=scripted_source,
        **defaults,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize completed LBF evaluation JSONL files and manifests (02-evaluation & 04-summary-metrics)."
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
    parser.add_argument(
        "--scripted-policy-json",
        type=Path,
        default=None,
        help="Optional scripted-policy episode-record JSON for diagnostic counts and rates.",
    )
    args = parser.parse_args(argv)

    summary = summarize_directory(
        args.path,
        budget_env_steps=args.budget,
        scripted_policy_path=args.scripted_policy_json,
    )
    rendered = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
