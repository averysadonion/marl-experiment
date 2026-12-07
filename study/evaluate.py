"""Greedy checkpoint evaluator for cooperative LBF (02-evaluation)."""

from __future__ import annotations

from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
import random
from typing import Callable

import numpy as np
import torch as th


# Required per-episode fields matching [logging].evaluation_episode_fields in configs/experiment.toml.
EVALUATION_EPISODE_FIELDS = (
    "method",
    "training_seed",
    "training_env_steps",
    "evaluation_layout_seed",
    "episode_length",
    "initial_food_count",
    "pickup_steps",
    "food_remaining",
    "undiscounted_team_return",
)


@contextmanager
def _isolated_rng_state():
    """Save and restore Python, NumPy, and PyTorch RNG streams (02-evaluation step 2)."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    th_state = th.random.get_rng_state()
    cuda_states = th.cuda.get_rng_state_all() if th.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        th.random.set_rng_state(th_state)
        if cuda_states is not None:
            th.cuda.set_rng_state_all(cuda_states)


def count_occupied_food_cells(env) -> int:
    """Count occupied food cells directly from LBF's underlying grid field (02-evaluation step 3)."""
    base_env = getattr(env, "_env", env)
    unwrapped = getattr(base_env, "unwrapped", base_env)
    return int((unwrapped.field > 0).sum())


def _create_eval_env(settings: dict, initial_seed: int):
    """Create a separate Gymma LBF environment for greedy evaluation (02-evaluation step 1)."""
    from envs import REGISTRY as env_REGISTRY

    return env_REGISTRY["gymma"](
        key=settings["env_id"],
        time_limit=int(settings["time_limit"]),
        pretrained_wrapper=settings.get("pretrained_wrapper"),
        seed=int(initial_seed),
        common_reward=bool(settings["common_reward"]),
        reward_scalarisation=str(settings["reward_scalarisation"]),
        disable_env_checker=True,
    )


def _strip_derived_scheme_fields(scheme: dict) -> dict:
    """Return a base scheme copy safe for constructing a fresh EpisodeBatch."""
    clean = copy.deepcopy(scheme)
    clean.pop("filled", None)
    clean.pop("actions_onehot", None)
    return clean


def _resolve_checkpoint_epsilon(mac, settings: dict, training_step: int) -> float:
    """Return the training schedule epsilon at the exact checkpoint step (02-evaluation step 2)."""
    if settings.get("training_epsilon") is not None:
        return float(settings["training_epsilon"])
    if hasattr(mac, "action_selector") and hasattr(mac.action_selector, "schedule"):
        return float(mac.action_selector.schedule.eval(training_step))
    start = float(settings["epsilon_start"])
    finish = float(settings["epsilon_finish"])
    anneal = float(settings["epsilon_anneal_time"])
    delta = (start - finish) / anneal
    return float(max(finish, start - delta * float(training_step)))


def rollout_episode(
    env,
    select_actions_fn: Callable[[int, object], list[int]],
    layout_seed: int,
    method: str,
    training_seed: int,
    training_step: int,
) -> dict:
    """Play one seeded LBF episode and record food removals and team return (02-evaluation step 3)."""
    env.reset(seed=int(layout_seed))
    initial_food_count = count_occupied_food_cells(env)
    prev_food_count = initial_food_count
    pickup_steps: list[int] = []
    undiscounted_team_return = 0.0
    episode_length = 0

    episode_limit = int(getattr(env, "episode_limit", 50))
    for step_idx in range(episode_limit):
        actions = select_actions_fn(step_idx, env)
        _, reward, terminated, truncated, _ = env.step(actions)
        episode_length = step_idx + 1
        undiscounted_team_return += float(reward)

        # Record the one-based episode step once per food removed from the field.
        current_food_count = count_occupied_food_cells(env)
        removed = prev_food_count - current_food_count
        if removed > 0:
            pickup_steps.extend([episode_length] * removed)
        prev_food_count = current_food_count

        if terminated or truncated:
            break

    return {
        "method": str(method),
        "training_seed": int(training_seed),
        "training_env_steps": int(training_step),
        "evaluation_layout_seed": int(layout_seed),
        "episode_length": int(episode_length),
        "initial_food_count": int(initial_food_count),
        "pickup_steps": pickup_steps,
        "food_remaining": int(prev_food_count),
        "undiscounted_team_return": float(undiscounted_team_return),
    }


def _play_greedy_episode(
    env,
    eval_mac,
    base_scheme: dict,
    groups: dict,
    preprocess: dict,
    device: str,
    settings: dict,
    training_step: int,
    layout_seed: int,
    training_epsilon: float,
) -> dict:
    """Play one greedy episode using an inference copy of the MAC (02-evaluation step 2)."""
    from components.episode_buffer import EpisodeBatch

    use_fingerprint = bool(settings.get("use_fingerprint", False))
    append_fingerprint_fn = None
    if use_fingerprint:
        from study.fingerprint import append_fingerprint

        append_fingerprint_fn = append_fingerprint

    batch = EpisodeBatch(
        base_scheme,
        groups,
        batch_size=1,
        max_seq_length=int(settings["time_limit"]) + 1,
        preprocess=preprocess,
        device=device,
    )
    eval_mac.init_hidden(batch_size=1)

    def select_greedy_actions(step_idx: int, eval_env) -> list[int]:
        raw_obs = eval_env.get_obs()
        obs = (
            append_fingerprint_fn(raw_obs, int(training_step), training_epsilon)
            if append_fingerprint_fn is not None
            else raw_obs
        )
        batch.update(
            {
                "state": [eval_env.get_state()],
                "avail_actions": [eval_env.get_avail_actions()],
                "obs": [obs],
            },
            ts=step_idx,
        )
        with th.no_grad():
            agent_outs = eval_mac.forward(batch, t=step_idx, test_mode=True)
            avail = batch["avail_actions"][:, step_idx]
            # Use masked argmax directly so evaluation never consumes RNG state.
            masked_q = agent_outs.clone()
            masked_q[avail == 0] = -float("inf")
            chosen = masked_q.argmax(dim=2)
        batch.update({"actions": chosen}, ts=step_idx)
        return [int(a) for a in chosen[0].tolist()]

    return rollout_episode(
        env=env,
        select_actions_fn=select_greedy_actions,
        layout_seed=layout_seed,
        method=settings["method"],
        training_seed=settings["training_seed"],
        training_step=training_step,
    )


def _validate_checkpoint_rows(
    rows: list[dict], layout_seeds: list[int], training_step: int
) -> None:
    """Validate completeness and schema before publishing a checkpoint file (02-evaluation step 4)."""
    expected_seeds = [int(s) for s in layout_seeds]
    if len(rows) != len(expected_seeds):
        raise ValueError(
            f"Expected {len(expected_seeds)} evaluation rows, got {len(rows)}."
        )

    expected_fields = set(EVALUATION_EPISODE_FIELDS)
    for row, expected_seed in zip(rows, expected_seeds):
        if set(row.keys()) != expected_fields:
            raise ValueError(
                f"Evaluation row fields mismatch: expected {sorted(expected_fields)}, got {sorted(row.keys())}."
            )
        if int(row["training_env_steps"]) != int(training_step):
            raise ValueError(
                f"Row training_env_steps {row['training_env_steps']} != {training_step}."
            )
        if int(row["evaluation_layout_seed"]) != expected_seed:
            raise ValueError(
                f"Row layout seed {row['evaluation_layout_seed']} != {expected_seed}."
            )
        initial_food = int(row["initial_food_count"])
        remaining_food = int(row["food_remaining"])
        if remaining_food < 0 or remaining_food > initial_food:
            raise ValueError(
                f"Invalid food counts: initial={initial_food}, remaining={remaining_food}."
            )
        if len(row["pickup_steps"]) != initial_food - remaining_food:
            raise ValueError(
                f"pickup_steps length {len(row['pickup_steps'])} != collected {initial_food - remaining_food}."
            )


def _write_jsonl_atomic(out_path: Path, rows: list[dict]) -> None:
    """Write rows to a temp file and atomically rename to avoid partial/double counts (02-evaluation step 4)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, separators=(",", ":")))
                f.write("\n")
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
        raise


def _clone_inference_mac(mac):
    """Create an isolated inference copy of `mac` without deepcopying non-leaf hidden states (02-evaluation step 2)."""
    eval_mac = copy.copy(mac)
    eval_mac.hidden_states = None
    eval_mac.agent = copy.deepcopy(mac.agent)
    eval_mac.agent.eval()
    return eval_mac


def evaluate_checkpoint(
    mac,
    scheme: dict,
    groups: dict,
    settings: dict,
    training_step: int,
    run_dir: str | Path,
) -> Path:
    """Evaluate a frozen policy on all configured layouts and publish evaluation/<step>.jsonl (02-evaluation steps 1-4)."""
    from components.transforms import OneHot

    layout_seeds = [int(s) for s in settings["layout_seeds"]]
    if not layout_seeds:
        raise ValueError("settings['layout_seeds'] must contain at least one layout seed.")
    if len(set(layout_seeds)) != len(layout_seeds):
        raise ValueError("settings['layout_seeds'] must not contain duplicate layout seeds.")

    base_scheme = _strip_derived_scheme_fields(scheme)
    groups_copy = dict(groups)
    n_actions = int(base_scheme["avail_actions"]["vshape"][0])
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=n_actions)])}
    training_epsilon = _resolve_checkpoint_epsilon(mac, settings, int(training_step))

    with _isolated_rng_state():
        # Clone the agent weights into an isolated controller so training hidden states stay untouched.
        eval_mac = _clone_inference_mac(mac)
        device = str(next(eval_mac.agent.parameters()).device)

        env = _create_eval_env(settings, initial_seed=layout_seeds[0])
        try:
            rows = [
                _play_greedy_episode(
                    env=env,
                    eval_mac=eval_mac,
                    base_scheme=base_scheme,
                    groups=groups_copy,
                    preprocess=preprocess,
                    device=device,
                    settings=settings,
                    training_step=int(training_step),
                    layout_seed=layout_seed,
                    training_epsilon=training_epsilon,
                )
                for layout_seed in layout_seeds
            ]
        finally:
            env.close()

    _validate_checkpoint_rows(rows, layout_seeds, int(training_step))
    out_path = Path(run_dir) / "evaluation" / f"{int(training_step)}.jsonl"
    _write_jsonl_atomic(out_path, rows)
    return out_path
