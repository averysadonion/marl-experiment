"""Verification tests for greedy LBF evaluation and summary metrics (02-evaluation step 6)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace as SN
import unittest

import gymnasium as gym
import numpy as np
import torch as th

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
EPYMARL_SRC = REPO_ROOT / ".upstream" / "epymarl" / "src"

_LOCAL_SPATIALINDEX = REPO_ROOT / ".upstream" / "spatialindex" / "lib"
if not os.environ.get("SPATIALINDEX_C_LIBRARY") and _LOCAL_SPATIALINDEX.is_dir():
    os.environ["SPATIALINDEX_C_LIBRARY"] = str(_LOCAL_SPATIALINDEX)

for p in (str(REPO_ROOT), str(SCRIPTS_DIR), str(EPYMARL_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from study.evaluate import (  # noqa: E402
    EVALUATION_EPISODE_FIELDS,
    evaluate_checkpoint,
    rollout_episode,
)
from study.summarize import (  # noqa: E402
    compute_steps_to_reliable_cooperation,
    summarize_directory,
    summarize_rows,
)


REDUCED_ENV_ID = "lbforaging:Foraging-2s-8x8-2p-2f-coop-v3"


def _make_reduced_gymma(seed: int = 62):
    from envs import REGISTRY

    return REGISTRY["gymma"](
        key=REDUCED_ENV_ID,
        time_limit=50,
        pretrained_wrapper=None,
        seed=seed,
        common_reward=True,
        reward_scalarisation="sum",
        disable_env_checker=True,
    )


def _sample_smoke_actions(seed: int = 62, steps: int = 50) -> list[list[int]]:
    """Sample the same joint action sequence as scripts/smoke_lbf.py."""
    raw = gym.make(REDUCED_ENV_ID, max_episode_steps=steps, disable_env_checker=True)
    try:
        raw.reset(seed=seed)
        raw.action_space.seed(seed)
        return [[int(a) for a in raw.action_space.sample()] for _ in range(steps)]
    finally:
        raw.close()


def _make_mac_and_scheme(obs_extra: int = 0, seed: int = 11):
    from components.episode_buffer import ReplayBuffer
    from components.transforms import OneHot
    from controllers import REGISTRY as mac_REGISTRY

    th.manual_seed(seed)
    env = _make_reduced_gymma(seed=seed)
    try:
        env_info = env.get_env_info()
    finally:
        env.close()

    args = SN(
        n_agents=env_info["n_agents"],
        n_actions=env_info["n_actions"],
        state_shape=env_info["state_shape"],
        agent="rnn",
        use_rnn=True,
        hidden_dim=64,
        agent_output_type="q",
        action_selector="epsilon_greedy",
        epsilon_start=1.0,
        epsilon_finish=0.05,
        epsilon_anneal_time=200_000,
        evaluation_epsilon=0.0,
        obs_agent_id=True,
        obs_last_action=False,
    )
    scheme = {
        "state": {"vshape": env_info["state_shape"]},
        "obs": {"vshape": env_info["obs_shape"] + obs_extra, "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {
            "vshape": (env_info["n_actions"],),
            "group": "agents",
            "dtype": th.int,
        },
        "terminated": {"vshape": (1,), "dtype": th.uint8},
        "reward": {"vshape": (1,)},
    }
    groups = {"agents": args.n_agents}
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}
    buf = ReplayBuffer(
        scheme,
        groups,
        buffer_size=8,
        max_seq_length=env_info["episode_limit"] + 1,
        preprocess=preprocess,
        device="cpu",
    )
    mac = mac_REGISTRY["basic_mac"](buf.scheme, groups, args)
    return mac, scheme, groups


def _make_synthetic_checkpoint_rows(
    method: str,
    seed: int,
    step: int,
    n_successes: int,
    *,
    n_episodes: int = 32,
    first_pickup_step: int = 20,
    full_clears: int = 0,
    return_per_success: float = 0.5,
    extra_single_return: float | None = None,
) -> list[dict]:
    """Construct synthetic episode rows matching the exact [logging] schema."""
    rows = []
    for idx in range(n_episodes):
        if idx < full_clears:
            pickups = [first_pickup_step, min(50, first_pickup_step + 10)]
            remaining = 0
            ret = 1.0
        elif idx < n_successes:
            pickups = [first_pickup_step]
            remaining = 1
            ret = return_per_success
        else:
            pickups = []
            remaining = 2
            ret = 0.0
        if idx == 0 and extra_single_return is not None:
            ret = extra_single_return
        rows.append(
            {
                "method": method,
                "training_seed": seed,
                "training_env_steps": step,
                "evaluation_layout_seed": 1000 + idx,
                "episode_length": 50,
                "initial_food_count": 2,
                "pickup_steps": pickups,
                "food_remaining": remaining,
                "undiscounted_team_return": ret,
            }
        )
    return rows


class TestKnownPickupOutcomes(unittest.TestCase):
    """02-evaluation steps 3 & 6: replay smoke seed 62, 4-idle shift to step 28, and idle timeout."""

    def test_smoke_seed_62_pickup_at_step_24(self):
        actions = _sample_smoke_actions(seed=62, steps=50)
        env = _make_reduced_gymma(seed=62)
        try:
            row = rollout_episode(
                env,
                select_actions_fn=lambda t, _env: actions[t],
                layout_seed=62,
                method="iql",
                training_seed=11,
                training_step=0,
            )
        finally:
            env.close()

        self.assertEqual(row["episode_length"], 50)
        self.assertEqual(row["initial_food_count"], 2)
        self.assertEqual(row["pickup_steps"], [24])
        self.assertEqual(row["food_remaining"], 1)
        self.assertAlmostEqual(row["undiscounted_team_return"], 0.5, places=6)

    def test_four_idle_turns_shifts_pickup_to_step_28(self):
        actions = [[0, 0]] * 4 + _sample_smoke_actions(seed=62, steps=50)
        env = _make_reduced_gymma(seed=62)
        try:
            row = rollout_episode(
                env,
                select_actions_fn=lambda t, _env: actions[t],
                layout_seed=62,
                method="iql",
                training_seed=11,
                training_step=0,
            )
        finally:
            env.close()

        self.assertEqual(row["episode_length"], 50)
        self.assertEqual(row["initial_food_count"], 2)
        self.assertEqual(row["pickup_steps"], [28])
        self.assertEqual(row["food_remaining"], 1)
        self.assertAlmostEqual(row["undiscounted_team_return"], 0.5, places=6)

    def test_idle_only_timeout_retains_all_food(self):
        env = _make_reduced_gymma(seed=62)
        try:
            row = rollout_episode(
                env,
                select_actions_fn=lambda _t, _env: [0, 0],
                layout_seed=62,
                method="iql",
                training_seed=11,
                training_step=0,
            )
        finally:
            env.close()

        self.assertEqual(row["episode_length"], 50)
        self.assertEqual(row["initial_food_count"], 2)
        self.assertEqual(row["pickup_steps"], [])
        self.assertEqual(row["food_remaining"], 2)
        self.assertAlmostEqual(row["undiscounted_team_return"], 0.0, places=6)


class TestEvaluateCheckpointAndIsolation(unittest.TestCase):
    """02-evaluation steps 1, 2, 4, and 6: 32-row atomic output, iql_fp stage inputs, and training isolation."""

    def test_publish_32_rows_identical_layouts_and_idempotent_rerun(self):
        mac, scheme, groups = _make_mac_and_scheme(obs_extra=0, seed=11)
        layouts = list(range(9000, 9032))
        settings = {
            "method": "iql",
            "training_seed": 11,
            "layout_seeds": layouts,
            "env_id": REDUCED_ENV_ID,
            "time_limit": 50,
            "pretrained_wrapper": None,
            "common_reward": True,
            "reward_scalarisation": "sum",
            "use_fingerprint": False,
        }

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            p0 = evaluate_checkpoint(mac, scheme, groups, settings, 0, run_dir)
            p10k = evaluate_checkpoint(mac, scheme, groups, settings, 10_000, run_dir)
            # Re-evaluating the same checkpoint must atomically overwrite without double-counting.
            p0_rerun = evaluate_checkpoint(mac, scheme, groups, settings, 0, run_dir)
            self.assertEqual(p0, p0_rerun)

            rows_0 = [json.loads(line) for line in p0.read_text(encoding="utf-8").splitlines()]
            rows_10k = [json.loads(line) for line in p10k.read_text(encoding="utf-8").splitlines()]

            self.assertEqual(len(rows_0), 32)
            self.assertEqual(len(rows_10k), 32)
            self.assertEqual([r["evaluation_layout_seed"] for r in rows_0], layouts)
            self.assertEqual([r["evaluation_layout_seed"] for r in rows_10k], layouts)
            for row in rows_0:
                self.assertEqual(tuple(row.keys()), EVALUATION_EPISODE_FIELDS)
                self.assertEqual(row["training_env_steps"], 0)
            for row in rows_10k:
                self.assertEqual(row["training_env_steps"], 10_000)
            # No stray temporary files left in evaluation/.
            leftovers = [p.name for p in (run_dir / "evaluation").iterdir() if ".tmp" in p.name]
            self.assertEqual(leftovers, [])

    def test_iql_fp_reuses_fingerprint_with_checkpoint_stage(self):
        mac, scheme, groups = _make_mac_and_scheme(obs_extra=2, seed=11)
        recorded_calls = []

        def stub_append_fingerprint(observations, training_step, training_epsilon):
            recorded_calls.append((int(training_step), float(training_epsilon)))
            suffix = np.array(
                [float(training_step) / 1_000_000.0, float(training_epsilon)],
                dtype=np.float32,
            )
            return [
                np.concatenate([np.asarray(o, dtype=np.float32), suffix])
                for o in observations
            ]

        prev = sys.modules.get("study.fingerprint")
        sys.modules["study.fingerprint"] = SN(append_fingerprint=stub_append_fingerprint)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                settings = {
                    "method": "iql_fp",
                    "training_seed": 11,
                    "layout_seeds": [9000, 9001],
                    "env_id": REDUCED_ENV_ID,
                    "time_limit": 50,
                    "pretrained_wrapper": None,
                    "common_reward": True,
                    "reward_scalarisation": "sum",
                    "use_fingerprint": True,
                    "training_epsilon": 0.30,
                }
                out_path = evaluate_checkpoint(mac, scheme, groups, settings, 200_000, tmp)
                rows = [
                    json.loads(line)
                    for line in out_path.read_text(encoding="utf-8").splitlines()
                ]
        finally:
            if prev is None:
                sys.modules.pop("study.fingerprint", None)
            else:
                sys.modules["study.fingerprint"] = prev

        self.assertEqual(len(rows), 2)
        self.assertGreater(len(recorded_calls), 0)
        self.assertTrue(all(step == 200_000 and eps == 0.30 for step, eps in recorded_calls))

    def test_evaluation_preserves_training_state_and_matches_control(self):
        """02-evaluation step 6: evaluated training trajectory matches control run bit-for-bit."""
        from components.episode_buffer import ReplayBuffer
        from components.transforms import OneHot
        from controllers import REGISTRY as mac_REGISTRY
        from runners.episode_runner import EpisodeRunner

        def run_two_episodes(with_eval: bool) -> dict:
            random.seed(777)
            np.random.seed(777)
            th.manual_seed(777)

            args = SN(
                batch_size_run=1,
                batch_size=2,
                buffer_size=10,
                buffer_cpu_only=True,
                device="cpu",
                common_reward=True,
                reward_scalarisation="sum",
                env="gymma",
                env_args={
                    "key": REDUCED_ENV_ID,
                    "time_limit": 50,
                    "pretrained_wrapper": None,
                    "seed": 777,
                },
                agent="rnn",
                use_rnn=True,
                hidden_dim=64,
                agent_output_type="q",
                action_selector="epsilon_greedy",
                epsilon_start=1.0,
                epsilon_finish=0.05,
                epsilon_anneal_time=200_000,
                evaluation_epsilon=0.0,
                obs_agent_id=True,
                obs_last_action=False,
                mac="basic_mac",
                name="iql",
                seed=777,
                log_interval=10000,
                runner_log_interval=10000,
                render=False,
                study_mode=True,
                study_use_fingerprint=False,
            )
            logger = SN(
                console_logger=SN(info=lambda *a, **k: None),
                log_stat=lambda *a, **k: None,
                print_recent_stats=lambda: None,
            )
            runner = EpisodeRunner(args=args, logger=logger)
            env_info = runner.get_env_info()
            args.n_agents = env_info["n_agents"]
            args.n_actions = env_info["n_actions"]
            args.state_shape = env_info["state_shape"]

            scheme = {
                "state": {"vshape": env_info["state_shape"]},
                "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
                "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
                "avail_actions": {
                    "vshape": (env_info["n_actions"],),
                    "group": "agents",
                    "dtype": th.int,
                },
                "terminated": {"vshape": (1,), "dtype": th.uint8},
                "reward": {"vshape": (1,)},
            }
            groups = {"agents": args.n_agents}
            preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}
            buffer = ReplayBuffer(
                scheme,
                groups,
                args.buffer_size,
                env_info["episode_limit"] + 1,
                preprocess=preprocess,
                device="cpu",
            )
            mac = mac_REGISTRY["basic_mac"](buffer.scheme, groups, args)
            runner.setup(scheme=scheme, groups=groups, preprocess=preprocess, mac=mac)

            eval_settings = {
                "method": "iql",
                "training_seed": 777,
                "layout_seeds": [9000, 9001, 9002],
                "env_id": REDUCED_ENV_ID,
                "time_limit": 50,
                "pretrained_wrapper": None,
                "common_reward": True,
                "reward_scalarisation": "sum",
                "use_fingerprint": False,
            }

            with tempfile.TemporaryDirectory() as tmp:
                def on_step(step):
                    if with_eval and step == 25:
                        evaluate_checkpoint(mac, scheme, groups, eval_settings, step, tmp)

                if with_eval:
                    evaluate_checkpoint(mac, scheme, groups, eval_settings, 0, tmp)

                ep1 = runner.run(test_mode=False, on_step_boundary=on_step)
                buffer.insert_episode_batch(ep1)
                ep2 = runner.run(test_mode=False, on_step_boundary=on_step)
                buffer.insert_episode_batch(ep2)
                runner.close_env()

            return {
                "t_env": runner.t_env,
                "epsilon": mac.action_selector.epsilon,
                "hidden": mac.hidden_states.detach().clone(),
                "ep1_actions": ep1["actions"].clone(),
                "ep2_actions": ep2["actions"].clone(),
                "ep1_obs": ep1["obs"].clone(),
                "ep2_obs": ep2["obs"].clone(),
                "ep1_reward": ep1["reward"].clone(),
                "ep2_reward": ep2["reward"].clone(),
                "next_py_rand": random.random(),
                "next_np_rand": float(np.random.rand()),
                "next_th_rand": float(th.rand(1).item()),
            }

        control = run_two_episodes(with_eval=False)
        evaluated = run_two_episodes(with_eval=True)

        self.assertEqual(evaluated["t_env"], control["t_env"])
        self.assertEqual(evaluated["epsilon"], control["epsilon"])
        self.assertTrue(th.equal(evaluated["hidden"], control["hidden"]))
        self.assertTrue(th.equal(evaluated["ep1_actions"], control["ep1_actions"]))
        self.assertTrue(th.equal(evaluated["ep2_actions"], control["ep2_actions"]))
        self.assertTrue(th.equal(evaluated["ep1_obs"], control["ep1_obs"]))
        self.assertTrue(th.equal(evaluated["ep2_obs"], control["ep2_obs"]))
        self.assertTrue(th.equal(evaluated["ep1_reward"], control["ep1_reward"]))
        self.assertTrue(th.equal(evaluated["ep2_reward"], control["ep2_reward"]))
        self.assertEqual(evaluated["next_py_rand"], control["next_py_rand"])
        self.assertEqual(evaluated["next_np_rand"], control["next_np_rand"])
        self.assertEqual(evaluated["next_th_rand"], control["next_th_rand"])


class TestSummarizeMetrics(unittest.TestCase):
    """02-evaluation steps 5 & 6: 23/24/24 threshold rule, AUC, matched IQL, returns, late stability, gaps."""

    def test_23_24_24_credits_middle_checkpoint_and_rejects_unconfirmed_or_gapped(self):
        # 23/32 at 0, 24/32 at 10k, 24/32 at 20k -> credit 10k (02-evaluation step 6).
        rows = (
            _make_synthetic_checkpoint_rows("iql", 11, 0, 23)
            + _make_synthetic_checkpoint_rows("iql", 11, 10_000, 24)
            + _make_synthetic_checkpoint_rows("iql", 11, 20_000, 24)
        )
        summary = summarize_rows(rows, checkpoint_interval=10_000, budget_env_steps=20_000)
        seed_rec = summary["methods"]["iql"]["seeds"]["11"]
        self.assertEqual(seed_rec["steps_to_reliable_cooperation"], 10_000)
        self.assertEqual(seed_rec["reliable_cooperation_status"], "reached")

        # Unconfirmed single crossing (23, 24) -> unreached.
        unconfirmed = compute_steps_to_reliable_cooperation(
            [(0, 23 / 32), (10_000, 24 / 32)], checkpoint_interval=10_000
        )
        self.assertIsNone(unconfirmed)

        # Missing intermediate checkpoint (24 at 0, missing 10k, 24 at 20k) -> NOT adjacent -> unreached.
        gapped_rows = (
            _make_synthetic_checkpoint_rows("iql", 11, 0, 24)
            + _make_synthetic_checkpoint_rows("iql", 11, 20_000, 24)
        )
        gapped_summary = summarize_rows(
            gapped_rows, checkpoint_interval=10_000, budget_env_steps=20_000
        )
        gapped_seed = gapped_summary["methods"]["iql"]["seeds"]["11"]
        self.assertIsNone(gapped_seed["steps_to_reliable_cooperation"])
        self.assertEqual(gapped_seed["missing_checkpoints"], [10_000])
        self.assertFalse(gapped_seed["is_complete"])

    def test_auc_matched_iql_deadlines_returns_late_stability_and_incomplete_visibility(self):
        # Build two matched seeds (11, 22) for iql and iql_fp over 0..50k (6 checkpoints).
        # Seed 11 iql: pickup counts [0, 8, 16, 24, 24, 32] -> reaches at 30k.
        # Seed 22 iql: pickup counts [0, 0, 8, 16, 16, 24] -> unconfirmed -> unreached.
        # Seed 11 iql_fp: pickup counts [0, 24, 24, 32, 32, 32] -> reaches at 10k.
        # Seed 22 iql_fp: pickup counts [0, 16, 24, 24, 24, 32] -> reaches at 20k.
        rows = []
        iql_counts = {
            11: [0, 8, 16, 24, 24, 32],
            22: [0, 0, 8, 16, 16, 24],
        }
        fp_counts = {
            11: [0, 24, 24, 32, 32, 32],
            22: [0, 16, 24, 24, 24, 32],
        }
        steps = [0, 10_000, 20_000, 30_000, 40_000, 50_000]

        for seed, counts in iql_counts.items():
            for step, c in zip(steps, counts):
                # Make final checkpoint have 8 full clears and pickups at step 15 (<=25, >10).
                rows.extend(
                    _make_synthetic_checkpoint_rows(
                        "iql",
                        seed,
                        step,
                        c,
                        first_pickup_step=15,
                        full_clears=8 if step == 50_000 else 0,
                        extra_single_return=1.0 if (seed == 11 and step == 40_000) else None,
                    )
                )

        for seed, counts in fp_counts.items():
            for step, c in zip(steps, counts):
                rows.extend(
                    _make_synthetic_checkpoint_rows(
                        "iql_fp",
                        seed,
                        step,
                        c,
                        first_pickup_step=8,
                        full_clears=16 if step == 50_000 else 0,
                    )
                )

        # Add an incomplete checkpoint (only 10 rows) for vdn to verify visibility.
        rows.extend(_make_synthetic_checkpoint_rows("vdn", 11, 0, 4, n_episodes=10))

        manifests = {
            ("iql", 11): {
                "method": "iql",
                "training_seed": 11,
                "budget_env_steps": 50_000,
                "checkpoint_interval_env_steps": 10_000,
                "status": "completed",
                "training_elapsed_seconds": 120.0,
                "evaluation_elapsed_seconds": 15.0,
                "total_elapsed_seconds": 135.0,
            },
            ("iql", 22): {
                "method": "iql",
                "training_seed": 22,
                "budget_env_steps": 50_000,
                "checkpoint_interval_env_steps": 10_000,
                "status": "completed",
                "training_elapsed_seconds": 140.0,
                "evaluation_elapsed_seconds": 20.0,
                "total_elapsed_seconds": 160.0,
            },
        }

        summary = summarize_rows(
            rows,
            manifests=manifests,
            checkpoint_interval=10_000,
            budget_env_steps=50_000,
        )

        # Primary metric and attainment counts.
        iql_m = summary["methods"]["iql"]
        fp_m = summary["methods"]["iql_fp"]
        self.assertEqual(iql_m["seeds_reaching_criterion"], 1)
        self.assertAlmostEqual(iql_m["fraction_of_seeds_reaching_criterion"], 0.5)
        self.assertEqual(iql_m["seeds"]["11"]["steps_to_reliable_cooperation"], 30_000)
        self.assertIsNone(iql_m["seeds"]["22"]["steps_to_reliable_cooperation"])

        self.assertEqual(fp_m["seeds_reaching_criterion"], 2)
        self.assertAlmostEqual(fp_m["median_steps_to_reliable_cooperation"], 15_000.0)

        # Normalized trapezoidal AUC for iql seed 11:
        # rates [0, 0.25, 0.5, 0.75, 0.75, 1.0] over 5 equal intervals ->
        # avg of trapezoids = (0.125 + 0.375 + 0.625 + 0.75 + 0.875) / 5 = 0.55.
        self.assertAlmostEqual(
            iql_m["seeds"]["11"]["normalized_joint_pickup_auc"], 0.55, places=6
        )

        # Matched-seed AUC diff (iql_fp - iql) must be positive for both seeds.
        matched = summary["matched_iql_comparison"]
        self.assertEqual(matched["matched_seeds"], [11, 22])
        self.assertGreater(matched["per_seed"]["11"]["auc_diff_fp_minus_iql"], 0.0)
        self.assertGreater(matched["per_seed"]["22"]["auc_diff_fp_minus_iql"], 0.0)
        self.assertGreater(matched["mean_auc_diff_fp_minus_iql"], 0.0)

        # Final first-pickup deadlines keep zero-pickup episodes in denominator (seed 22 has 24/32 at step 15).
        s22_deadlines = iql_m["seeds"]["22"]["final_first_pickup_rate_by_episode_step"]
        self.assertAlmostEqual(s22_deadlines["10"], 0.0)
        self.assertAlmostEqual(s22_deadlines["25"], 24 / 32)
        self.assertAlmostEqual(s22_deadlines["50"], 24 / 32)

        # Final collection fraction & full clear rate for iql seed 11 (8 full clears + 24 single pickups of 2 foods).
        self.assertAlmostEqual(iql_m["seeds"]["11"]["final_full_clear_rate"], 8 / 32)
        self.assertAlmostEqual(
            iql_m["seeds"]["11"]["final_fraction_of_items_collected"],
            (8 * 1.0 + 24 * 0.5) / 32,
            places=6,
        )

        # Late stability (last 5 checkpoints of iql seed 11: [0.25, 0.5, 0.75, 0.75, 1.0]).
        late = iql_m["seeds"]["11"]["late_joint_pickup_rate"]
        self.assertEqual(late["window_checkpoints"], 5)
        self.assertAlmostEqual(late["mean"], 0.65, places=6)
        self.assertAlmostEqual(late["range"], 0.75, places=6)
        self.assertAlmostEqual(late["range_percentage_points"], 75.0, places=6)

        # Return summary: earliest peak + separate single-episode max + wall time from manifests.
        self.assertEqual(iql_m["training_step_of_maximum_checkpoint_mean_return"], 50_000)
        self.assertAlmostEqual(iql_m["maximum_single_episode_team_return"], 1.0)
        self.assertAlmostEqual(iql_m["wall_time"]["mean_training_elapsed_seconds"], 130.0)

        # Incomplete checkpoint for vdn must be explicitly visible.
        vdn_seed = summary["methods"]["vdn"]["seeds"]["11"]
        self.assertFalse(vdn_seed["is_complete"])
        self.assertIn(0, vdn_seed["incomplete_checkpoints"])
        self.assertEqual(vdn_seed["incomplete_checkpoints"][0]["row_count"], 10)
        self.assertFalse(summary["methods"]["vdn"]["completeness"]["all_seeds_complete"])

    def test_earliest_peak_tie_break(self):
        # Two checkpoints tie for the highest mean return (10k and 20k) -> earliest (10k) wins.
        rows = (
            _make_synthetic_checkpoint_rows("vdn", 11, 0, 0)
            + _make_synthetic_checkpoint_rows("vdn", 11, 10_000, 16)
            + _make_synthetic_checkpoint_rows("vdn", 11, 20_000, 16)
        )
        summary = summarize_rows(rows, checkpoint_interval=10_000, budget_env_steps=20_000)
        self.assertEqual(
            summary["methods"]["vdn"]["training_step_of_maximum_checkpoint_mean_return"],
            10_000,
        )


class TestRealLauncherEvaluatorSummarizePipeline(unittest.TestCase):
    """End-to-end check: run_experiment.py -> real study/evaluate.py -> study/summarize.py."""

    def test_real_integration_run_and_directory_summary(self):
        import run_experiment as launcher

        with tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp) / "runs"
            manifest = launcher.launch_run(
                phase="integration",
                method="iql",
                seed=9901,
                runs_root=runs_root,
                budget_override=100,
                checkpoint_interval_override=100,
                repo_root=REPO_ROOT,
            )
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["final_t_env"], 100)
            self.assertEqual(manifest["evaluated_checkpoints"], [0, 100])

            run_dir = Path(manifest["paths"]["run_dir"])
            rows_0 = [
                json.loads(line)
                for line in (run_dir / "evaluation" / "0.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            rows_100 = [
                json.loads(line)
                for line in (run_dir / "evaluation" / "100.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(len(rows_0), 32)
            self.assertEqual(len(rows_100), 32)
            self.assertEqual(
                [r["evaluation_layout_seed"] for r in rows_0],
                [r["evaluation_layout_seed"] for r in rows_100],
            )

            summary = summarize_directory(runs_root / "integration")
            seed_summary = summary["methods"]["iql"]["seeds"]["9901"]
            self.assertTrue(seed_summary["is_complete"])
            self.assertEqual(seed_summary["complete_checkpoints"], [0, 100])
            self.assertIsNotNone(seed_summary["wall_time"]["training_elapsed_seconds"])
            self.assertGreater(seed_summary["wall_time"]["total_elapsed_seconds"], 0.0)


class TestPostProductionMetrics(unittest.TestCase):
    """04-summary-metrics §5: synthetic edge cases and production integration checks."""

    @staticmethod
    def _build_series_rows(
        method: str,
        seed: int,
        counts_by_step: dict[int, int],
        *,
        full_clear_by_step: dict[int, int] | None = None,
        n_episodes: int = 32,
    ) -> list[dict]:
        rows: list[dict] = []
        full_clear_by_step = full_clear_by_step or {}
        for step, pickup_count in sorted(counts_by_step.items()):
            fc = full_clear_by_step.get(step, 0)
            rows.extend(
                _make_synthetic_checkpoint_rows(
                    method,
                    seed,
                    step,
                    pickup_count,
                    n_episodes=n_episodes,
                    full_clears=fc,
                )
            )
        return rows

    def test_exact_threshold_equality_and_step_zero_credit_and_zero_rate(self):
        # Step 0 qualifies at cutoff 24 (not 25); 0..40k is a 5-streak at 24, then 50k..60k drop to 23.
        # At 25: never hit. At 24: step-0 credit for hit/pair/five; after_first_pair has 3 hits out of 5?
        # Let's make 0..40k = 24, 50k = 23, 60k = 23 so after_first_pair has hits=3/5, and another seed has 0.0 rate.
        counts_s11 = {
            0: 24,
            10_000: 24,
            20_000: 24,
            30_000: 24,
            40_000: 24,
            50_000: 23,
            60_000: 23,
        }
        # Seed 22 hits 24 at step 0 and 10k, then 0 pickups for 20k..60k -> genuine 0.0 after_first_pair_fraction.
        counts_s22 = {
            0: 24,
            10_000: 24,
            20_000: 0,
            30_000: 0,
            40_000: 0,
            50_000: 0,
            60_000: 0,
        }
        rows = self._build_series_rows("iql", 11, counts_s11) + self._build_series_rows(
            "iql", 22, counts_s22
        )
        summary = summarize_rows(rows, checkpoint_interval=10_000, budget_env_steps=60_000)
        pp = summary["post_production"]
        self.assertTrue(pp["metadata"]["threshold_sweep_applicable"])

        st = {(r["method"], r["training_seed"], r["cutoff_numerator"]): r for r in pp["seed_thresholds"]}
        s11_24 = st[("iql", 11, 24)]
        self.assertEqual(s11_24["first_hit_step"], 0)
        self.assertEqual(s11_24["first_pair_step"], 0)
        self.assertEqual(s11_24["first_pair_confirmation_step"], 10_000)
        self.assertEqual(s11_24["first_five_step"], 0)
        self.assertEqual(s11_24["first_five_confirmation_step"], 40_000)
        self.assertIsNone(s11_24["uninterrupted_start_step"])
        self.assertEqual(s11_24["uninterrupted_status"], "unreached_by_budget")
        # Strictly after 10k through 60k -> [20k, 30k, 40k, 50k, 60k] -> 3 hits / 5.
        self.assertEqual(s11_24["after_first_pair_hits"], 3)
        self.assertEqual(s11_24["after_first_pair_denominator"], 5)
        self.assertAlmostEqual(s11_24["after_first_pair_fraction"], 0.6)
        self.assertFalse(s11_24["no_later_dip"])

        # Cutoff 25 must NOT qualify on 24/32.
        s11_25 = st[("iql", 11, 25)]
        self.assertIsNone(s11_25["first_hit_step"])
        self.assertEqual(s11_25["first_hit_status"], "unreached_by_budget")

        # Seed 22 preserves genuine 0.0 follow-up rate (not null).
        s22_24 = st[("iql", 22, 24)]
        self.assertEqual(s22_24["first_pair_step"], 0)
        self.assertEqual(s22_24["after_first_pair_hits"], 0)
        self.assertEqual(s22_24["after_first_pair_denominator"], 5)
        self.assertEqual(s22_24["after_first_pair_fraction"], 0.0)
        self.assertTrue(s22_24["after_first_pair_eligible"])

    def test_gap_and_duplicate_layout_break_streaks(self):
        # Missing 20k breaks 10k-20k-30k; duplicate layout at 40k invalidates 40k and breaks 30k-40k-50k.
        counts = {
            0: 0,
            10_000: 24,
            # 20_000 omitted (gap)
            30_000: 24,
            50_000: 24,
            60_000: 24,
        }
        rows = self._build_series_rows("iql", 11, counts)
        # Add 32 rows at 40k, but with a duplicate evaluation_layout_seed (1000 repeated -> only 31 unique).
        dup_rows = _make_synthetic_checkpoint_rows("iql", 11, 40_000, 24)
        dup_rows[-1]["evaluation_layout_seed"] = dup_rows[0]["evaluation_layout_seed"]
        rows.extend(dup_rows)

        summary = summarize_rows(rows, checkpoint_interval=10_000, budget_env_steps=60_000)
        st = {(r["method"], r["training_seed"], r["cutoff_numerator"]): r for r in summary["post_production"]["seed_thresholds"]}
        rec = st[("iql", 11, 24)]
        # Earliest valid pair is 50k-60k (both 20k gap and 40k duplicate broke earlier pairs).
        self.assertEqual(rec["first_hit_step"], 10_000)
        self.assertEqual(rec["first_pair_step"], 50_000)
        self.assertEqual(rec["first_pair_confirmation_step"], 60_000)
        # Uninterrupted starts at 50k (broken at invalid 40k).
        self.assertEqual(rec["uninterrupted_start_step"], 50_000)
        self.assertEqual(rec["uninterrupted_streak_length"], 2)
        # First five unobserved on an incomplete run -> incomplete_coverage (not unreached_by_budget).
        self.assertIsNone(rec["first_five_step"])
        self.assertEqual(rec["first_five_status"], "incomplete_coverage")

    def test_dip_then_recovery_and_lone_final_hit(self):
        # Seed 11: pair at 10k-20k (confirmed 20k), dip at 30k, recovery at 40k-50k (uninterrupted 40k).
        counts_s11 = {0: 0, 10_000: 24, 20_000: 24, 30_000: 20, 40_000: 24, 50_000: 24}
        # Seed 22: lone hit at budget 50k -> does NOT qualify for uninterrupted; 0 follow-up checkpoints after first hit.
        counts_s22 = {0: 0, 10_000: 0, 20_000: 0, 30_000: 0, 40_000: 23, 50_000: 24}
        rows = self._build_series_rows("iql", 11, counts_s11) + self._build_series_rows(
            "iql", 22, counts_s22
        )
        summary = summarize_rows(rows, checkpoint_interval=10_000, budget_env_steps=50_000)
        st = {(r["method"], r["training_seed"], r["cutoff_numerator"]): r for r in summary["post_production"]["seed_thresholds"]}

        s11 = st[("iql", 11, 24)]
        self.assertEqual(s11["first_pair_step"], 10_000)
        self.assertEqual(s11["first_pair_confirmation_step"], 20_000)
        self.assertEqual(s11["uninterrupted_start_step"], 40_000)
        # Strictly after 20k -> [30k (miss), 40k (hit), 50k (hit)] -> 2/3.
        self.assertEqual(s11["after_first_pair_hits"], 2)
        self.assertEqual(s11["after_first_pair_denominator"], 3)
        self.assertAlmostEqual(s11["after_first_pair_fraction"], 2 / 3)
        self.assertFalse(s11["no_later_dip"])
        # Final five [10k..50k]: 4 hits / 5.
        self.assertEqual(s11["final_five_hits"], 4)
        self.assertEqual(s11["final_five_denominator"], 5)
        self.assertAlmostEqual(s11["final_five_fraction"], 0.8)

        s22 = st[("iql", 22, 24)]
        self.assertEqual(s22["first_hit_step"], 50_000)
        self.assertIsNone(s22["uninterrupted_start_step"])
        self.assertEqual(s22["uninterrupted_status"], "unreached_by_budget")
        self.assertEqual(s22["uninterrupted_unavailable_reason"], "lone_final_hit_at_budget")
        # Zero later checkpoints after first hit at budget.
        self.assertEqual(s22["after_first_hit_denominator"], 0)
        self.assertEqual(s22["after_first_hit_expected_checkpoints"], 0)
        self.assertIsNone(s22["after_first_hit_fraction"])
        self.assertFalse(s22["after_first_hit_eligible"])

    def test_missing_budget_never_substitutes_earlier_checkpoint(self):
        # Complete checkpoints 0..50k, but NO budget supplied (neither manifest nor budget_env_steps).
        counts = {0: 24, 10_000: 24, 20_000: 24, 30_000: 24, 40_000: 24, 50_000: 24}
        rows = self._build_series_rows("iql", 11, counts)
        summary = summarize_rows(rows, checkpoint_interval=10_000, budget_env_steps=None)
        pp = summary["post_production"]
        st = {(r["method"], r["training_seed"], r["cutoff_numerator"]): r for r in pp["seed_thresholds"]}
        rec = st[("iql", 11, 24)]
        self.assertIsNone(rec["budget_env_steps"])
        self.assertIsNone(rec["uninterrupted_start_step"])
        self.assertEqual(rec["uninterrupted_status"], "incomplete_coverage")
        self.assertEqual(rec["uninterrupted_unavailable_reason"], "missing_budget")
        self.assertFalse(rec["final_five_eligible"])
        self.assertFalse(rec["after_first_pair_eligible"])
        self.assertFalse(rec["next_ten_eligible"])
        self.assertEqual(
            pp["late_pickup_summary"]["methods"]["iql"]["contributing_seeds"], 0
        )
        self.assertFalse(
            pp["reliable_full_clear"]["methods"]["iql"]["seeds"]["11"]["final_budget_complete"]
        )

        # Also when budget IS configured (60k) but 60k checkpoint itself is missing -> never substitute 50k.
        summary_mb = summarize_rows(rows, checkpoint_interval=10_000, budget_env_steps=60_000)
        st_mb = {(r["method"], r["training_seed"], r["cutoff_numerator"]): r for r in summary_mb["post_production"]["seed_thresholds"]}
        rec_mb = st_mb[("iql", 11, 24)]
        self.assertIsNone(rec_mb["uninterrupted_start_step"])
        self.assertEqual(rec_mb["uninterrupted_status"], "incomplete_coverage")
        self.assertEqual(
            rec_mb["uninterrupted_unavailable_reason"],
            "missing_or_incomplete_budget_checkpoint",
        )
        self.assertFalse(rec_mb["final_five_eligible"])

    def test_next_ten_window_300k_confirmation_and_short_tail_and_unequal_followup(self):
        # Seed 11: pair at 290k-300k (confirmed at 300k) on budget 450k -> next 10 must be 310k..400k inclusive!
        # Put 8 hits in 310k..400k and 0 hits in 410k..450k to verify exact window boundaries.
        counts_s11 = {s: 0 for s in range(0, 460_000, 10_000)}
        counts_s11[290_000] = 24
        counts_s11[300_000] = 24
        for s in range(310_000, 390_000, 10_000):  # 310k..380k = 8 hits
            counts_s11[s] = 24
        # 390k, 400k = 0; 410k..450k = 24 (outside next_ten, inside after_first_pair!)
        for s in range(410_000, 460_000, 10_000):  # 5 hits
            counts_s11[s] = 24

        # Seed 22: pair confirmed at 400k -> only 5 checkpoints remain within 450k (< 10 -> ineligible for next_ten),
        # while after_first_pair has 5/5 = 1.0 (unequal follow-up length vs seed 11's 13/15).
        counts_s22 = {s: 0 for s in range(0, 460_000, 10_000)}
        for s in range(390_000, 460_000, 10_000):
            counts_s22[s] = 24

        rows = self._build_series_rows("iql", 11, counts_s11) + self._build_series_rows(
            "iql", 22, counts_s22
        )
        summary = summarize_rows(rows, checkpoint_interval=10_000, budget_env_steps=450_000)
        pp = summary["post_production"]
        st = {(r["method"], r["training_seed"], r["cutoff_numerator"]): r for r in pp["seed_thresholds"]}
        mt = {(r["method"], r["cutoff_numerator"]): r for r in pp["method_thresholds"]}

        s11 = st[("iql", 11, 24)]
        self.assertEqual(s11["first_pair_confirmation_step"], 300_000)
        self.assertTrue(s11["next_ten_eligible"])
        self.assertEqual(s11["next_ten_window_start_step"], 310_000)
        self.assertEqual(s11["next_ten_window_end_step"], 400_000)
        self.assertEqual(s11["next_ten_hits"], 8)
        self.assertAlmostEqual(s11["next_ten_fraction"], 0.8)
        # after_first_pair: 310k..450k (15 checkpoints), 8 + 5 = 13 hits.
        self.assertEqual(s11["after_first_pair_hits"], 13)
        self.assertEqual(s11["after_first_pair_denominator"], 15)

        s22 = st[("iql", 22, 24)]
        self.assertEqual(s22["first_pair_confirmation_step"], 400_000)
        self.assertFalse(s22["next_ten_eligible"])
        self.assertIsNone(s22["next_ten_fraction"])
        self.assertEqual(
            s22["next_ten_unavailable_reason"], "fewer_than_10_checkpoints_within_budget"
        )
        self.assertEqual(s22["after_first_pair_hits"], 5)
        self.assertEqual(s22["after_first_pair_denominator"], 5)
        self.assertTrue(s22["no_later_dip"])

        # Equal-seed weight for unequal follow-up lengths: mean(13/15, 5/5) != 18/20!
        m24 = mt[("iql", 24)]
        self.assertEqual(m24["after_first_pair_eligible_seeds"], 2)
        self.assertAlmostEqual(
            m24["after_first_pair_mean_fraction"], (13 / 15 + 1.0) / 2.0, places=9
        )
        self.assertEqual(m24["next_ten_eligible_seeds"], 1)
        self.assertAlmostEqual(m24["next_ten_mean_fraction"], 0.8)
        self.assertEqual(m24["no_later_dip_seeds"], 1)
        self.assertEqual(m24["later_dip_seeds"], 1)
        self.assertEqual(m24["no_later_dip_eligible_seeds"], 2)

    def test_censoring_missing_seed_pairs_reversals_and_single_method_and_layout_applicability(self):
        # 5 seeds for iql (11..55): 2 reach cutoff 32 first_pair (null median); 4 seeds for iql_fp (11,22,33,66) -> missing pairs!
        steps = [0, 10_000, 20_000, 30_000, 40_000, 50_000]
        rows = []
        # IQL:
        # 11: pair at 10k, dip at 30k, uninterrupted at 40k (pair=10k, unint=40k)
        # 22: pair at 30k, uninterrupted at 30k (pair=30k, unint=30k)
        # 33: pair at 20k, uninterrupted at 20k (pair=20k, unint=20k)
        # 44, 55: never reach 32
        iql_32 = {
            11: {0: 0, 10_000: 32, 20_000: 32, 30_000: 20, 40_000: 32, 50_000: 32},
            22: {0: 0, 10_000: 0, 20_000: 0, 30_000: 32, 40_000: 32, 50_000: 32},
            33: {0: 0, 10_000: 0, 20_000: 32, 30_000: 32, 40_000: 32, 50_000: 32},
            44: {s: 0 for s in steps},
            55: {s: 0 for s in steps},
        }
        # Re-adjust so ONLY 2 of 5 IQL seeds reach 32 first_pair (11 and 22), while all 3 (11,22,33) reach 24!
        iql_32[33] = {0: 0, 10_000: 0, 20_000: 24, 30_000: 24, 40_000: 24, 50_000: 24}

        # IQL-FP:
        # 11: pair at 20k, uninterrupted at 20k -> reversal: IQL earlier pair (10k<20k), FP earlier uninterrupted (20k<40k)!
        # 22: pair at 10k, dip at 30k, uninterrupted at 40k -> opposite reversal: FP earlier pair (10k<30k), IQL earlier unint (30k<40k)!
        # 33: pair at 20k, uninterrupted at 20k at cutoff 24 (tie on both!)
        # 66: unmatched FP-only seed
        fp_data = {
            11: {0: 0, 10_000: 0, 20_000: 32, 30_000: 32, 40_000: 32, 50_000: 32},
            22: {0: 0, 10_000: 32, 20_000: 32, 30_000: 20, 40_000: 32, 50_000: 32},
            33: {0: 0, 10_000: 0, 20_000: 24, 30_000: 24, 40_000: 24, 50_000: 24},
            66: {s: 0 for s in steps},
        }
        for seed, cdict in iql_32.items():
            rows.extend(self._build_series_rows("iql", seed, cdict))
        for seed, cdict in fp_data.items():
            rows.extend(self._build_series_rows("iql_fp", seed, cdict))

        summary = summarize_rows(rows, checkpoint_interval=10_000, budget_env_steps=50_000)
        pp = summary["post_production"]
        mt = {(r["method"], r["cutoff_numerator"]): r for r in pp["method_thresholds"]}
        pt = {(r["cutoff_numerator"], r["event"]): r for r in pp["paired_thresholds"]}
        pr = {r["cutoff_numerator"]: r for r in pp["paired_reversals"]}

        # 2 of 5 IQL seeds qualify at cutoff 32 -> null censored median.
        self.assertEqual(mt[("iql", 32)]["first_pair_reached_seeds"], 2)
        self.assertIsNone(mt[("iql", 32)]["first_pair_median_step"])
        self.assertEqual(
            mt[("iql", 32)]["first_pair_median_unavailable_reason"],
            "fewer_than_half_reached",
        )

        # Missing seed pairs (44, 55 only in iql; 66 only in iql_fp) counted in missing_or_incomplete_count.
        p24 = pt[(24, "first_pair")]
        self.assertEqual(p24["matched_seeds"], [11, 22, 33])
        self.assertEqual(p24["unmatched_iql_only_seeds"], [44, 55])
        self.assertEqual(p24["unmatched_iql_fp_only_seeds"], [66])
        self.assertEqual(p24["missing_or_incomplete_count"], 3)
        self.assertEqual(p24["doubly_observed_pairs"], 3)
        self.assertEqual(p24["iql_earlier_count"], 1)  # seed 11
        self.assertEqual(p24["iql_fp_earlier_count"], 1)  # seed 22
        self.assertEqual(p24["tied_count"], 1)  # seed 33

        # Reversals at cutoff 24: 1 IQL-pair/FP-unint (seed 11), 1 FP-pair/IQL-unint (seed 22), 1 tied (seed 33).
        rev24 = pr[24]
        self.assertEqual(rev24["all_four_observed_seeds"], 3)
        self.assertEqual(rev24["iql_earlier_first_pair_fp_earlier_uninterrupted_count"], 1)
        self.assertEqual(rev24["iql_fp_earlier_first_pair_iql_earlier_uninterrupted_count"], 1)
        self.assertEqual(rev24["tied_on_at_least_one_count"], 1)

        # Single-method input works cleanly.
        single = summarize_rows(
            self._build_series_rows("qmix", 11, iql_32[11]),
            checkpoint_interval=10_000,
            budget_env_steps=50_000,
        )
        self.assertEqual(
            {r["method"] for r in single["post_production"]["method_thresholds"]},
            {"qmix"},
        )

        # Non-32 layout size marks 24-32 sweep inapplicable.
        non32 = summarize_rows(
            self._build_series_rows("iql", 11, {0: 8, 10_000: 10}, n_episodes=16),
            episodes_per_checkpoint=16,
            checkpoint_interval=10_000,
            budget_env_steps=10_000,
        )
        self.assertFalse(non32["post_production"]["metadata"]["threshold_sweep_applicable"])
        self.assertEqual(non32["post_production"]["seed_thresholds"], [])
        self.assertEqual(non32["post_production"]["method_thresholds"], [])
        self.assertEqual(non32["post_production"]["paired_thresholds"], [])

    def test_early_auc_reliable_full_clear_and_scripted_policy_diagnostic(self):
        # Steps 0..40k, early window 0..20k with rates [0.0, 0.5, 1.0] -> AUC = 0.5.
        counts = {0: 0, 10_000: 16, 20_000: 32, 30_000: 32, 40_000: 32}
        fc = {0: 0, 10_000: 0, 20_000: 24, 30_000: 24, 40_000: 30}
        rows = self._build_series_rows("iql", 11, counts, full_clear_by_step=fc)
        scripted = {
            "episode_data": {
                "random": [
                    {"pickup_steps": [], "food_spawned": 2, "food_remaining": 2},
                    {"pickup_steps": [8], "food_spawned": 2, "food_remaining": 1},
                ],
                "heuristic": [
                    {"pickup_steps": [5, 12], "food_spawned": 2, "food_remaining": 0},
                    {"pickup_steps": [11, 20], "food_spawned": 2, "food_remaining": 0},
                ],
            }
        }
        summary = summarize_rows(
            rows,
            checkpoint_interval=10_000,
            budget_env_steps=40_000,
            early_auc_end_env_steps=20_000,
            scripted_policy_data=scripted,
            scripted_policy_source="synthetic.json",
        )
        pp = summary["post_production"]
        self.assertAlmostEqual(
            pp["early_pickup_auc"]["methods"]["iql"]["mean_early_pickup_auc"], 0.5
        )
        rfc = pp["reliable_full_clear"]["methods"]["iql"]
        self.assertEqual(rfc["median_steps_to_reliable_full_clear"], 20_000)
        self.assertEqual(rfc["final_budget_counts"]["pickup_numerator"], 32)
        self.assertEqual(rfc["final_budget_counts"]["full_clear_numerator"], 30)
        self.assertEqual(rfc["final_budget_counts"]["episode_denominator"], 32)

        sp = pp["scripted_policy_diagnostic"]
        self.assertTrue(sp["included"])
        self.assertEqual(sp["policies"]["random"]["episodes"], 2)
        self.assertEqual(sp["policies"]["random"]["pickup_episodes"], 1)
        self.assertEqual(sp["policies"]["random"]["two_pickup_episodes"], 0)
        self.assertEqual(sp["policies"]["random"]["full_clear_episodes"], 0)
        self.assertEqual(sp["policies"]["random"]["first_pickup_by_step_10_episodes"], 1)
        self.assertEqual(sp["policies"]["heuristic"]["two_pickup_episodes"], 2)
        self.assertEqual(sp["policies"]["heuristic"]["full_clear_episodes"], 2)
        self.assertEqual(sp["policies"]["heuristic"]["first_pickup_by_step_10_episodes"], 1)

    @unittest.skipUnless(
        (REPO_ROOT / "runs" / "production" / "summary.json").is_file(),
        "Saved production runs not present.",
    )
    def test_production_acceptance_table_and_frozen_compatibility(self):
        """04-summary-metrics §5.1 & §5.3: frozen parity + exact production acceptance table."""
        frozen = json.loads(
            (REPO_ROOT / "runs" / "production" / "summary.json").read_text(encoding="utf-8")
        )
        fresh = summarize_directory(REPO_ROOT / "runs" / "production")

        # Compare via JSON round-trip so dict int/str keys match frozen JSON identically.
        fresh_json = json.loads(json.dumps(fresh))
        for key in frozen:
            self.assertEqual(fresh_json[key], frozen[key], f"Pre-existing key {key!r} drifted")

        pp = fresh["post_production"]
        mt = {(r["method"], r["cutoff_numerator"]): r for r in pp["method_thresholds"]}
        pt = {(r["cutoff_numerator"], r["event"]): r for r in pp["paired_thresholds"]}

        # 24/32 medians & next-ten follow-up.
        self.assertEqual(mt[("iql", 24)]["first_pair_median_step"], 320_000)
        self.assertEqual(mt[("iql_fp", 24)]["first_pair_median_step"], 300_000)
        self.assertEqual(mt[("iql", 24)]["first_five_median_step"], 340_000)
        self.assertEqual(mt[("iql_fp", 24)]["first_five_median_step"], 300_000)
        self.assertEqual(pt[(24, "first_five")]["median_paired_diff_fp_minus_iql"], 0)
        self.assertEqual(mt[("iql", 24)]["uninterrupted_median_step"], 360_000)
        self.assertEqual(mt[("iql_fp", 24)]["uninterrupted_median_step"], 360_000)
        self.assertAlmostEqual(mt[("iql", 24)]["next_ten_mean_fraction"], 0.96, places=6)
        self.assertAlmostEqual(mt[("iql_fp", 24)]["next_ten_mean_fraction"], 0.80, places=6)
        self.assertEqual(mt[("iql", 24)]["next_ten_eligible_seeds"], 5)
        self.assertEqual(mt[("iql_fp", 24)]["next_ten_eligible_seeds"], 5)

        # 29/32 medians.
        self.assertEqual(mt[("iql", 29)]["first_pair_median_step"], 420_000)
        self.assertEqual(mt[("iql", 29)]["first_five_median_step"], 470_000)
        self.assertEqual(mt[("iql", 29)]["uninterrupted_median_step"], 740_000)
        self.assertEqual(mt[("iql_fp", 29)]["first_pair_median_step"], 450_000)
        self.assertEqual(mt[("iql_fp", 29)]["first_five_median_step"], 590_000)
        self.assertEqual(mt[("iql_fp", 29)]["uninterrupted_median_step"], 620_000)

        # 32/32 first five: 2/5 reached, both medians null.
        self.assertEqual(mt[("iql", 32)]["first_five_reached_seeds"], 2)
        self.assertEqual(mt[("iql", 32)]["total_seeds"], 5)
        self.assertIsNone(mt[("iql", 32)]["first_five_median_step"])
        self.assertEqual(mt[("iql_fp", 32)]["first_five_reached_seeds"], 2)
        self.assertEqual(mt[("iql_fp", 32)]["total_seeds"], 5)
        self.assertIsNone(mt[("iql_fp", 32)]["first_five_median_step"])

        # Reliable full clear & exact final-budget counts.
        rfc = pp["reliable_full_clear"]["methods"]
        self.assertEqual(rfc["iql"]["median_steps_to_reliable_full_clear"], 450_000)
        self.assertEqual(rfc["iql_fp"]["median_steps_to_reliable_full_clear"], 590_000)
        self.assertEqual(rfc["iql"]["final_budget_counts"]["pickup_numerator"], 156)
        self.assertEqual(rfc["iql"]["final_budget_counts"]["full_clear_numerator"], 148)
        self.assertEqual(rfc["iql"]["final_budget_counts"]["episode_denominator"], 160)
        self.assertEqual(rfc["iql_fp"]["final_budget_counts"]["pickup_numerator"], 154)
        self.assertEqual(rfc["iql_fp"]["final_budget_counts"]["full_clear_numerator"], 151)
        self.assertEqual(rfc["iql_fp"]["final_budget_counts"]["episode_denominator"], 160)

        # Early normalized AUC (0..200k).
        eauc = pp["early_pickup_auc"]["methods"]
        self.assertAlmostEqual(eauc["iql"]["mean_early_pickup_auc"], 0.1444, places=4)
        self.assertAlmostEqual(eauc["iql_fp"]["mean_early_pickup_auc"], 0.1344, places=4)


if __name__ == "__main__":
    unittest.main()
