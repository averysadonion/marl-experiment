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


if __name__ == "__main__":
    unittest.main()
