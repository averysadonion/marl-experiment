"""Verification tests for iql_fp replay fingerprints (01-fingerprint step 5)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as SN
import unittest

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

import run_experiment as launcher  # noqa: E402
from study.evaluate import EVALUATION_EPISODE_FIELDS, evaluate_checkpoint  # noqa: E402
from study.fingerprint import (  # noqa: E402
    FINGERPRINT_DIM,
    FINGERPRINT_HORIZON,
    append_fingerprint,
    fingerprint_features,
)


REDUCED_ENV_ID = "lbforaging:Foraging-2s-8x8-2p-2f-coop-v3"


class TestAppendFingerprintUnit(unittest.TestCase):
    """01-fingerprint step 1: observation transform values, float32 dtype, immutability, and validation."""

    def test_append_values_dtype_and_immutability(self):
        raw_obs = [
            np.array([1.0, 2.0, 3.0], dtype=np.float64),
            np.array([4.0, 5.0, 6.0], dtype=np.float32),
        ]
        originals = [o.copy() for o in raw_obs]

        out = append_fingerprint(raw_obs, training_step=500_000, training_epsilon=0.05)

        self.assertEqual(len(out), 2)
        for idx, vec in enumerate(out):
            self.assertEqual(vec.dtype, np.float32)
            self.assertEqual(vec.shape, (3 + FINGERPRINT_DIM,))
            # Raw observations are preserved and inputs are never mutated in place.
            np.testing.assert_array_equal(raw_obs[idx], originals[idx])
            np.testing.assert_allclose(vec[:3], originals[idx].astype(np.float32))
            # Both agents see the exact same scalars; 500k / 1M == 0.5 even for a 500k budget.
            np.testing.assert_allclose(
                vec[3:], np.array([0.5, 0.05], dtype=np.float32), rtol=0, atol=1e-7
            )
            self.assertIsNot(vec, raw_obs[idx])

    def test_200k_checkpoint_example_features(self):
        # 01-fingerprint step 4 example: 200k checkpoint with scheduled epsilon 0.30 -> [0.20, 0.30].
        feats = fingerprint_features(200_000, 0.30)
        self.assertEqual(feats.dtype, np.float32)
        np.testing.assert_allclose(
            feats, np.array([0.20, 0.30], dtype=np.float32), rtol=0, atol=1e-7
        )
        self.assertEqual(FINGERPRINT_HORIZON, 1_000_000)

    def test_rejects_invalid_inputs(self):
        valid_obs = [np.zeros(4, dtype=np.float32)]
        with self.assertRaises(ValueError):
            append_fingerprint(valid_obs, -1, 0.5)
        with self.assertRaises(ValueError):
            append_fingerprint(valid_obs, 0, -0.01)
        with self.assertRaises(ValueError):
            append_fingerprint(valid_obs, 0, 1.01)
        with self.assertRaises(ValueError):
            append_fingerprint([np.zeros((2, 2), dtype=np.float32)], 0, 0.5)


class TestReplayPreservationAndControllerInputs(unittest.TestCase):
    """01-fingerprint steps 2, 3, and 5: collection-time features survive replay in online & target MACs."""

    def test_replay_preserves_collection_features_for_online_and_target_networks(self):
        from components.episode_buffer import ReplayBuffer
        from components.transforms import OneHot
        from controllers import REGISTRY as mac_REGISTRY
        from learners import REGISTRY as le_REGISTRY
        from runners.episode_runner import EpisodeRunner

        np.random.seed(42)
        th.manual_seed(42)

        args = SN(
            batch_size_run=1,
            batch_size=1,
            buffer_size=10,
            buffer_cpu_only=True,
            device="cpu",
            use_cuda=False,
            common_reward=True,
            reward_scalarisation="sum",
            env="gymma",
            env_args={
                "key": REDUCED_ENV_ID,
                "time_limit": 5,
                "pretrained_wrapper": None,
                "seed": 42,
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
            learner="q_learner",
            mixer=None,
            lr=0.0005,
            gamma=0.99,
            grad_norm_clip=10,
            double_q=True,
            standardise_returns=False,
            standardise_rewards=True,
            target_update_interval_or_tau=200,
            learner_log_interval=10000,
            log_interval=10000,
            runner_log_interval=10000,
            render=False,
            name="iql_fp",
            seed=42,
            study_mode=True,
            study_use_fingerprint=True,
        )
        logger = SN(
            console_logger=SN(info=lambda *a, **k: None),
            log_stat=lambda *a, **k: None,
            print_recent_stats=lambda: None,
        )

        runner = EpisodeRunner(args=args, logger=logger)
        try:
            env_info = runner.get_env_info()
            raw_obs_shape = int(env_info["obs_shape"])
            args.n_agents = env_info["n_agents"]
            args.n_actions = env_info["n_actions"]
            args.state_shape = env_info["state_shape"]

            # Widen only local obs by 2; mixer state remains 2 * raw_obs_shape (01-fingerprint step 2).
            scheme = {
                "state": {"vshape": env_info["state_shape"]},
                "obs": {"vshape": raw_obs_shape + FINGERPRINT_DIM, "group": "agents"},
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
            learner = le_REGISTRY["q_learner"](mac, buffer.scheme, logger, args)

            # Collect a short episode starting at step 1000 so successive observations get distinct features.
            start_step = 1000
            runner.t_env = start_step
            episode_batch = runner.run(test_mode=False)
            ep_len = runner.t
            self.assertGreaterEqual(ep_len, 1)
            self.assertEqual(runner.t_env, start_step + ep_len)
            # Raw state stays intact without fingerprint features.
            self.assertEqual(episode_batch["state"].shape[-1], 2 * raw_obs_shape)

            buffer.insert_episode_batch(episode_batch)

            # Advance the training clock far past collection before sampling from replay (01-fingerprint step 5).
            later_step = 750_000
            runner.t_env = later_step
            mac.action_selector.epsilon = float(mac.action_selector.schedule.eval(later_step))

            sampled = buffer.sample(1)
            max_ep_t = sampled.max_t_filled()
            sampled = sampled[:, :max_ep_t]
            self.assertEqual(max_ep_t, ep_len + 1)

            # Instrument both online and target agents to capture exact inputs during QLearner.train.
            online_inputs: list[th.Tensor] = []
            target_inputs: list[th.Tensor] = []

            orig_online_forward = learner.mac.agent.forward
            orig_target_forward = learner.target_mac.agent.forward

            def capture_online(inputs, hidden):
                online_inputs.append(inputs.detach().cpu().clone())
                return orig_online_forward(inputs, hidden)

            def capture_target(inputs, hidden):
                target_inputs.append(inputs.detach().cpu().clone())
                return orig_target_forward(inputs, hidden)

            learner.mac.agent.forward = capture_online
            learner.target_mac.agent.forward = capture_target
            learner.train(sampled, t_env=later_step, episode_num=1)

            # Both controllers must run across all t = 0..ep_len (including final next observation at t = ep_len).
            self.assertEqual(len(online_inputs), ep_len + 1)
            self.assertEqual(len(target_inputs), ep_len + 1)

            fp_slice = slice(raw_obs_shape, raw_obs_shape + FINGERPRINT_DIM)
            for t in range(ep_len + 1):
                collected_step = start_step + t
                expected_eps = float(mac.action_selector.schedule.eval(collected_step))
                expected_fp = np.array(
                    [collected_step / float(FINGERPRINT_HORIZON), expected_eps],
                    dtype=np.float32,
                )
                for agent_idx in range(args.n_agents):
                    np.testing.assert_allclose(
                        online_inputs[t][agent_idx, fp_slice].numpy(),
                        expected_fp,
                        rtol=0,
                        atol=1e-6,
                    )
                    np.testing.assert_allclose(
                        target_inputs[t][agent_idx, fp_slice].numpy(),
                        expected_fp,
                        rtol=0,
                        atol=1e-6,
                    )
            # Confirm successive timesteps carried strictly distinct fingerprints and not the later clock.
            self.assertFalse(
                np.allclose(
                    online_inputs[0][0, fp_slice].numpy(),
                    online_inputs[ep_len][0, fp_slice].numpy(),
                )
            )
            self.assertLess(float(online_inputs[ep_len][0, raw_obs_shape]), 0.1)
        finally:
            runner.close_env()


class TestMethodInputWidthsAndSharedEvaluator(unittest.TestCase):
    """01-fingerprint steps 4 & 5: stock width parity for other 3 methods + real iql_fp evaluation."""

    def test_other_three_methods_keep_stock_widths_while_iql_fp_adds_two(self):
        resolved = {
            method: launcher.resolve_only_config(
                phase="pilot", method=method, seed=901, repo_root=REPO_ROOT
            )
            for method in ("iql", "iql_fp", "vdn", "qmix")
        }
        raw_obs = resolved["iql"]["study_resolved_shapes"]["raw_obs_shape"]
        n_agents = resolved["iql"]["study_resolved_shapes"]["n_agents"]

        for stock_method in ("iql", "vdn", "qmix"):
            shapes = resolved[stock_method]["study_resolved_shapes"]
            self.assertEqual(shapes["obs_shape"], raw_obs)
            self.assertEqual(shapes["mac_input_shape"], raw_obs + n_agents)
            self.assertEqual(shapes["state_shape"], 2 * raw_obs)

        fp_shapes = resolved["iql_fp"]["study_resolved_shapes"]
        self.assertEqual(fp_shapes["obs_shape"], raw_obs + FINGERPRINT_DIM)
        self.assertEqual(fp_shapes["mac_input_shape"], raw_obs + FINGERPRINT_DIM + n_agents)
        self.assertEqual(fp_shapes["state_shape"], 2 * raw_obs)

    def test_evaluation_holds_checkpoint_fingerprint_constant_at_200k(self):
        """01-fingerprint step 4: 200k checkpoint with eps=0.30 feeds [0.20, 0.30] across all eval steps."""
        from components.episode_buffer import ReplayBuffer
        from components.transforms import OneHot
        from controllers import REGISTRY as mac_REGISTRY
        from envs import REGISTRY as env_REGISTRY

        th.manual_seed(11)
        env = env_REGISTRY["gymma"](
            key=REDUCED_ENV_ID,
            time_limit=10,
            pretrained_wrapper=None,
            seed=9000,
            common_reward=True,
            reward_scalarisation="sum",
            disable_env_checker=True,
        )
        try:
            env_info = env.get_env_info()
        finally:
            env.close()

        raw_obs = int(env_info["obs_shape"])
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
            "obs": {"vshape": raw_obs + FINGERPRINT_DIM, "group": "agents"},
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
            buffer_size=4,
            max_seq_length=11,
            preprocess=preprocess,
            device="cpu",
        )
        mac = mac_REGISTRY["basic_mac"](buf.scheme, groups, args)

        captured_fps: list[np.ndarray] = []
        fp_slice = slice(raw_obs, raw_obs + FINGERPRINT_DIM)

        def record_hook(_module, module_inputs):
            tensor_in = module_inputs[0].detach().cpu().numpy()
            captured_fps.append(tensor_in[:, fp_slice].copy())

        handle = mac.agent.register_forward_pre_hook(record_hook)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                settings = {
                    "method": "iql_fp",
                    "training_seed": 901,
                    "layout_seeds": [9000, 9001, 9002],
                    "env_id": REDUCED_ENV_ID,
                    "time_limit": 10,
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
            handle.remove()

        self.assertEqual(len(rows), 3)
        self.assertGreater(len(captured_fps), 0)
        expected = np.tile(np.array([[0.20, 0.30]], dtype=np.float32), (args.n_agents, 1))
        for fp_arr in captured_fps:
            np.testing.assert_allclose(fp_arr, expected, rtol=0, atol=1e-6)

    def test_single_iql_fp_seed_end_to_end_through_shared_evaluator(self):
        """01-fingerprint step 5: run one real iql_fp seed through launcher + shared evaluator."""
        with tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp) / "runs"
            manifest = launcher.launch_run(
                phase="integration",
                method="iql_fp",
                seed=9902,
                runs_root=runs_root,
                budget_override=100,
                checkpoint_interval_override=100,
                repo_root=REPO_ROOT,
            )

            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["method"], "iql_fp")
            self.assertTrue(manifest["use_fingerprint"])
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
            for row in rows_0 + rows_100:
                self.assertEqual(tuple(row.keys()), EVALUATION_EPISODE_FIELDS)
                self.assertEqual(row["method"], "iql_fp")
                self.assertEqual(row["training_seed"], 9902)


if __name__ == "__main__":
    unittest.main()
