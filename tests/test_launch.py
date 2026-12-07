"""Verification tests for the experiment run launcher and EPyMARL patch (03-launcher step 5)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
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

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_experiment as launcher  # noqa: E402


def _state_dict_sha256(state_dict: dict[str, th.Tensor]) -> str:
    hasher = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        hasher.update(key.encode("utf-8"))
        hasher.update(state_dict[key].detach().cpu().numpy().tobytes())
    return hasher.hexdigest()


def _create_stub_study_package(stub_root: Path, fail_eval: bool = False) -> Path:
    """Create a temporary stub `study` package on PYTHONPATH without touching repo study/."""
    pkg = stub_root / "study"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")

    (pkg / "fingerprint.py").write_text(
        """
import json
import os
import numpy as np


def append_fingerprint(observations, training_step, training_epsilon):
    log_path = os.environ.get("TEST_FP_LOG_PATH")
    if log_path:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "training_step": int(training_step),
                        "training_epsilon": float(training_epsilon),
                        "n_agents": len(observations),
                        "raw_lengths": [int(len(o)) for o in observations],
                    }
                )
                + "\\n"
            )
    progress = np.float32(float(training_step) / 1_000_000.0)
    eps = np.float32(float(training_epsilon))
    suffix = np.array([progress, eps], dtype=np.float32)
    return [
        np.concatenate([np.asarray(obs, dtype=np.float32), suffix])
        for obs in observations
    ]
""".lstrip(),
        encoding="utf-8",
    )

    if fail_eval:
        eval_body = """
def evaluate_checkpoint(mac, scheme, groups, settings, training_step, run_dir):
    raise RuntimeError("Simulated evaluator failure")
""".lstrip()
    else:
        eval_body = """
import hashlib
import json
from pathlib import Path


def _state_dict_sha256(state_dict):
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        h.update(k.encode("utf-8"))
        h.update(state_dict[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def evaluate_checkpoint(mac, scheme, groups, settings, training_step, run_dir):
    run_path = Path(run_dir)
    eval_dir = run_path / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for layout_seed in settings["layout_seeds"]:
        rows.append(
            {
                "method": settings["method"],
                "training_seed": settings["training_seed"],
                "training_env_steps": int(training_step),
                "evaluation_layout_seed": int(layout_seed),
                "episode_length": 50,
                "initial_food_count": 2,
                "pickup_steps": [],
                "food_remaining": 2,
                "undiscounted_team_return": 0.0,
            }
        )
    out_file = eval_dir / f"{training_step}.jsonl"
    tmp_file = eval_dir / f".{training_step}.jsonl.tmp"
    with tmp_file.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\\n")
    tmp_file.replace(out_file)

    # Record model weight digest and settings observed by the evaluator for parity checks.
    audit_file = eval_dir / f"{training_step}.audit.json"
    audit_file.write_text(
        json.dumps(
            {
                "training_step": int(training_step),
                "agent_sha256": _state_dict_sha256(mac.agent.state_dict()),
                "obs_vshape": scheme["obs"]["vshape"],
                "state_vshape": scheme["state"]["vshape"],
                "settings": settings,
            },
            indent=2,
            sort_keys=True,
        )
        + "\\n",
        encoding="utf-8",
    )
""".lstrip()

    (pkg / "evaluate.py").write_text(eval_body, encoding="utf-8")
    return stub_root


class TestConfigAndValidation(unittest.TestCase):
    """03-launcher steps 1, 2, 4, and 5: frozen settings, seed validation, patch check, and 4-method parity."""

    def test_layout_lists_are_disjoint_and_32_each(self):
        exp_cfg, _ = launcher.load_study_configs(REPO_ROOT)
        launcher.validate_layout_lists(exp_cfg)
        pilot = exp_cfg["pilot"]["evaluation_layout_seeds"]
        prod = exp_cfg["production"]["evaluation_layout_seeds"]
        self.assertEqual(len(pilot), 32)
        self.assertEqual(len(prod), 32)
        self.assertEqual(len(set(pilot) & set(prod)), 0)

    def test_seed_and_frozen_budget_validation(self):
        exp_cfg, lbf_cfg = launcher.load_study_configs(REPO_ROOT)
        self.assertEqual(exp_cfg["pilot"]["budget_decision"], "1M")
        self.assertEqual(exp_cfg["pilot"]["selected_production_budget_env_steps"], 1_000_000)
        self.assertEqual(exp_cfg["production"]["training_seeds"], [11, 22, 33, 44, 55])

        # Valid pilot seed succeeds.
        spec = launcher.validate_run_request(exp_cfg, lbf_cfg, "pilot", "iql", 901)
        self.assertEqual(spec["budget_env_steps"], 500_000)

        # Production seed is rejected for pilot phase and vice versa.
        with self.assertRaises(ValueError):
            launcher.validate_run_request(exp_cfg, lbf_cfg, "pilot", "iql", 11)
        with self.assertRaises(ValueError):
            launcher.validate_run_request(exp_cfg, lbf_cfg, "production", "iql", 901)

        # Frozen pilot/production budgets cannot be overridden from CLI.
        with self.assertRaises(ValueError):
            launcher.validate_run_request(
                exp_cfg, lbf_cfg, "production", "qmix", 11, budget_override=1000
            )
        with self.assertRaises(ValueError):
            launcher.validate_run_request(
                exp_cfg, lbf_cfg, "pilot", "vdn", 901, checkpoint_interval_override=500
            )

        # Disposable integration phase allows small budget/checkpoint overrides.
        int_spec = launcher.validate_run_request(
            exp_cfg,
            lbf_cfg,
            "integration",
            "iql_fp",
            9901,
            budget_override=75,
            checkpoint_interval_override=25,
        )
        self.assertEqual(int_spec["epymarl_config"], "iql")
        self.assertTrue(int_spec["use_fingerprint"])
        self.assertEqual(int_spec["budget_env_steps"], 75)
        self.assertEqual(int_spec["checkpoint_interval_env_steps"], 25)

    def test_upstream_revision_and_patch_verification(self):
        exp_cfg, _ = launcher.load_study_configs(REPO_ROOT)
        info = launcher.verify_upstream_epymarl(REPO_ROOT, exp_cfg)
        self.assertEqual(
            info["epymarl_commit"], "cbc38c09588064eab978501d0f12c2cf58fa7fc2"
        )
        self.assertEqual(len(info["patch_sha256"]), 64)

        bad_cfg = copy.deepcopy(exp_cfg)
        bad_cfg["upstream"]["epymarl_commit"] = "0" * 40
        with self.assertRaises(RuntimeError):
            launcher.verify_upstream_epymarl(REPO_ROOT, bad_cfg)

    def test_method_training_override_guardrails(self):
        """Reject overrides on IQL/iql_fp and reject non-whitelisted keys on VDN/QMIX."""
        exp_cfg, lbf_cfg = launcher.load_study_configs(REPO_ROOT)

        for method in ("vdn", "qmix"):
            spec = launcher.validate_run_request(exp_cfg, lbf_cfg, "production", method, 11)
            self.assertEqual(spec["method_training_overrides"], {"target_update_interval_or_tau": 0.01})
        for method in ("iql", "iql_fp"):
            spec = launcher.validate_run_request(exp_cfg, lbf_cfg, "production", method, 11)
            self.assertEqual(spec["method_training_overrides"], {})

        # Any method-specific override on iql or iql_fp must be rejected.
        for iql_variant in ("iql", "iql_fp"):
            bad_cfg = copy.deepcopy(exp_cfg)
            bad_cfg["methods"][iql_variant]["training_overrides"] = {
                "target_update_interval_or_tau": 0.01
            }
            with self.assertRaises(ValueError):
                launcher.validate_run_request(bad_cfg, lbf_cfg, "pilot", iql_variant, 901)
            # Even launching another method fails fast if experiment.toml violates the IQL invariant.
            with self.assertRaises(ValueError):
                launcher.validate_run_request(bad_cfg, lbf_cfg, "pilot", "qmix", 901)

        # Non-whitelisted keys (protocol invariants) must be rejected on reference methods.
        for bad_key, bad_val in (
            ("hidden_dim", 128),
            ("use_rnn", False),
            ("epsilon_anneal_time", 50_000),
            ("buffer_size", 1000),
            ("common_reward", False),
        ):
            bad_cfg = copy.deepcopy(exp_cfg)
            bad_cfg["methods"]["vdn"]["training_overrides"] = {bad_key: bad_val}
            with self.assertRaises(ValueError):
                launcher.validate_run_request(bad_cfg, lbf_cfg, "pilot", "vdn", 901)

        # Non-positive or boolean values for whitelisted keys must be rejected.
        for bad_val in (0, -0.01, True):
            bad_cfg = copy.deepcopy(exp_cfg)
            bad_cfg["methods"]["qmix"]["training_overrides"] = {
                "target_update_interval_or_tau": bad_val
            }
            with self.assertRaises(ValueError):
                launcher.validate_run_request(bad_cfg, lbf_cfg, "pilot", "qmix", 901)

        # Valid whitelisted overrides on VDN are accepted and applied on top of [training].
        vdn_cfg = copy.deepcopy(exp_cfg)
        vdn_cfg["methods"]["vdn"]["training_overrides"] = {
            "lr": 0.0003,
            "target_update_interval_or_tau": 0.01,
        }
        vdn_spec = launcher.validate_run_request(vdn_cfg, lbf_cfg, "pilot", "vdn", 901)
        epymarl_overrides = launcher.build_epymarl_overrides(
            vdn_cfg,
            vdn_spec,
            run_dir=None,
            resolved_config_path=Path("/tmp/resolved.json"),
            runtime_stats_path=None,
            resolve_only=True,
        )
        self.assertEqual(epymarl_overrides["lr"], 0.0003)
        self.assertEqual(epymarl_overrides["target_update_interval_or_tau"], 0.01)

    def test_four_method_resolved_config_parity(self):
        """Verify resolved production settings for both IQL variants, VDN and QMIX."""
        resolved = {
            method: launcher.resolve_only_config(
                phase="production", method=method, seed=11, repo_root=REPO_ROOT
            )
            for method in ("iql", "iql_fp", "vdn", "qmix")
        }

        # Protocol invariants that must remain identical across all four methods.
        protocol_invariant_keys = (
            "agent",
            "use_rnn",
            "hidden_dim",
            "action_selector",
            "epsilon_start",
            "epsilon_finish",
            "epsilon_anneal_time",
            "evaluation_epsilon",
            "buffer_size",
            "batch_size",
            "common_reward",
            "reward_scalarisation",
            "gamma",
            "grad_norm_clip",
            "double_q",
            "standardise_rewards",
            "standardise_returns",
            "obs_agent_id",
            "obs_last_action",
            "obs_individual_obs",
            "t_max",
            "study_checkpoint_interval",
            "study_fingerprint_horizon",
            "study_eval_layout_seeds",
        )
        for key in protocol_invariant_keys:
            values = {m: resolved[m][key] for m in resolved}
            self.assertEqual(
                len({json.dumps(v, sort_keys=True) for v in values.values()}),
                1,
                f"Mismatch across methods for {key}: {values}",
            )

        # Strict IQL vs iql_fp parity across ALL shared + whitelisted training hyperparameters.
        for key in protocol_invariant_keys + tuple(
            sorted(launcher.ALLOWED_METHOD_TRAINING_OVERRIDE_KEYS)
        ):
            self.assertEqual(
                resolved["iql"][key],
                resolved["iql_fp"][key],
                f"IQL pair diverged on {key}: {resolved['iql'][key]!r} vs {resolved['iql_fp'][key]!r}",
            )

        # Confirm reduced sight, summed common reward once, GRU width 64, lr 0.0005, 1M fp horizon.
        for method, cfg in resolved.items():
            self.assertEqual(cfg["name"], method)
            self.assertEqual(cfg["study_method"], method)
            self.assertTrue(cfg["common_reward"])
            self.assertEqual(cfg["reward_scalarisation"], "sum")
            self.assertEqual(
                cfg["env_args"]["key"], "lbforaging:Foraging-2s-8x8-2p-2f-coop-v3"
            )
            self.assertEqual(cfg["env_args"]["time_limit"], 50)
            self.assertEqual(cfg["agent"], "rnn")
            self.assertTrue(cfg["use_rnn"])
            self.assertEqual(cfg["hidden_dim"], 64)
            self.assertEqual(cfg["lr"], 0.0005)
            self.assertEqual(cfg["study_fingerprint_horizon"], 1_000_000)
            self.assertEqual(cfg["t_max"], 1_000_000)

        # Production uses hard target updates for the IQL pair and soft updates for both reference methods.
        self.assertEqual(resolved["iql"]["target_update_interval_or_tau"], 200)
        self.assertEqual(resolved["iql_fp"]["target_update_interval_or_tau"], 200)
        self.assertEqual(resolved["vdn"]["target_update_interval_or_tau"], 0.01)
        self.assertEqual(resolved["qmix"]["target_update_interval_or_tau"], 0.01)

        # Verify distinct mixer and fingerprint shapes; QMIX state == 2 * raw_obs_shape.
        self.assertIsNone(resolved["iql"]["mixer"])
        self.assertIsNone(resolved["iql_fp"]["mixer"])
        self.assertEqual(resolved["vdn"]["mixer"], "vdn")
        self.assertEqual(resolved["qmix"]["mixer"], "qmix")

        raw_obs_shape = resolved["iql"]["study_resolved_shapes"]["raw_obs_shape"]
        for method in ("iql", "vdn", "qmix"):
            shapes = resolved[method]["study_resolved_shapes"]
            self.assertFalse(resolved[method]["study_use_fingerprint"])
            self.assertEqual(shapes["obs_shape"], raw_obs_shape)
            self.assertEqual(shapes["state_shape"], 2 * raw_obs_shape)

        fp_shapes = resolved["iql_fp"]["study_resolved_shapes"]
        self.assertTrue(resolved["iql_fp"]["study_use_fingerprint"])
        self.assertEqual(fp_shapes["obs_shape"], raw_obs_shape + 2)
        self.assertEqual(
            fp_shapes["mac_input_shape"],
            resolved["iql"]["study_resolved_shapes"]["mac_input_shape"] + 2,
        )
        self.assertEqual(fp_shapes["state_shape"], 2 * raw_obs_shape)


class TestRunDirectoryClaimAndAttempts(unittest.TestCase):
    """03-launcher steps 3 & 5: exclusive claiming, duplicate launch, failed attempt preservation."""

    def test_parallel_claim_is_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "pilot" / "iql" / "reduced" / "seed-901"

            def try_claim(_):
                try:
                    launcher.claim_run_directory(target, new_attempt=False)
                    return "claimed"
                except FileExistsError:
                    return "rejected"

            with ThreadPoolExecutor(max_workers=6) as pool:
                outcomes = list(pool.map(try_claim, range(6)))

            self.assertEqual(outcomes.count("claimed"), 1)
            self.assertEqual(outcomes.count("rejected"), 5)
            self.assertTrue((target / "models").is_dir())
            self.assertTrue((target / "evaluation").is_dir())

    def test_failed_launch_and_duplicate_launch_preserve_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runs_root = tmp_path / "runs"
            good_stub = _create_stub_study_package(tmp_path / "good_stub", fail_eval=False)
            bad_stub = _create_stub_study_package(tmp_path / "bad_stub", fail_eval=True)

            # 1) First successful short run.
            old_py = os.environ.get("PYTHONPATH")
            try:
                os.environ["PYTHONPATH"] = str(good_stub)
                manifest1 = launcher.launch_run(
                    phase="integration",
                    method="iql",
                    seed=9901,
                    runs_root=runs_root,
                    budget_override=50,
                    checkpoint_interval_override=50,
                    repo_root=REPO_ROOT,
                )
            finally:
                if old_py is None:
                    os.environ.pop("PYTHONPATH", None)
                else:
                    os.environ["PYTHONPATH"] = old_py

            self.assertEqual(manifest1["status"], "completed")
            run_dir = Path(manifest1["paths"]["run_dir"])
            original_manifest_bytes = (run_dir / "manifest.json").read_bytes()
            original_eval_bytes = (run_dir / "evaluation" / "0.jsonl").read_bytes()

            # 2) Duplicate launch refuses and preserves first attempt verbatim.
            with self.assertRaises(FileExistsError):
                launcher.launch_run(
                    phase="integration",
                    method="iql",
                    seed=9901,
                    runs_root=runs_root,
                    budget_override=50,
                    checkpoint_interval_override=50,
                    repo_root=REPO_ROOT,
                )
            self.assertEqual(
                (run_dir / "manifest.json").read_bytes(), original_manifest_bytes
            )
            self.assertEqual(
                (run_dir / "evaluation" / "0.jsonl").read_bytes(), original_eval_bytes
            )

            # 3) Failed --new-attempt preserves attempt 1 in seed-9901.attempt-001 and marks attempt 2 failed.
            old_py = os.environ.get("PYTHONPATH")
            try:
                os.environ["PYTHONPATH"] = str(bad_stub)
                with self.assertRaises(RuntimeError):
                    launcher.launch_run(
                        phase="integration",
                        method="iql",
                        seed=9901,
                        runs_root=runs_root,
                        new_attempt=True,
                        budget_override=50,
                        checkpoint_interval_override=50,
                        repo_root=REPO_ROOT,
                    )
            finally:
                if old_py is None:
                    os.environ.pop("PYTHONPATH", None)
                else:
                    os.environ["PYTHONPATH"] = old_py

            archived_attempt = run_dir.parent / "seed-9901.attempt-001"
            self.assertTrue(archived_attempt.is_dir())
            self.assertEqual(
                (archived_attempt / "manifest.json").read_bytes(),
                original_manifest_bytes,
            )
            self.assertEqual(
                (archived_attempt / "evaluation" / "0.jsonl").read_bytes(),
                original_eval_bytes,
            )

            failed_manifest = json.loads(
                (run_dir / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(failed_manifest["attempt"], 2)
            self.assertEqual(failed_manifest["status"], "failed")
            self.assertNotEqual(failed_manifest["exit_code"], 0)
            self.assertIn(str(archived_attempt), failed_manifest["previous_attempts"])


class TestVariableLengthEpisodeCheckpoints(unittest.TestCase):
    """03-launcher steps 4 & 5: force mid-episode, episode-ending, and mid-episode final-budget boundaries."""

    def test_mid_episode_and_partial_final_episode_boundaries(self):
        if str(EPYMARL_SRC) not in sys.path:
            sys.path.insert(0, str(EPYMARL_SRC))

        from components.episode_buffer import ReplayBuffer
        from components.transforms import OneHot
        from controllers import REGISTRY as mac_REGISTRY
        import run as epy_run
        from runners.episode_runner import EpisodeRunner

        class VariableLengthEnv:
            """Deterministic fake env with variable episode lengths [17, 13, 25]."""

            def __init__(self, lengths):
                self._lengths = list(lengths)
                self._ep_idx = -1
                self._step = 0
                self.episode_limit = max(lengths)
                self.n_agents = 2
                self.n_actions = 4
                self.obs_shape = 6

            def get_env_info(self):
                return {
                    "state_shape": self.n_agents * self.obs_shape,
                    "obs_shape": self.obs_shape,
                    "n_actions": self.n_actions,
                    "n_agents": self.n_agents,
                    "episode_limit": self.episode_limit,
                }

            def reset(self):
                self._ep_idx += 1
                self._step = 0
                self._obs = [
                    np.full(self.obs_shape, float(self._ep_idx), dtype=np.float32)
                    for _ in range(self.n_agents)
                ]

            def get_obs(self):
                return self._obs

            def get_state(self):
                return np.concatenate(self._obs, axis=0).astype(np.float32)

            def get_avail_actions(self):
                return [[1] * self.n_actions for _ in range(self.n_agents)]

            def step(self, actions):
                self._step += 1
                limit = self._lengths[self._ep_idx]
                terminated = self._step >= limit
                self._obs = [
                    np.full(self.obs_shape, float(self._step), dtype=np.float32)
                    for _ in range(self.n_agents)
                ]
                return self._obs, 0.0, terminated, False, {}

            def close(self):
                pass

        class RecordingLearner:
            def __init__(self, mac):
                self.mac = mac
                self.train_calls = 0
                self.train_steps = []

            def train(self, batch, t_env, episode):
                self.train_calls += 1
                self.train_steps.append(int(t_env))
                # Mutate one parameter deterministically so checkpoints reflect learner updates.
                with th.no_grad():
                    for p in self.mac.parameters():
                        p.add_(1.0)
                        break

            def save_models(self, path):
                self.mac.save_models(path)

        class DummyLogger:
            def __init__(self):
                self.console_logger = SN(info=lambda *a, **k: None)

            def log_stat(self, *a, **k):
                pass

            def print_recent_stats(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            stats_path = run_dir / "stats.json"

            args = SN(
                batch_size_run=1,
                batch_size=1,
                buffer_size=10,
                buffer_cpu_only=True,
                device="cpu",
                common_reward=True,
                reward_scalarisation="sum",
                env="gymma",
                env_args={"key": "fake", "time_limit": 25, "pretrained_wrapper": None},
                agent="rnn",
                use_rnn=True,
                hidden_dim=8,
                agent_output_type="q",
                action_selector="epsilon_greedy",
                epsilon_start=1.0,
                epsilon_finish=0.05,
                epsilon_anneal_time=100,
                evaluation_epsilon=0.0,
                obs_agent_id=True,
                obs_last_action=False,
                mac="basic_mac",
                name="iql",
                seed=9901,
                t_max=40,
                log_interval=1000,
                runner_log_interval=1000,
                save_model=True,
                save_model_interval=10,
                render=False,
                study_mode=True,
                study_method="iql",
                study_use_fingerprint=False,
                study_checkpoint_interval=10,
                study_eval_layout_seeds=[9000, 9001],
                study_fingerprint_horizon=1_000_000,
                study_run_dir=str(run_dir),
                study_runtime_stats_path=str(stats_path),
            )

            logger = DummyLogger()
            runner = object.__new__(EpisodeRunner)
            runner.args = args
            runner.logger = logger
            runner.batch_size = 1
            runner.env = VariableLengthEnv([17, 13, 25])
            runner.episode_limit = runner.env.episode_limit
            runner.t = 0
            runner.t_env = 0
            runner.train_returns = []
            runner.test_returns = []
            runner.train_stats = {}
            runner.test_stats = {}
            runner.log_train_stats_t = -1000000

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
            mac = mac_REGISTRY[args.mac](buffer.scheme, groups, args)
            runner.setup(scheme=scheme, groups=groups, preprocess=preprocess, mac=mac)
            learner = RecordingLearner(mac)

            observed_checkpoints = []

            def fake_evaluate_checkpoint(
                ev_mac, ev_scheme, ev_groups, settings, training_step, ev_run_dir
            ):
                # Corrupt hidden_states intentionally to verify run.py restores them for mid-episode continuation.
                if ev_mac.hidden_states is not None:
                    ev_mac.hidden_states = th.full_like(ev_mac.hidden_states, 999.0)
                observed_checkpoints.append(
                    {
                        "step": int(training_step),
                        "train_calls": learner.train_calls,
                        "training_epsilon": settings["training_epsilon"],
                        "agent_sha256": _state_dict_sha256(ev_mac.agent.state_dict()),
                    }
                )

            fake_mod = SN(evaluate_checkpoint=fake_evaluate_checkpoint)
            prev_mod = sys.modules.get("study.evaluate")
            sys.modules["study.evaluate"] = fake_mod
            try:
                epy_run._run_study_training(
                    args, logger, runner, buffer, mac, learner, scheme, groups
                )
            finally:
                if prev_mod is None:
                    sys.modules.pop("study.evaluate", None)
                else:
                    sys.modules["study.evaluate"] = prev_mod

            # Exact budget 40 reached mid-episode 3 (lengths 17 + 13 = 30, +10 into ep 3 = 40).
            self.assertEqual(runner.t_env, 40)
            # Only the 2 completed episodes triggered learner.train (NO artificial terminal update on partial ep 3).
            self.assertEqual(learner.train_steps, [17, 30])
            self.assertEqual([c["step"] for c in observed_checkpoints], [0, 10, 20, 30, 40])
            # Step 0 & mid-ep1 step 10: 0 updates; mid-ep2 step 20: 1 update;
            # ep2-ending step 30: AFTER 2nd update; mid-ep3 budget cutoff step 40: still 2 updates!
            self.assertEqual(
                [c["train_calls"] for c in observed_checkpoints], [0, 0, 1, 2, 2]
            )
            # Every saved model matches the exact policy evaluated at that boundary.
            for item in observed_checkpoints:
                saved_sd = th.load(
                    run_dir / "models" / str(item["step"]) / "agent.th",
                    map_location="cpu",
                )
                self.assertEqual(_state_dict_sha256(saved_sd), item["agent_sha256"])


class TestEndToEndIntegrationLaunches(unittest.TestCase):
    """03-launcher step 5: real 10k baseline IQL integration run and fingerprinted IQL run."""

    def test_10k_baseline_iql_integration_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stub_root = _create_stub_study_package(tmp_path / "stubs", fail_eval=False)
            runs_root = tmp_path / "runs"

            old_py = os.environ.get("PYTHONPATH")
            try:
                os.environ["PYTHONPATH"] = str(stub_root)
                manifest = launcher.launch_run(
                    phase="integration",
                    method="iql",
                    seed=9901,
                    runs_root=runs_root,
                    repo_root=REPO_ROOT,
                )
            finally:
                if old_py is None:
                    os.environ.pop("PYTHONPATH", None)
                else:
                    os.environ["PYTHONPATH"] = old_py

            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["final_t_env"], 10_000)
            self.assertEqual(manifest["evaluated_checkpoints"], [0, 10_000])
            self.assertEqual(manifest["saved_model_checkpoints"], [0, 10_000])
            self.assertGreaterEqual(manifest["training_elapsed_seconds"], 0.0)
            self.assertGreaterEqual(
                manifest["total_elapsed_seconds"], manifest["training_elapsed_seconds"]
            )

            run_dir = Path(manifest["paths"]["run_dir"]).resolve()
            self.assertEqual(
                run_dir,
                (runs_root / "integration" / "iql" / "reduced" / "seed-9901").resolve(),
            )
            self.assertTrue((run_dir / "resolved_config.json").is_file())
            self.assertTrue((run_dir / "manifest.json").is_file())

            # Require 32 rows at step 0 and 32 rows at 10k with identical layout IDs.
            rows_0 = [
                json.loads(line)
                for line in (run_dir / "evaluation" / "0.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            rows_10k = [
                json.loads(line)
                for line in (run_dir / "evaluation" / "10000.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(len(rows_0), 32)
            self.assertEqual(len(rows_10k), 32)
            self.assertEqual(
                [r["evaluation_layout_seed"] for r in rows_0],
                [r["evaluation_layout_seed"] for r in rows_10k],
            )
            self.assertEqual(
                [r["evaluation_layout_seed"] for r in rows_0], list(range(9000, 9032))
            )

            # Confirm saved model weights match evaluator weights at both 0 and 10k.
            for step in (0, 10_000):
                audit = json.loads(
                    (run_dir / "evaluation" / f"{step}.audit.json").read_text(
                        encoding="utf-8"
                    )
                )
                saved_sd = th.load(
                    run_dir / "models" / str(step) / "agent.th", map_location="cpu"
                )
                self.assertEqual(_state_dict_sha256(saved_sd), audit["agent_sha256"])

    def test_iql_fp_collection_hooks_and_mid_episode_cutoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stub_root = _create_stub_study_package(tmp_path / "stubs", fail_eval=False)
            runs_root = tmp_path / "runs"
            fp_log_path = tmp_path / "fp_calls.jsonl"

            old_py = os.environ.get("PYTHONPATH")
            old_log = os.environ.get("TEST_FP_LOG_PATH")
            try:
                os.environ["PYTHONPATH"] = str(stub_root)
                os.environ["TEST_FP_LOG_PATH"] = str(fp_log_path)
                manifest = launcher.launch_run(
                    phase="integration",
                    method="iql_fp",
                    seed=9902,
                    runs_root=runs_root,
                    budget_override=75,
                    checkpoint_interval_override=25,
                    repo_root=REPO_ROOT,
                )
            finally:
                if old_py is None:
                    os.environ.pop("PYTHONPATH", None)
                else:
                    os.environ["PYTHONPATH"] = old_py
                if old_log is None:
                    os.environ.pop("TEST_FP_LOG_PATH", None)
                else:
                    os.environ["TEST_FP_LOG_PATH"] = old_log

            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["method"], "iql_fp")
            self.assertTrue(manifest["use_fingerprint"])
            self.assertEqual(manifest["final_t_env"], 75)
            self.assertEqual(manifest["evaluated_checkpoints"], [0, 25, 50, 75])

            run_dir = Path(manifest["paths"]["run_dir"])
            resolved = json.loads(
                (run_dir / "resolved_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(resolved["name"], "iql_fp")
            self.assertEqual(
                resolved["study_resolved_shapes"]["obs_shape"],
                resolved["study_resolved_shapes"]["raw_obs_shape"] + 2,
            )
            self.assertEqual(
                resolved["study_resolved_shapes"]["state_shape"],
                2 * resolved["study_resolved_shapes"]["raw_obs_shape"],
            )

            # Verify fingerprint hook was called at every action step AND at natural episode-end last_data!
            fp_calls = [
                json.loads(line)
                for line in fp_log_path.read_text(encoding="utf-8").splitlines()
            ]
            steps_seen = [c["training_step"] for c in fp_calls]
            # For a 50-step episode 1 + 25-step partial episode 2 (stopped at 75 without last_data):
            # ep1 sees 0..49 plus last_data at 50; ep2 starts at 50 and runs 50..74 (so boundary step appears twice).
            self.assertEqual(steps_seen[0], 0)
            self.assertEqual(max(steps_seen), 74)
            self.assertGreater(
                len(steps_seen),
                75,
                "Expected both per-step obs and episode-end last_data obs to be decorated.",
            )
            # Check epsilon schedule matches DecayThenFlatSchedule(1.0, 0.05, 200000) at each step.
            for call in fp_calls[:10]:
                expected_eps = max(
                    0.05, 1.0 - (0.95 / 200_000.0) * call["training_step"]
                )
                self.assertAlmostEqual(call["training_epsilon"], expected_eps, places=6)


if __name__ == "__main__":
    unittest.main()
