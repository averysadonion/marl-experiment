"""Reproducible single-run launcher for the LBF MARL study (03-launcher)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import tomllib


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_CONFIG_PATH = REPO_ROOT / "configs" / "experiment.toml"
LBF_CONFIG_PATH = REPO_ROOT / "configs" / "lbf.toml"
VALID_PHASES = ("integration", "pilot", "production")

# Only reference baselines (VDN, QMIX) may declare method-specific tuning overrides;
# IQL and iql_fp must always inherit [training] directly so fingerprints stay the sole difference.
METHODS_ALLOWING_TRAINING_OVERRIDES = frozenset({"vdn", "qmix"})
# Whitelist of algorithm-tuning keys allowed in [methods.<name>.training_overrides];
# protocol invariants (architecture, exploration, budget, reward, eval) cannot be overridden.
ALLOWED_METHOD_TRAINING_OVERRIDE_KEYS = frozenset(
    {"lr", "target_update_interval_or_tau"}
)


def load_study_configs(repo_root: Path = REPO_ROOT) -> tuple[dict, dict]:
    """Load frozen experiment settings and registered LBF settings (03-launcher step 1)."""
    with (repo_root / "configs" / "experiment.toml").open("rb") as f:
        experiment_cfg = tomllib.load(f)
    with (repo_root / "configs" / "lbf.toml").open("rb") as f:
        lbf_cfg = tomllib.load(f)
    return experiment_cfg, lbf_cfg


def _normalize_diff(diff_text: str) -> str:
    """Strip git index hash lines so patch comparison is stable across git versions."""
    lines = [
        line
        for line in diff_text.splitlines()
        if not line.startswith("index ")
    ]
    return "\n".join(lines).strip()


def _git_output(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def get_project_revision(repo_root: Path = REPO_ROOT) -> dict:
    """Record current main-repository commit and dirty status for manifest.json (03-launcher step 3)."""
    try:
        commit = _git_output(repo_root, "rev-parse", "HEAD").strip()
        dirty = bool(_git_output(repo_root, "status", "--porcelain").strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
        dirty = None
    return {"commit": commit, "dirty": dirty}


def verify_upstream_epymarl(repo_root: Path, experiment_cfg: dict) -> dict:
    """Verify the pinned EPyMARL commit and tracked patch state (03-launcher step 4)."""
    upstream = experiment_cfg["upstream"]
    epymarl_dir = (repo_root / upstream["epymarl_dir"]).resolve()
    expected_commit = upstream["epymarl_commit"]
    patch_path = (repo_root / upstream["patch_path"]).resolve()

    if not epymarl_dir.is_dir():
        raise RuntimeError(f"Pinned EPyMARL checkout not found at {epymarl_dir}")
    if not patch_path.is_file():
        raise RuntimeError(f"Tracked EPyMARL patch not found at {patch_path}")

    actual_commit = _git_output(epymarl_dir, "rev-parse", "HEAD").strip()
    if actual_commit != expected_commit:
        raise RuntimeError(
            f"EPyMARL revision mismatch: expected {expected_commit}, got {actual_commit}"
        )

    expected_patch_text = patch_path.read_text(encoding="utf-8")
    actual_diff_text = _git_output(epymarl_dir, "diff", "--no-ext-diff")
    if not actual_diff_text.strip():
        raise RuntimeError(
            "EPyMARL checkout is unpatched. Apply the tracked patch first:\n"
            f"  git -C {upstream['epymarl_dir']} apply --check ../../{upstream['patch_path']}\n"
            f"  git -C {upstream['epymarl_dir']} apply ../../{upstream['patch_path']}"
        )

    reverse_check = subprocess.run(
        ["git", "-C", str(epymarl_dir), "apply", "--reverse", "--check", str(patch_path)],
        capture_output=True,
        text=True,
    )
    if reverse_check.returncode != 0 or _normalize_diff(actual_diff_text) != _normalize_diff(
        expected_patch_text
    ):
        raise RuntimeError(
            f"EPyMARL working tree diff does not match {upstream['patch_path']}. "
            "Reset .upstream/epymarl to the pinned commit and re-apply the patch."
        )

    patch_sha256 = hashlib.sha256(patch_path.read_bytes()).hexdigest()
    return {
        "epymarl_dir": str(epymarl_dir),
        "epymarl_commit": actual_commit,
        "patch_path": upstream["patch_path"],
        "patch_sha256": patch_sha256,
    }


def validate_layout_lists(experiment_cfg: dict) -> None:
    """Confirm pilot and production evaluation layout lists are 32 unique disjoint seeds (03-launcher step 1)."""
    expected_count = int(experiment_cfg["evaluation"]["episodes_per_checkpoint"])
    pilot_layouts = list(experiment_cfg["pilot"]["evaluation_layout_seeds"])
    prod_layouts = list(experiment_cfg["production"]["evaluation_layout_seeds"])

    if len(pilot_layouts) != expected_count or len(set(pilot_layouts)) != expected_count:
        raise ValueError(
            f"pilot.evaluation_layout_seeds must contain {expected_count} unique seeds."
        )
    if len(prod_layouts) != expected_count or len(set(prod_layouts)) != expected_count:
        raise ValueError(
            f"production.evaluation_layout_seeds must contain {expected_count} unique seeds."
        )
    overlap = set(pilot_layouts) & set(prod_layouts)
    if overlap:
        raise ValueError(
            f"Pilot and production evaluation layout seeds must be disjoint; overlap: {sorted(overlap)}"
        )


def validate_method_training_overrides(experiment_cfg: dict) -> dict[str, dict]:
    """Validate optional [methods.<name>.training_overrides] against method and key whitelists."""
    validated: dict[str, dict] = {}
    for method_name, method_cfg in experiment_cfg["methods"].items():
        raw_overrides = method_cfg.get("training_overrides")
        if raw_overrides is None:
            validated[method_name] = {}
            continue
        if not isinstance(raw_overrides, dict):
            raise ValueError(
                f"methods.{method_name}.training_overrides must be a table/dict."
            )

        if method_name not in METHODS_ALLOWING_TRAINING_OVERRIDES:
            if raw_overrides:
                raise ValueError(
                    f"Method {method_name!r} cannot define training_overrides "
                    f"({sorted(raw_overrides.keys())}); IQL variants must inherit [training] "
                    "directly so fingerprints remain the only experimental difference."
                )
            validated[method_name] = {}
            continue

        disallowed = set(raw_overrides.keys()) - ALLOWED_METHOD_TRAINING_OVERRIDE_KEYS
        if disallowed:
            raise ValueError(
                f"Disallowed training_overrides keys for {method_name!r}: {sorted(disallowed)}. "
                f"Allowed keys: {sorted(ALLOWED_METHOD_TRAINING_OVERRIDE_KEYS)}."
            )

        clean: dict[str, int | float] = {}
        for key, value in raw_overrides.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(
                    f"methods.{method_name}.training_overrides.{key} must be a positive number, got {value!r}."
                )
            clean[key] = float(value) if key == "lr" else value
        validated[method_name] = clean
    return validated


def validate_run_request(
    experiment_cfg: dict,
    lbf_cfg: dict,
    phase: str,
    method: str,
    seed: int,
    condition: str = "reduced",
    budget_override: int | None = None,
    checkpoint_interval_override: int | None = None,
) -> dict:
    """Validate phase, method, condition, seed membership, and frozen budget rules (03-launcher steps 1-2)."""
    validate_layout_lists(experiment_cfg)
    all_method_overrides = validate_method_training_overrides(experiment_cfg)

    if phase not in VALID_PHASES:
        raise ValueError(f"Unsupported phase {phase!r}; expected one of {VALID_PHASES}.")

    allowed_methods = experiment_cfg["experiment"]["methods"]
    if method not in allowed_methods or method not in experiment_cfg["methods"]:
        raise ValueError(f"Unsupported method {method!r}; expected one of {allowed_methods}.")

    allowed_conditions = experiment_cfg["experiment"]["conditions"]
    if condition not in allowed_conditions or condition not in lbf_cfg["conditions"]:
        raise ValueError(
            f"Unsupported condition {condition!r}; expected one of {allowed_conditions}."
        )

    phase_cfg = experiment_cfg[phase]
    allowed_seeds = list(phase_cfg["training_seeds"])
    if seed not in allowed_seeds:
        raise ValueError(
            f"Seed {seed} is not allowed for phase {phase!r}; allowed seeds: {allowed_seeds}."
        )

    if phase != "integration" and (
        budget_override is not None or checkpoint_interval_override is not None
    ):
        raise ValueError(
            f"Budget and checkpoint overrides are only allowed for phase 'integration', not {phase!r}."
        )

    budget_env_steps = int(
        budget_override if budget_override is not None else phase_cfg["budget_env_steps"]
    )
    checkpoint_interval = int(
        checkpoint_interval_override
        if checkpoint_interval_override is not None
        else phase_cfg.get(
            "checkpoint_interval_env_steps",
            experiment_cfg["evaluation"]["checkpoint_interval_env_steps"],
        )
    )
    if budget_env_steps < 0 or checkpoint_interval <= 0:
        raise ValueError("budget_env_steps must be >= 0 and checkpoint_interval must be > 0.")

    save_model_interval = int(
        phase_cfg.get(
            "save_model_interval_env_steps",
            experiment_cfg["training"]["save_model_interval_env_steps"],
        )
    )
    if checkpoint_interval_override is not None:
        save_model_interval = checkpoint_interval

    layout_seeds = list(phase_cfg["evaluation_layout_seeds"])
    method_cfg = experiment_cfg["methods"][method]
    condition_cfg = lbf_cfg["conditions"][condition]

    return {
        "phase": phase,
        "method": method,
        "condition": condition,
        "seed": int(seed),
        "epymarl_config": method_cfg["epymarl_config"],
        "use_fingerprint": bool(method_cfg["use_fingerprint"]),
        "method_training_overrides": dict(all_method_overrides[method]),
        "budget_env_steps": budget_env_steps,
        "checkpoint_interval_env_steps": checkpoint_interval,
        "save_model_interval_env_steps": save_model_interval,
        "evaluation_layout_seeds": layout_seeds,
        "gym_id": condition_cfg["gym_id"],
        "lbf": dict(lbf_cfg["lbf"]),
    }


def build_epymarl_overrides(
    experiment_cfg: dict,
    spec: dict,
    run_dir: Path | None,
    resolved_config_path: Path,
    runtime_stats_path: Path | None,
    resolve_only: bool = False,
) -> dict:
    """Build shared EPyMARL overrides applied last after method presets (03-launcher steps 1-2)."""
    training = experiment_cfg["training"]
    lbf = spec["lbf"]
    overrides = {
        # Preserve distinct method label (e.g., iql_fp) in Sacred/logs/outputs (03-launcher step 2).
        "name": spec["method"],
        "seed": spec["seed"],
        "t_max": spec["budget_env_steps"],
        # Reuse registered LBF ID and common summed-reward rule from configs/lbf.toml.
        "common_reward": bool(lbf["common_reward"]),
        "reward_scalarisation": str(lbf["reward_scalarisation"]),
        "env_args": {
            "key": spec["gym_id"],
            "time_limit": int(lbf["episode_limit"]),
            "pretrained_wrapper": None,
        },
        # Explicit shared architecture, optimization, exploration, replay, and target settings.
        "agent": str(training["agent"]),
        "use_rnn": bool(training["use_rnn"]),
        "hidden_dim": int(training["hidden_dim"]),
        "lr": float(training["lr"]),
        "action_selector": str(training["action_selector"]),
        "epsilon_start": float(training["epsilon_start"]),
        "epsilon_finish": float(training["epsilon_finish"]),
        "epsilon_anneal_time": int(training["epsilon_anneal_time"]),
        "evaluation_epsilon": float(training["evaluation_epsilon"]),
        "buffer_size": int(training["buffer_size"]),
        "batch_size": int(training["batch_size"]),
        "target_update_interval_or_tau": training["target_update_interval_or_tau"],
        "gamma": float(training["gamma"]),
        "grad_norm_clip": training["grad_norm_clip"],
        "double_q": bool(training["double_q"]),
        "standardise_returns": bool(training["standardise_returns"]),
        "standardise_rewards": bool(training["standardise_rewards"]),
        "obs_agent_id": bool(training["obs_agent_id"]),
        "obs_last_action": bool(training["obs_last_action"]),
        "obs_individual_obs": bool(training["obs_individual_obs"]),
        "use_cuda": bool(training["use_cuda"]),
        "save_model": bool(training["save_model"]),
        "save_model_interval": spec["save_model_interval_env_steps"],
        # Study-mode hooks consumed by patches/epymarl-study.patch (03-launcher step 4).
        "study_mode": not resolve_only,
        "study_resolve_only": bool(resolve_only),
        "study_method": spec["method"],
        "study_phase": spec["phase"],
        "study_run_dir": str(run_dir) if run_dir is not None else None,
        "study_use_fingerprint": spec["use_fingerprint"],
        "study_checkpoint_interval": spec["checkpoint_interval_env_steps"],
        "study_eval_layout_seeds": list(spec["evaluation_layout_seeds"]),
        "study_fingerprint_horizon": int(
            experiment_cfg["fingerprint"]["normalization_env_steps"]
        ),
        "study_resolved_config_path": str(resolved_config_path),
        "study_runtime_stats_path": (
            str(runtime_stats_path) if runtime_stats_path is not None else None
        ),
    }
    # Apply validated method-specific tuning overrides (VDN/QMIX only) on top of [training].
    for key, value in spec.get("method_training_overrides", {}).items():
        overrides[key] = value
    if run_dir is not None:
        overrides["local_results_path"] = str(run_dir)
    return overrides


def write_json_atomic(path: Path, payload: dict) -> None:
    """Atomically write a JSON record via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp_path, path)


def _list_preserved_attempts(run_dir: Path) -> list[Path]:
    prefix = f"{run_dir.name}.attempt-"
    if not run_dir.parent.is_dir():
        return []
    return sorted(
        p for p in run_dir.parent.iterdir() if p.is_dir() and p.name.startswith(prefix)
    )


def claim_run_directory(run_dir: Path, new_attempt: bool = False) -> tuple[int, list[str]]:
    """Exclusively claim run_dir so parallel workers cannot overwrite each other (03-launcher step 3)."""
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir.parent / f"{run_dir.name}.claim.lock"

    try:
        lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Run directory claim lock is held for {run_dir}; another worker is claiming it."
        ) from exc

    try:
        os.write(lock_fd, f"pid={os.getpid()}\n".encode("utf-8"))
        os.close(lock_fd)

        if run_dir.exists():
            if not new_attempt:
                existing_status = "unknown"
                manifest_file = run_dir / "manifest.json"
                if manifest_file.is_file():
                    try:
                        existing_status = json.loads(
                            manifest_file.read_text(encoding="utf-8")
                        ).get("status", "unknown")
                    except json.JSONDecodeError:
                        existing_status = "corrupt"
                raise FileExistsError(
                    f"Run directory already exists at {run_dir} (status={existing_status}). "
                    "Refusing to overwrite; pass --new-attempt to archive the previous attempt."
                )

            manifest_file = run_dir / "manifest.json"
            if manifest_file.is_file():
                try:
                    existing_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    existing_manifest = {}
                if existing_manifest.get("status") == "running":
                    raise RuntimeError(
                        f"Refusing --new-attempt while {run_dir} has status='running'."
                    )

            prior_count = len(_list_preserved_attempts(run_dir))
            archive_index = prior_count + 1
            while True:
                archive_dir = run_dir.parent / f"{run_dir.name}.attempt-{archive_index:03d}"
                if not archive_dir.exists():
                    break
                archive_index += 1
            os.rename(run_dir, archive_dir)

        run_dir.mkdir(exist_ok=False)
        (run_dir / "models").mkdir(exist_ok=False)
        (run_dir / "evaluation").mkdir(exist_ok=False)
        preserved = [str(p) for p in _list_preserved_attempts(run_dir)]
        return len(preserved) + 1, preserved
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def build_subprocess_env(repo_root: Path, epymarl_dir: Path) -> dict[str, str]:
    """Make the project package and EPyMARL importable in the trainer subprocess (03-launcher step 2)."""
    env = dict(os.environ)
    pythonpath_entries = []
    if env.get("PYTHONPATH"):
        pythonpath_entries.extend(env["PYTHONPATH"].split(os.pathsep))
    for entry in (str(repo_root), str(epymarl_dir / "src")):
        if entry not in pythonpath_entries:
            pythonpath_entries.append(entry)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)

    local_spatialindex = repo_root / ".upstream" / "spatialindex" / "lib"
    if not env.get("SPATIALINDEX_C_LIBRARY") and local_spatialindex.is_dir():
        env["SPATIALINDEX_C_LIBRARY"] = str(local_spatialindex)
    return env


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_only_config(
    phase: str,
    method: str,
    seed: int,
    condition: str = "reduced",
    budget_override: int | None = None,
    checkpoint_interval_override: int | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict:
    """Resolve the full Sacred config and scheme shapes through EPyMARL without training (03-launcher step 5)."""
    experiment_cfg, lbf_cfg = load_study_configs(repo_root)
    spec = validate_run_request(
        experiment_cfg,
        lbf_cfg,
        phase=phase,
        method=method,
        seed=seed,
        condition=condition,
        budget_override=budget_override,
        checkpoint_interval_override=checkpoint_interval_override,
    )
    upstream = verify_upstream_epymarl(repo_root, experiment_cfg)
    epymarl_dir = Path(upstream["epymarl_dir"])

    with tempfile.TemporaryDirectory(prefix="study_resolve_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        override_path = tmp_path / "study_override.json"
        resolved_path = tmp_path / "resolved_config.json"
        overrides = build_epymarl_overrides(
            experiment_cfg=experiment_cfg,
            spec=spec,
            run_dir=None,
            resolved_config_path=resolved_path,
            runtime_stats_path=None,
            resolve_only=True,
        )
        write_json_atomic(override_path, overrides)

        cmd = [
            sys.executable,
            str(epymarl_dir / "src" / "main.py"),
            f"--config={spec['epymarl_config']}",
            "--env-config=gymma",
            f"--study-config={override_path}",
        ]
        result = subprocess.run(
            cmd,
            cwd=str(repo_root),
            env=build_subprocess_env(repo_root, epymarl_dir),
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"EPyMARL config resolution failed (exit={result.returncode}):\n"
                f"{result.stderr or result.stdout}"
            )
        return json.loads(resolved_path.read_text(encoding="utf-8"))


def launch_run(
    phase: str,
    method: str,
    seed: int,
    condition: str = "reduced",
    runs_root: Path | None = None,
    new_attempt: bool = False,
    budget_override: int | None = None,
    checkpoint_interval_override: int | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict:
    """Launch one reproducible experiment run and write resolved_config.json + manifest.json (03-launcher steps 2-3)."""
    experiment_cfg, lbf_cfg = load_study_configs(repo_root)
    spec = validate_run_request(
        experiment_cfg,
        lbf_cfg,
        phase=phase,
        method=method,
        seed=seed,
        condition=condition,
        budget_override=budget_override,
        checkpoint_interval_override=checkpoint_interval_override,
    )
    upstream = verify_upstream_epymarl(repo_root, experiment_cfg)
    epymarl_dir = Path(upstream["epymarl_dir"])
    project_rev = get_project_revision(repo_root)

    base_runs_dir = (
        Path(runs_root).resolve() if runs_root is not None else (repo_root / "runs")
    )
    # 03-launcher step 2: direct artifacts to runs/<phase>/<method>/reduced/seed-<n>/.
    run_dir = base_runs_dir / phase / method / condition / f"seed-{seed}"
    attempt_number, previous_attempts = claim_run_directory(
        run_dir, new_attempt=new_attempt
    )

    resolved_config_path = run_dir / "resolved_config.json"
    manifest_path = run_dir / "manifest.json"
    models_dir = run_dir / "models"
    evaluation_dir = run_dir / "evaluation"
    sacred_dir = run_dir / "sacred"

    started_at = _utc_now_iso()
    wall_start = time.perf_counter()

    # 03-launcher step 3: persist initial running manifest immediately after claiming run_dir.
    manifest = {
        "attempt": attempt_number,
        "previous_attempts": previous_attempts,
        "status": "running",
        "method": spec["method"],
        "epymarl_preset": spec["epymarl_config"],
        "use_fingerprint": spec["use_fingerprint"],
        "method_training_overrides": dict(spec["method_training_overrides"]),
        "condition": spec["condition"],
        "phase": spec["phase"],
        "training_seed": spec["seed"],
        "budget_env_steps": spec["budget_env_steps"],
        "checkpoint_interval_env_steps": spec["checkpoint_interval_env_steps"],
        "evaluation_layout_seeds": spec["evaluation_layout_seeds"],
        "revisions": {
            "project_commit": project_rev["commit"],
            "project_dirty": project_rev["dirty"],
            "epymarl_commit": upstream["epymarl_commit"],
            "epymarl_patch_path": upstream["patch_path"],
            "epymarl_patch_sha256": upstream["patch_sha256"],
        },
        "python_executable": sys.executable,
        "pid": os.getpid(),
        "started_at": started_at,
        "ended_at": None,
        "training_elapsed_seconds": None,
        "evaluation_elapsed_seconds": None,
        "total_elapsed_seconds": None,
        "final_t_env": None,
        "episodes_completed": None,
        "evaluated_checkpoints": [],
        "saved_model_checkpoints": [],
        "exit_code": None,
        "error": None,
        "paths": {
            "run_dir": str(run_dir),
            "resolved_config": str(resolved_config_path),
            "manifest": str(manifest_path),
            "models_dir": str(models_dir),
            "evaluation_dir": str(evaluation_dir),
            "sacred_dir": str(sacred_dir),
        },
    }
    write_json_atomic(manifest_path, manifest)

    override_path = run_dir / ".study_override.json"
    runtime_stats_path = run_dir / ".runtime_stats.json"
    overrides = build_epymarl_overrides(
        experiment_cfg=experiment_cfg,
        spec=spec,
        run_dir=run_dir,
        resolved_config_path=resolved_config_path,
        runtime_stats_path=runtime_stats_path,
        resolve_only=False,
    )
    write_json_atomic(override_path, overrides)

    cmd = [
        sys.executable,
        str(epymarl_dir / "src" / "main.py"),
        f"--config={spec['epymarl_config']}",
        "--env-config=gymma",
        f"--study-config={override_path}",
    ]
    manifest["command"] = cmd
    write_json_atomic(manifest_path, manifest)

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            env=build_subprocess_env(repo_root, epymarl_dir),
        )
        total_elapsed = time.perf_counter() - wall_start
        ended_at = _utc_now_iso()

        if runtime_stats_path.is_file():
            runtime_stats = json.loads(runtime_stats_path.read_text(encoding="utf-8"))
            manifest["final_t_env"] = runtime_stats.get("final_t_env")
            manifest["episodes_completed"] = runtime_stats.get("episodes_completed")
            manifest["training_elapsed_seconds"] = runtime_stats.get(
                "training_elapsed_seconds"
            )
            manifest["evaluation_elapsed_seconds"] = runtime_stats.get(
                "evaluation_elapsed_seconds"
            )
            manifest["evaluated_checkpoints"] = runtime_stats.get(
                "evaluated_checkpoints", []
            )
            manifest["saved_model_checkpoints"] = runtime_stats.get(
                "saved_model_checkpoints", []
            )

        manifest["ended_at"] = ended_at
        manifest["total_elapsed_seconds"] = total_elapsed
        manifest["exit_code"] = int(proc.returncode)

        if proc.returncode != 0:
            manifest["status"] = "failed"
            manifest["error"] = f"EPyMARL exited with status {proc.returncode}"
            write_json_atomic(manifest_path, manifest)
            raise RuntimeError(manifest["error"])

        if not resolved_config_path.is_file():
            manifest["status"] = "failed"
            manifest["error"] = f"Expected resolved config missing at {resolved_config_path}"
            write_json_atomic(manifest_path, manifest)
            raise RuntimeError(manifest["error"])

        manifest["status"] = "completed"
        write_json_atomic(manifest_path, manifest)
        return manifest
    except Exception as exc:
        if manifest.get("status") != "failed":
            manifest["status"] = "failed"
            manifest["ended_at"] = _utc_now_iso()
            manifest["total_elapsed_seconds"] = time.perf_counter() - wall_start
            manifest["error"] = str(exc)
            write_json_atomic(manifest_path, manifest)
        raise
    finally:
        for tmp_file in (override_path, runtime_stats_path):
            try:
                tmp_file.unlink()
            except FileNotFoundError:
                pass


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch one reproducible LBF MARL experiment run (03-launcher)."
    )
    parser.add_argument(
        "--phase",
        required=True,
        choices=VALID_PHASES,
        help="Experiment phase (integration, pilot, or production).",
    )
    parser.add_argument(
        "--method",
        required=True,
        choices=("iql", "iql_fp", "vdn", "qmix"),
        help="Algorithm variant to launch.",
    )
    parser.add_argument(
        "--seed",
        required=True,
        type=int,
        help="Training seed (validated against the selected phase).",
    )
    parser.add_argument(
        "--condition",
        default="reduced",
        help="LBF visibility condition (default: reduced).",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Base output directory for run artifacts (default: <repo>/runs).",
    )
    parser.add_argument(
        "--new-attempt",
        action="store_true",
        help="Archive a prior non-running attempt and start a fresh run directory.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="Override env-step budget (allowed only for --phase integration).",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=None,
        help="Override checkpoint interval (allowed only for --phase integration).",
    )
    parser.add_argument(
        "--resolve-only",
        action="store_true",
        help="Resolve and print the full EPyMARL config without training.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.resolve_only:
            resolved = resolve_only_config(
                phase=args.phase,
                method=args.method,
                seed=args.seed,
                condition=args.condition,
                budget_override=args.budget,
                checkpoint_interval_override=args.checkpoint_interval,
            )
            print(json.dumps(resolved, indent=2, sort_keys=True))
            return 0

        manifest = launch_run(
            phase=args.phase,
            method=args.method,
            seed=args.seed,
            condition=args.condition,
            runs_root=args.runs_root,
            new_attempt=args.new_attempt,
            budget_override=args.budget,
            checkpoint_interval_override=args.checkpoint_interval,
        )
        print(
            f"COMPLETED {manifest['phase']}/{manifest['method']}/seed-{manifest['training_seed']} "
            f"(t_env={manifest['final_t_env']}, total={manifest['total_elapsed_seconds']:.2f}s)"
        )
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
