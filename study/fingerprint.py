"""Replay fingerprint observation transform for iql_fp (01-fingerprint)."""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np


# Fixed 1M-step denominator across pilot and both 500k/1M production budgets (01-fingerprint step 1).
FINGERPRINT_HORIZON = 1_000_000
FINGERPRINT_DIM = 2


def fingerprint_features(training_step: int | float, training_epsilon: float) -> np.ndarray:
    """Build the 2-element float32 fingerprint [training_step / 1_000_000, training_epsilon] (01-fingerprint step 1)."""
    step_val = float(training_step)
    eps_val = float(training_epsilon)
    if not math.isfinite(step_val) or step_val < 0.0:
        raise ValueError(f"training_step must be finite and >= 0, got {training_step!r}.")
    if not math.isfinite(eps_val) or eps_val < 0.0 or eps_val > 1.0:
        raise ValueError(
            f"training_epsilon must be finite and in [0.0, 1.0], got {training_epsilon!r}."
        )
    progress = step_val / float(FINGERPRINT_HORIZON)
    return np.array([progress, eps_val], dtype=np.float32)


def append_fingerprint(
    observations: Sequence,
    training_step: int | float,
    training_epsilon: float,
) -> list[np.ndarray]:
    """Append the same training-stage fingerprint to each agent's local observation (01-fingerprint steps 1-4)."""
    suffix = fingerprint_features(training_step, training_epsilon)
    decorated: list[np.ndarray] = []
    for obs in observations:
        obs_vec = np.asarray(obs, dtype=np.float32)
        if obs_vec.ndim != 1:
            raise ValueError(
                f"Expected 1-D per-agent observation, got shape {obs_vec.shape}."
            )
        # Always allocate a new float32 vector so caller observations are never mutated in place.
        decorated.append(np.concatenate([obs_vec, suffix], axis=0).astype(np.float32, copy=False))
    return decorated
