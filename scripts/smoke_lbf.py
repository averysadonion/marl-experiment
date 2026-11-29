"""Exercise the two configured LBF environments with sampled actions."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import tomllib

import gymnasium as gym
import numpy as np


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "lbf.toml"


def check_episode(name, gym_id, settings, seed, make_gymma):
    episode_limit = settings["episode_limit"]
    # Gymnasium's default checker expects a single-agent scalar reward.
    with ExitStack() as stack:
        env = stack.enter_context(
            gym.make(gym_id, max_episode_steps=episode_limit, disable_env_checker=True)
        )
        observations, _ = env.reset(seed=seed)
        env.action_space.seed(seed)
        n_agents = env.unwrapped.n_agents
        assert len(observations) == len(env.action_space) == n_agents, name
        assert env.observation_space.contains(tuple(observations)), name
        assert env.unwrapped.force_coop, name

        wrapped = None
        if make_gymma is not None:
            wrapped = make_gymma(
                key=gym_id,
                time_limit=episode_limit,
                pretrained_wrapper=None,
                seed=seed,
                common_reward=settings["common_reward"],
                reward_scalarisation=settings["reward_scalarisation"],
                disable_env_checker=True,
            )
            stack.callback(wrapped.close)
            wrapped_observations, _ = wrapped.reset(seed=seed)
            np.testing.assert_array_equal(wrapped_observations, observations)

        team_return = 0.0
        for step in range(1, episode_limit + 1):
            actions = env.action_space.sample()
            observations, rewards, terminated, truncated, _ = env.step(actions)
            assert len(observations) == len(rewards) == n_agents, name
            assert env.observation_space.contains(tuple(observations)), name
            assert np.isfinite(rewards).all(), name
            step_reward_sum = sum(rewards)
            team_return += step_reward_sum

            if wrapped is not None:
                wrapped_obs, team_reward, done, cut_short, _ = wrapped.step(actions)
                np.testing.assert_array_equal(wrapped_obs, observations)
                assert np.isscalar(team_reward), name
                np.testing.assert_allclose(team_reward, step_reward_sum)
                assert (done, cut_short) == (terminated, truncated), name

            if terminated or truncated:
                print(
                    f"PASS {name}: seed={seed}, sight={env.unwrapped.sight}, "
                    f"steps={step}, team return={team_return:.3f}"
                )
                return

        raise AssertionError(f"{name}: episode exceeded {episode_limit} steps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # This seed yields a successful joint collection with the pinned setup.
    parser.add_argument("--seed", type=int, default=62, help="LBF and action-space seed")
    parser.add_argument("--epymarl", action="store_true", help="Also check the Gymma wrapper")
    args = parser.parse_args()

    make_gymma = None
    if args.epymarl:
        from envs import REGISTRY

        make_gymma = REGISTRY["gymma"]

    with CONFIG_PATH.open("rb") as config_file:
        config = tomllib.load(config_file)

    for name, condition in config["conditions"].items():
        check_episode(name, condition["gym_id"], config["lbf"], args.seed, make_gymma)


if __name__ == "__main__":
    main()
