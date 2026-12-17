import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

import farmer_sim  # noqa: F401
from farmer_sim.agents import policy
from farmer_sim.constants import ACTION_COST
from farmer_sim.env import OBS_LOCAL_SIZE


def run_policy(env, use_heuristic=True, max_steps=10_000):
    obs, info = env.reset(seed=0)
    done = False
    steps = 0
    total_reward = 0.0
    while not done and steps < max_steps:
        if use_heuristic:
            action = policy(env.unwrapped.task, obs, env.unwrapped.grid_size)
        else:
            action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
        steps += 1
    return obs, total_reward, terminated, truncated, info


def test_spaces_and_reset():
    for env_id in ("FarmerGrass-v0", "FarmerCarrot-v0"):
        env = gym.make(env_id)
        obs, info = env.reset(seed=0)
        assert obs.shape == (OBS_LOCAL_SIZE,)
        assert obs.dtype == np.float32
        assert env.observation_space.contains(obs)
        assert env.action_space.n == 9
        env.close()


def test_grass_episode_solves_and_reward_matches_ticks():
    env = gym.make("FarmerGrass-v0")
    obs, total_reward, terminated, truncated, info = run_policy(env)
    assert terminated and not truncated and info["success"]
    assert info["collected"] >= info["target"]
    assert total_reward == -info["ticks"] / ACTION_COST
    env.close()


def test_carrot_episode_solves():
    env = gym.make("FarmerCarrot-v0")
    obs, total_reward, terminated, truncated, info = run_policy(env)
    assert terminated and not truncated and info["success"]
    assert info["collected"] >= info["target"]
    assert info["ticks"] < env.unwrapped.max_ticks
    env.close()


def test_truncation_on_budget():
    env = gym.make("FarmerGrass-v0", max_ticks=600)
    env.reset(seed=0)
    done, truncated, terminated = False, False, False
    while not done:
        _, _, terminated, truncated, info = env.step(8)  # wait
        done = terminated or truncated
    assert truncated and not terminated
    assert info["ticks"] >= env.unwrapped.max_ticks
    env.close()


def test_seed_reproducibility():
    env = gym.make("FarmerCarrot-v0")
    obs_a, _ = env.reset(seed=123)
    rng = np.random.default_rng(0)
    actions = rng.integers(0, 9, size=30)
    traj_a = []
    for a in actions:
        obs_a, r_a, term_a, trunc_a, _ = env.step(int(a))
        traj_a.append((obs_a.copy(), r_a, term_a, trunc_a))
        if term_a or trunc_a:
            break

    obs_b, _ = env.reset(seed=123)
    for i, a in enumerate(actions):
        obs_b, r_b, term_b, trunc_b, _ = env.step(int(a))
        obs_a2, r_a2, term_a2, trunc_a2 = traj_a[i]
        assert np.allclose(obs_b, obs_a2)
        assert r_b == r_a2 and term_b == term_a2 and trunc_b == trunc_a2
        if term_b or trunc_b:
            break
    env.close()


def test_full_obs_mode_shape():
    env = gym.make("FarmerGrass-v0", obs_mode="full", grid_size=4)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (6 * 4 * 4 + 6,)
    assert env.observation_space.contains(obs)
    env.close()


def test_render_ansi():
    env = gym.make("FarmerGrass-v0", render_mode="ansi")
    env.reset(seed=0)
    text = env.render()
    assert "@" in text and "tick=" in text
    assert len(text.splitlines()) == env.unwrapped.grid_size + 1
    env.close()


def test_observation_tick_cost():
    env = gym.make("FarmerGrass-v0", observation_tick_cost=7)
    obs, info = env.reset(seed=0)
    assert info["ticks"] == 7
    _, reward, _, _, info = env.step(8)  # wait = 200 ticks + 7 obs
    assert info["ticks"] == 7 + 200 + 7
    assert reward == -(200 + 7) / ACTION_COST
    env.close()


def test_gym_checker():
    for env_id in ("FarmerGrass-v0", "FarmerCarrot-v0"):
        env = gym.make(env_id)
        check_env(env.unwrapped, skip_render_check=True)
        env.close()
