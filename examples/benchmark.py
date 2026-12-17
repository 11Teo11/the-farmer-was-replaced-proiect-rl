"""Compară random vs heuristic pe ambele task-uri, pe mai multe seed-uri.

Metrica principală: câte tick-uri (și secunde de joc) sunt necesare ca să
atingi ținta. Recompensa totală = -ticks / 200.
"""
from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import farmer_sim  # noqa: E402,F401
from farmer_sim.agents import policy  # noqa: E402


def evaluate(env_id: str, agent: str, seeds=range(5)) -> dict:
    ticks, successes, returns, steps = [], [], [], []
    for seed in seeds:
        env = gym.make(env_id)
        obs, info = env.reset(seed=seed)
        total_reward, done, term = 0.0, False, False
        while not done:
            if agent == "random":
                action = env.action_space.sample()
            else:
                action = policy(env.unwrapped.task, obs, env.unwrapped.grid_size)
            obs, reward, term, trunc, info = env.step(action)
            total_reward += reward
            done = term or trunc
        env.close()
        ticks.append(info["ticks"] if term else env.unwrapped.max_ticks)
        successes.append(term)
        returns.append(total_reward)
        steps.append(info["steps"])
    return dict(
        success_rate=np.mean(successes),
        ticks_mean=np.mean(ticks),
        ticks_std=np.std(ticks),
        seconds_mean=np.mean(ticks) / 400.0,
        return_mean=np.mean(returns),
        steps_mean=np.mean(steps),
    )


if __name__ == "__main__":
    print(f"{'env':<16} {'agent':<10} {'succ':>5} {'ticks':>14} {'sec':>8} {'steps':>8}")
    for env_id in ("FarmerGrass-v0", "FarmerCarrot-v0"):
        for agent in ("random", "heuristic"):
            r = evaluate(env_id, agent)
            print(
                f"{env_id:<16} {agent:<10} {r['success_rate']:>5.0%} "
                f"{r['ticks_mean']:>8.0f}±{r['ticks_std']:<5.0f} "
                f"{r['seconds_mean']:>8.1f} {r['steps_mean']:>8.0f}"
            )
