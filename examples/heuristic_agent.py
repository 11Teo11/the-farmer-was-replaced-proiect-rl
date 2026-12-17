"""Rulează baseline-ul scriptat (heuristic) pe ambele task-uri."""
from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import farmer_sim  # noqa: E402,F401
from farmer_sim.agents import policy  # noqa: E402


def run(env_id: str, seed: int = 0, show: bool = False) -> dict:
    env = gym.make(env_id, render_mode="ansi" if show else None)
    obs, info = env.reset(seed=seed)
    done = False
    while not done:
        action = policy(env.unwrapped.task, obs, env.unwrapped.grid_size)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    if show:
        print(env.render())
    env.close()
    return info


if __name__ == "__main__":
    for env_id in ("FarmerGrass-v0", "FarmerCarrot-v0"):
        info = run(env_id, seed=0, show=True)
        print(
            f"[{env_id}] success={info['success']} ticks={info['ticks']} "
            f"({info['time_seconds']:.2f}s) collected={info['collected']:g}/"
            f"{info['target']:g} steps={info['steps']}\n"
        )
