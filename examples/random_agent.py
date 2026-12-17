"""Rulează un agent random pe FarmerGrass-v0 / FarmerCarrot-v0 și afișează rezultatul."""
from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import farmer_sim  # noqa: E402,F401  (înregistrează mediile)


def run(env_id: str, seed: int = 0, render: bool = False) -> dict:
    kwargs = {"render_mode": "ansi"} if render else {}
    env = gym.make(env_id, **kwargs)
    obs, info = env.reset(seed=seed)
    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    if render:
        print(info["ansi"])
    env.close()
    return info


if __name__ == "__main__":
    for env_id in ("FarmerGrass-v0", "FarmerCarrot-v0"):
        info = run(env_id, seed=0, render=True)
        print(
            f"[{env_id}] success={info['success']} ticks={info['ticks']} "
            f"({info['time_seconds']:.2f}s) collected={info['collected']:g}/"
            f"{info['target']:g} steps={info['steps']}\n"
        )
