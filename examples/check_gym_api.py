"""Verifică mediile cu checker-ul oficial Gymnasium."""
from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym
from gymnasium.utils.env_checker import check_env

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import farmer_sim  # noqa: E402,F401


if __name__ == "__main__":
    for env_id in ("FarmerGrass-v0", "FarmerCarrot-v0"):
        env = gym.make(env_id)
        check_env(env.unwrapped, skip_render_check=True)
        env.close()
        print(f"{env_id}: OK")
