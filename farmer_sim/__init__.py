"""Simulator The Farmer Was Replaced pentru RL (grass & carrot)."""
from gymnasium.envs.registration import register

from .constants import ACTIONS, Entity, Ground, TICKS_PER_SECOND
from .env import FarmerEnv, OBS_LOCAL_SIZE, TASKS
from .world import FarmWorld

__all__ = [
    "ACTIONS",
    "Entity",
    "Ground",
    "TICKS_PER_SECOND",
    "FarmerEnv",
    "FarmWorld",
    "OBS_LOCAL_SIZE",
    "TASKS",
]

_REGISTERED = False


def register_envs() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    register(
        id="FarmerGrass-v0",
        entry_point="farmer_sim.env:FarmerEnv",
        kwargs={"task": "grass"},
    )
    register(
        id="FarmerCarrot-v0",
        entry_point="farmer_sim.env:FarmerEnv",
        kwargs={"task": "carrot"},
    )
    _REGISTERED = True


register_envs()
