"""Politici scriptate simple, folosite ca baseline și ca test de sanitate.

Rulează doar din observația locală (fără acces la lumea internă), la fel cum
ar face un script care întreabă senzorii jocului.
"""
from __future__ import annotations

import numpy as np

from ..env import (
    OBS_CAN_PLANT,
    OBS_ENTITY_CARROT,
    OBS_ENTITY_NONE,
    OBS_GROUND,
    OBS_HARVESTABLE,
    OBS_POS_X,
    OBS_POS_Y,
    OBS_WATER,
    OBS_WATER_ITEMS,
)
from ..constants import ACTION_INDEX

MOVE_N, MOVE_E, MOVE_S, MOVE_W = 0, 1, 2, 3
TILL, PLANT, WATER, HARVEST, WAIT = 4, 5, 6, 7, 8


def grass_policy(obs: np.ndarray, grid_size: int = 8) -> int:
    """Recoltează dacă poți, altfel așteaptă.

    Notă: iarba crește în 0.5s = 200 ticks, exact durata unei recolte, deci
    după fiecare harvest() e din nou coaptă. Baseline-ul optimal e să recoltezi
    aceeași celulă în buclă (1 hay / 200 ticks), nu să hoinărești prin fermă.
    """
    if obs[OBS_HARVESTABLE] > 0.5:
        return HARVEST
    return WAIT


def _next_snake_cell(obs: np.ndarray, grid_size: int) -> int:
    """Parcurs tip șarpe: Est pe rândurile pare, Vest pe cele impare, Nord la capăt."""
    x = int(round(float(obs[OBS_POS_X]) * grid_size))
    y = int(round(float(obs[OBS_POS_Y]) * grid_size))
    if y % 2 == 0:
        return MOVE_E if x < grid_size - 1 else MOVE_N
    return MOVE_W if x > 0 else MOVE_N


def carrot_policy(obs: np.ndarray, grid_size: int = 8) -> int:
    """Till -> plant -> udă dacă e uscat -> recoltează, altfel avansează."""
    if obs[OBS_HARVESTABLE] > 0.5 and obs[OBS_ENTITY_CARROT] > 0.5:
        return HARVEST
    if obs[OBS_GROUND] < 0.5:          # grassland -> trebuie till
        return TILL
    if obs[OBS_ENTITY_NONE] > 0.5:     # sol gol -> plantează dacă îți permiți
        return PLANT if obs[OBS_CAN_PLANT] > 0.5 else WAIT
    if obs[OBS_ENTITY_CARROT] > 0.5:
        if obs[OBS_WATER] < 0.5 and obs[OBS_WATER_ITEMS] >= 0.25:
            return WATER
        return _next_snake_cell(obs, grid_size)
    return _next_snake_cell(obs, grid_size)


def policy(task: str, obs: np.ndarray, grid_size: int = 8) -> int:
    if task == "grass":
        return grass_policy(obs, grid_size)
    if task == "carrot":
        return carrot_policy(obs, grid_size)
    raise ValueError(f"task necunoscut: {task!r}")
