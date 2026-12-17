"""FarmerEnv: adaptor Gymnasium peste FarmWorld.

Task-uri:
    task="grass"  -> maximizează viteza cu care strângi `target` unități de hay
    task="carrot" -> maximizează viteza cu care strângi `target` unități de carrot

Obiectiv: MINIMIZAREA TIMPULUI (tick-urilor) până la atingerea țintei.
Recompensa pe pas = -(tick-uri consumate) / 200, deci un pas normal costă -1.
Return-ul acumulat * 200 = timpul total în tick-uri (cu semn minus).
"""
from __future__ import annotations

from typing import Any, Mapping

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .constants import (
    ACTION_COST,
    ACTIONS,
    Entity,
    Ground,
    TICKS_PER_SECOND,
    WATER_TANK,
)
from .world import FarmWorld

# ---------------------------------------------------------------------------
# Layout-ul observației locale (obs_mode="local"), 13 valori în [0, 1]
# ---------------------------------------------------------------------------
OBS_LOCAL_SIZE = 13
OBS_POS_X = 0            # x / grid_size
OBS_POS_Y = 1            # y / grid_size
OBS_GROUND = 2           # 0 = grassland, 1 = soil
OBS_ENTITY_NONE = 3
OBS_ENTITY_GRASS = 4
OBS_ENTITY_CARROT = 5
OBS_GROWTH = 6           # progres creștere 0..1 (0 dacă nu e nimic)
OBS_HARVESTABLE = 7      # 1 dacă poți recolta
OBS_WATER = 8            # nivelul de apă al celulei curente
OBS_PROGRESS = 9         # iteme țintă / target, tăiat la 1
OBS_WATER_ITEMS = 10     # rezervoare de apă, tăiat la 1 (= 4 rezervoare)
OBS_CAN_PLANT = 11       # 1 dacă îți permiți costul de plantare al culturii
OBS_TIME_LEFT = 12       # timp rămas din buget (1 - ticks/max_ticks)

TASKS: dict[str, dict[str, Any]] = {
    "grass": dict(
        item="hay",
        crop=Entity.GRASS,
        target=32,
        max_ticks=100_000,
        initial_items={},
    ),
    "carrot": dict(
        item="carrot",
        crop=Entity.CARROT,
        target=8,
        max_ticks=100_000,
        # În leaderboard-urile single-drone pornești cu resursele necesare.
        initial_items={"hay": 1_000_000_000.0, "wood": 1_000_000_000.0},
    ),
}

_ACTION_TO_WORLD = {
    0: lambda w: w.move(0),      # North
    1: lambda w: w.move(1),      # East
    2: lambda w: w.move(2),      # South
    3: lambda w: w.move(3),      # West
    4: lambda w: w.till(),
    6: lambda w: w.use_water(),
    7: lambda w: w.harvest(),
    8: lambda w: w.wait(),
}


class FarmerEnv(gym.Env):
    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(
        self,
        task: str = "grass",
        grid_size: int = 8,
        target: int | None = None,
        max_ticks: int | None = None,
        obs_mode: str = "local",
        render_mode: str | None = None,
        *,
        randomize_growth: bool = True,
        yield_per_harvest: float = 1.0,
        initial_items: Mapping[str, float] | None = None,
        initial_water: float = 1.0,
        water_refills: bool = True,
        carrot_plant_cost: Mapping[str, float] | None = None,
        observation_tick_cost: int = 0,
    ) -> None:
        super().__init__()
        if task not in TASKS:
            raise ValueError(f"task necunoscut: {task!r}; alege din {sorted(TASKS)}")
        if obs_mode not in ("local", "full"):
            raise ValueError("obs_mode trebuie să fie 'local' sau 'full'")
        if render_mode not in (None, "ansi"):
            raise ValueError("render_mode suportat doar 'ansi' (sau None)")

        self.task = task
        preset = TASKS[task]

        self.grid_size = int(grid_size)
        self.target = float(preset["target"] if target is None else target)
        self.max_ticks = int(preset["max_ticks"] if max_ticks is None else max_ticks)
        self.obs_mode = obs_mode
        self.render_mode = render_mode

        self.item = preset["item"]
        self.crop = Entity(preset["crop"])

        if initial_items is not None:
            self._initial_items = dict(initial_items)
        else:
            self._initial_items = {
                k: v for k, v in preset["initial_items"].items() if k != self.item
            }
        # itemul țintă pornește mereu de la 0
        self._initial_items[self.item] = 0.0
        self._initial_water = float(initial_water)
        self._yield = float(yield_per_harvest)
        self._randomize_growth = bool(randomize_growth)
        self._water_refills = bool(water_refills)
        self._carrot_plant_cost = carrot_plant_cost
        self._observation_tick_cost = int(observation_tick_cost)

        self.action_space = spaces.Discrete(len(ACTIONS))
        if self.obs_mode == "local":
            obs_dim = OBS_LOCAL_SIZE
        else:
            obs_dim = 6 * self.grid_size * self.grid_size + 6
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        self.world: FarmWorld | None = None
        self._steps = 0
        self._episode_return = 0.0

    # ------------------------------------------------------------------
    def _make_world(self, seed: int) -> FarmWorld:
        return FarmWorld(
            grid_size=self.grid_size,
            seed=seed,
            yield_grass=self._yield if self.item == "hay" else 1.0,
            yield_carrot=self._yield if self.item == "carrot" else 1.0,
            carrot_plant_cost=self._carrot_plant_cost,
            initial_items=self._initial_items,
            initial_water=self._initial_water,
            water_refills=self._water_refills,
            randomize_growth=self._randomize_growth,
        )

    def _can_plant_afford(self) -> float:
        if self.crop == Entity.GRASS:
            return 1.0
        cost = self.world.carrot_plant_cost
        ok = all(self.world.num_items(k) >= v for k, v in cost.items())
        return 1.0 if ok else 0.0

    # ------------------------------------------------------------------
    # Observație
    # ------------------------------------------------------------------
    def _obs_local(self) -> np.ndarray:
        w = self.world
        obs = np.zeros(OBS_LOCAL_SIZE, dtype=np.float32)
        entity = w.get_entity()
        obs[OBS_POS_X] = w.x / w.size
        obs[OBS_POS_Y] = w.y / w.size
        obs[OBS_GROUND] = float(w.get_ground() == Ground.SOIL)
        obs[OBS_ENTITY_NONE] = float(entity == Entity.NONE)
        obs[OBS_ENTITY_GRASS] = float(entity == Entity.GRASS)
        obs[OBS_ENTITY_CARROT] = float(entity == Entity.CARROT)
        obs[OBS_GROWTH] = w.growth_fraction()
        obs[OBS_HARVESTABLE] = float(w.can_harvest())
        obs[OBS_WATER] = float(w.get_water())
        obs[OBS_PROGRESS] = min(1.0, w.num_items(self.item) / max(self.target, 1.0))
        obs[OBS_WATER_ITEMS] = min(1.0, w.water_items)
        obs[OBS_CAN_PLANT] = self._can_plant_afford()
        obs[OBS_TIME_LEFT] = max(0.0, 1.0 - w.tick / max(self.max_ticks, 1))
        return obs

    def _obs_full(self) -> np.ndarray:
        w = self.world
        size = w.size
        e = w.entity
        grown = np.where(
            (e != Entity.NONE) & (w.growth + 1e-9 >= w.growth_needed), 1.0, 0.0
        )
        growth_frac = np.where(
            (e != Entity.NONE) & (w.growth_needed > 0),
            np.minimum(1.0, w.growth / np.maximum(w.growth_needed, 1e-9)),
            0.0,
        )
        channels = np.stack(
            [
                (w.ground == Ground.SOIL).astype(np.float64),
                (e == Entity.NONE).astype(np.float64),
                (e == Entity.GRASS).astype(np.float64),
                (e == Entity.CARROT).astype(np.float64),
                grown,
                growth_frac,
            ]
        ).reshape(-1)
        globals_ = np.array(
            [
                w.x / size,
                w.y / size,
                min(1.0, w.num_items(self.item) / max(self.target, 1.0)),
                min(1.0, w.water_items),
                self._can_plant_afford(),
                max(0.0, 1.0 - w.tick / max(self.max_ticks, 1)),
            ],
            dtype=np.float64,
        )
        return np.concatenate([channels, globals_]).astype(np.float32)

    def _get_obs(self) -> np.ndarray:
        obs = self._obs_local() if self.obs_mode == "local" else self._obs_full()
        return np.clip(obs, 0.0, 1.0).astype(np.float32)

    def _get_info(self, success: bool = False, action_ok: bool = True,
                  action_ticks: int = 0) -> dict[str, Any]:
        w = self.world
        return {
            "ticks": int(w.tick),
            "time_seconds": w.get_time(),
            "steps": self._steps,
            "collected": float(w.num_items(self.item)),
            "target": float(self.target),
            "success": bool(success),
            "action_ok": bool(action_ok),
            "invalid_action": not bool(action_ok),
            "action_ticks": int(action_ticks),
            "pos": (w.x, w.y),
        }

    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        world_seed = int(self.np_random.integers(0, 2**31 - 1))
        self.world = self._make_world(world_seed)
        self._steps = 0
        self._episode_return = 0.0
        # costul citirii observației (dacă e pornit) se plătește la începutul episodului
        if self._observation_tick_cost > 0:
            self.world.advance_ticks(self._observation_tick_cost)
        return self._get_obs(), self._get_info()

    def step(self, action: int):
        if self.world is None:
            raise RuntimeError("apelează reset() înainte de step()")
        if not self.action_space.contains(int(action)):
            raise ValueError(f"acțiune invalidă: {action!r}")

        action = int(action)
        w = self.world
        self._steps += 1

        if action == 5:  # plant
            success, ticks = w.plant(Entity.GRASS if self.task == "grass" else Entity.CARROT)
        else:
            success, ticks = _ACTION_TO_WORLD[action](w)

        # costul senzorilor pentru următoarea observație
        extra = 0
        if self._observation_tick_cost > 0:
            extra = w.advance_ticks(self._observation_tick_cost)

        charged = ticks + extra
        reward = -charged / ACTION_COST
        self._episode_return += reward

        collected = w.num_items(self.item)
        terminated = collected + 1e-9 >= self.target
        truncated = (not terminated) and w.tick >= self.max_ticks

        obs = self._get_obs()
        info = self._get_info(success=terminated, action_ok=success, action_ticks=charged)
        info["episode_return"] = self._episode_return

        if (terminated or truncated) and self.render_mode == "ansi":
            info["ansi"] = self.render()
        return obs, float(reward), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------------
    def render(self):
        w = self.world
        if w is None:
            return None
        lines = []
        for y in range(w.size - 1, -1, -1):
            row = []
            for x in range(w.size):
                e = int(w.entity[y, x])
                grown = w.growth[y, x] + 1e-9 >= w.growth_needed[y, x]
                if e == Entity.CARROT:
                    ch = "C" if grown else "c"
                elif e == Entity.GRASS:
                    ch = "G" if grown else "g"
                else:
                    ch = "_" if w.ground[y, x] == Ground.SOIL else "."
                if x == w.x and y == w.y:
                    ch = "@"
                row.append(ch)
            lines.append(" ".join(row))
        lines.append(
            f"tick={w.tick} ({w.get_time():.2f}s) "
            f"{self.item}={w.num_items(self.item):g}/{self.target:g} "
            f"water={w.water_items:.2f} pos=({w.x},{w.y})"
        )
        text = "\n".join(lines)
        if self.render_mode == "human":
            print(text)
            return None
        return text

    def close(self):
        return None
