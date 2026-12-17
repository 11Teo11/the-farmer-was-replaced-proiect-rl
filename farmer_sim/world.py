"""FarmWorld: lumea în tick-uri, cu API-ul de bază al jocului.

Fiecare metodă publică modelează o funcție din joc:
    move(direction), till(), plant(entity), harvest(), use_water(), wait()
și întoarce `(success, ticks)`. Efectul are loc imediat, apoi ceasul avansează
cu costul acțiunii (exact ca în joc: "all side-effects happen at the start").
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from .constants import (
    ACTION_COST,
    CARROT_GROWTH_MAX,
    CARROT_GROWTH_MEAN,
    CARROT_GROWTH_MIN,
    CARROT_PLANT_COST,
    DIRECTIONS,
    Entity,
    FAILED_ACTION_COST,
    GRASS_GROWTH_SECONDS,
    Ground,
    TICKS_PER_SECOND,
    WAIT_TICKS,
    WATER_DECAY_PER_SECOND,
    WATER_GROWTH_MAX,
    WATER_GROWTH_MIN,
    WATER_MAX,
    WATER_REFILL_AMOUNT,
    WATER_REFILL_SECONDS,
    WATER_TANK,
)

# k astfel încât exp(-k * 1s) = 1 - 0.01
_DECAY_K = -math.log(1.0 - WATER_DECAY_PER_SECOND)
_WATER_SPEEDUP = WATER_GROWTH_MAX - WATER_GROWTH_MIN  # 4.0
_EPS = 1e-9


class FarmWorld:
    def __init__(
        self,
        grid_size: int = 8,
        seed: int | None = None,
        *,
        yield_grass: float = 1.0,
        yield_carrot: float = 1.0,
        carrot_plant_cost: Mapping[str, float] | None = None,
        initial_items: Mapping[str, float] | None = None,
        initial_water: float = 1.0,
        water_refills: bool = True,
        randomize_growth: bool = True,
    ) -> None:
        if grid_size < 1:
            raise ValueError("grid_size trebuie să fie >= 1")
        self.size = int(grid_size)
        self.rng = np.random.default_rng(seed)

        self.tick = 0
        self.x = 0
        self.y = 0

        shape = (self.size, self.size)  # indexare [y, x]
        self.ground = np.full(shape, Ground.GRASSLAND, dtype=np.int64)
        # La început toată ferma e pajiște cu iarbă deja crescută.
        self.entity = np.full(shape, Entity.GRASS, dtype=np.int64)
        self.growth = np.full(shape, GRASS_GROWTH_SECONDS, dtype=np.float64)
        self.growth_needed = np.full(shape, GRASS_GROWTH_SECONDS, dtype=np.float64)
        self.water = np.zeros(shape, dtype=np.float64)

        self.items: dict[str, float] = {k: float(v) for k, v in (initial_items or {}).items()}
        self.water_items = float(initial_water)
        self.water_refills = bool(water_refills)

        self.yield_grass = float(yield_grass)
        self.yield_carrot = float(yield_carrot)
        self.carrot_plant_cost = dict(CARROT_PLANT_COST if carrot_plant_cost is None else carrot_plant_cost)
        self.randomize_growth = bool(randomize_growth)

    # ------------------------------------------------------------------
    # Ceasul / creșterea
    # ------------------------------------------------------------------
    def _advance(self, ticks: int) -> None:
        """Avansează lumea cu `ticks` tick-uri (integrare analitică)."""
        if ticks <= 0:
            return
        t0 = self.tick / TICKS_PER_SECOND
        self.tick += int(ticks)
        t1 = self.tick / TICKS_PER_SECOND
        dt = t1 - t0

        # water(t) = w0 * exp(-k t)  =>  factor de decădere pe interval
        decay = math.exp(-_DECAY_K * dt)
        # integrala vitezei de creștere pe interval:
        #   int_0^dt (1 + 4*w0*e^{-k s}) ds = dt + 4*w0*(1-decay)/k
        grown = (WATER_GROWTH_MIN * dt
                 + _WATER_SPEEDUP * (1.0 - decay) / _DECAY_K * self.water)

        alive = self.entity != Entity.NONE
        self.growth[alive] = np.minimum(
            self.growth[alive] + grown[alive], self.growth_needed[alive]
        )
        self.water *= decay

        if self.water_refills:
            n_refills = (math.floor(t1 / WATER_REFILL_SECONDS)
                         - math.floor(t0 / WATER_REFILL_SECONDS))
            if n_refills > 0:
                self.water_items += n_refills * WATER_REFILL_AMOUNT

    def _finish(self, success: bool) -> tuple[bool, int]:
        cost = ACTION_COST if success else FAILED_ACTION_COST
        self._advance(cost)
        return success, cost

    # ------------------------------------------------------------------
    # Acțiuni (API-ul jocului)
    # ------------------------------------------------------------------
    def move(self, direction: int) -> tuple[bool, int]:
        dx, dy = DIRECTIONS[direction % 4]
        self.x = (self.x + dx) % self.size
        self.y = (self.y + dy) % self.size
        return self._finish(True)

    def till(self) -> tuple[bool, int]:
        y, x = self.y, self.x
        if self.ground[y, x] == Ground.GRASSLAND:
            self.ground[y, x] = Ground.SOIL
            self.entity[y, x] = Entity.NONE
        else:
            self.ground[y, x] = Ground.GRASSLAND
            self.entity[y, x] = Entity.GRASS
        self.growth[y, x] = 0.0
        self.growth_needed[y, x] = (
            GRASS_GROWTH_SECONDS if self.ground[y, x] == Ground.GRASSLAND else 0.0
        )
        return self._finish(True)

    def plant(self, crop: Entity) -> tuple[bool, int]:
        crop = Entity(crop)
        y, x = self.y, self.x
        if self.ground[y, x] != Ground.SOIL or self.entity[y, x] != Entity.NONE:
            return self._finish(False)

        if crop == Entity.CARROT:
            if any(self.items.get(k, 0.0) + _EPS < v for k, v in self.carrot_plant_cost.items()):
                return self._finish(False)
            for k, v in self.carrot_plant_cost.items():
                self.items[k] -= v
            if self.randomize_growth:
                needed = float(self.rng.uniform(CARROT_GROWTH_MIN, CARROT_GROWTH_MAX))
            else:
                needed = CARROT_GROWTH_MEAN
        elif crop == Entity.GRASS:
            needed = GRASS_GROWTH_SECONDS
        else:
            raise ValueError(f"crop nesuportat: {crop}")

        self.entity[y, x] = crop
        self.growth[y, x] = 0.0
        self.growth_needed[y, x] = needed
        return self._finish(True)

    def harvest(self) -> tuple[bool, int]:
        y, x = self.y, self.x
        entity = self.entity[y, x]
        if entity == Entity.NONE or self.growth[y, x] + _EPS < self.growth_needed[y, x]:
            return self._finish(False)

        if entity == Entity.GRASS:
            self.items["hay"] = self.items.get("hay", 0.0) + self.yield_grass
            self.growth[y, x] = 0.0
            self.growth_needed[y, x] = GRASS_GROWTH_SECONDS
        elif entity == Entity.CARROT:
            self.items["carrot"] = self.items.get("carrot", 0.0) + self.yield_carrot
            self.entity[y, x] = Entity.NONE
            self.growth[y, x] = 0.0
            self.growth_needed[y, x] = 0.0
        return self._finish(True)

    def use_water(self) -> tuple[bool, int]:
        if self.water_items + _EPS < WATER_TANK:
            return self._finish(False)
        self.water_items -= WATER_TANK
        y, x = self.y, self.x
        self.water[y, x] = min(WATER_MAX, self.water[y, x] + WATER_TANK)
        return self._finish(True)

    def wait(self) -> tuple[bool, int]:
        self._advance(WAIT_TICKS)
        return True, WAIT_TICKS

    def advance_ticks(self, ticks: int) -> int:
        """Avansare explicită (folosită pentru costul observației etc.)."""
        self._advance(ticks)
        return int(ticks)

    # ------------------------------------------------------------------
    # Getters (senzori; în joc costă 1 tick fiecare)
    # ------------------------------------------------------------------
    def get_pos(self) -> tuple[int, int]:
        return self.x, self.y

    def get_ground(self) -> Ground:
        return Ground(int(self.ground[self.y, self.x]))

    def get_entity(self) -> Entity:
        return Entity(int(self.entity[self.y, self.x]))

    def growth_fraction(self) -> float:
        y, x = self.y, self.x
        if self.entity[y, x] == Entity.NONE or self.growth_needed[y, x] <= 0:
            return 0.0
        return float(min(1.0, self.growth[y, x] / self.growth_needed[y, x]))

    def can_harvest(self) -> bool:
        y, x = self.y, self.x
        return bool(self.entity[y, x] != Entity.NONE
                    and self.growth[y, x] + _EPS >= self.growth_needed[y, x])

    def get_water(self) -> float:
        return float(self.water[self.y, self.x])

    def num_items(self, item: str) -> float:
        return float(self.items.get(item, 0.0))

    def get_ticks(self) -> int:
        return int(self.tick)

    def get_time(self) -> float:
        return self.tick / TICKS_PER_SECOND

    def unwatered_growth_seconds(self, crop: Entity) -> float:
        """Timpul rămas de creștere dacă nu s-ar mai uda (folosit la diagnostic)."""
        y, x = self.y, self.x
        if self.entity[y, x] != crop:
            return 0.0
        remaining = max(0.0, self.growth_needed[y, x] - self.growth[y, x])
        if self.water[y, x] <= _EPS:
            return remaining
        speed = 1.0 + _WATER_SPEEDUP * self.water[y, x]
        return remaining / speed
