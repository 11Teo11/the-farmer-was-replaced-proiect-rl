import numpy as np
import pytest

from farmer_sim.constants import (
    ACTION_COST,
    Entity,
    FAILED_ACTION_COST,
    Ground,
    TICKS_PER_SECOND,
    WAIT_TICKS,
)
from farmer_sim.world import FarmWorld


def test_move_wraps_and_costs():
    w = FarmWorld(grid_size=4, seed=0)
    ok, ticks = w.move(3)  # West from (0,0) -> wrap la (3,0)
    assert ok and ticks == ACTION_COST
    assert (w.x, w.y) == (3, 0)
    ok, ticks = w.move(0)  # North: (3,0) -> (3,1)
    assert ok and (w.x, w.y) == (3, 1)
    assert w.tick == 2 * ACTION_COST
    w.move(0)
    w.move(0)  # y=3
    w.move(0)  # wrap la y=0
    assert (w.x, w.y) == (3, 0)


def test_grass_harvest_and_immediate_regrowth():
    w = FarmWorld(grid_size=4, seed=0)
    assert w.get_entity() == Entity.GRASS
    assert w.can_harvest()
    ok, ticks = w.harvest()
    assert ok and ticks == ACTION_COST
    assert w.num_items("hay") == 1.0
    # iarba rămâne și crește 0.5s = 200 ticks, exact durata acțiunii harvest:
    # la pasul următor e din nou coaptă.
    assert w.get_entity() == Entity.GRASS
    assert w.can_harvest()
    ok, _ = w.harvest()
    assert ok and w.num_items("hay") == 2.0


def test_freshly_tilled_grass_not_ready_until_half_second():
    w = FarmWorld(grid_size=4, seed=0)
    w.till()   # grassland -> soil (iarba dispare)
    assert w.get_entity() == Entity.NONE
    w.till()   # soil -> grassland cu iarbă proaspătă (0.5s = 200 ticks)
    assert w.get_entity() == Entity.GRASS
    # cei 200 ticks ai till-ului au fost exact timpul de creștere => e coaptă
    assert w.can_harvest()


def test_failed_action_costs_one_tick():
    w = FarmWorld(grid_size=4, seed=0)
    w.till()                      # sol gol
    before = w.tick
    ok, ticks = w.harvest()       # nimic de recoltat -> eșec
    assert not ok and ticks == FAILED_ACTION_COST
    assert w.tick - before == FAILED_ACTION_COST

    before = w.tick
    ok, ticks = w.use_water()     # nu are apă? ba da, 1.0 implicit -> verificăm alt caz
    assert ok
    w.water_items = 0.0
    before = w.tick
    ok, ticks = w.use_water()
    assert not ok and ticks == FAILED_ACTION_COST
    assert w.tick - before == FAILED_ACTION_COST


def test_till_toggles_and_clears_entity():
    w = FarmWorld(grid_size=4, seed=0)
    ok, ticks = w.till()
    assert ok and ticks == ACTION_COST
    assert w.get_ground() == Ground.SOIL
    assert w.get_entity() == Entity.NONE
    ok, _ = w.till()
    assert w.get_ground() == Ground.GRASSLAND
    assert w.get_entity() == Entity.GRASS


def test_carrot_plant_needs_soil_and_resources():
    w = FarmWorld(grid_size=4, seed=0)
    ok, ticks = w.plant(Entity.CARROT)          # pe grassland
    assert not ok and ticks == FAILED_ACTION_COST

    w2 = FarmWorld(grid_size=4, seed=0, initial_items={"hay": 1000, "wood": 1000})
    w2.till()
    ok, ticks = w2.plant(Entity.CARROT)
    assert ok and ticks == ACTION_COST
    assert w2.num_items("hay") == 1000 - 512
    assert w2.num_items("wood") == 1000 - 512

    w3 = FarmWorld(grid_size=4, seed=0, initial_items={"hay": 100, "wood": 1000})
    w3.till()
    ok, ticks = w3.plant(Entity.CARROT)
    assert not ok and ticks == FAILED_ACTION_COST
    assert w3.num_items("hay") == 100        # nu s-a scos nimic

    # plantatul pe sol deja ocupat eșuează
    ok, ticks = w2.plant(Entity.CARROT)
    assert not ok and ticks == FAILED_ACTION_COST


def test_carrot_growth_time_without_water():
    w = FarmWorld(grid_size=4, seed=0, initial_items={"hay": 10**6, "wood": 10**6},
                  randomize_growth=False)
    w.till()
    ok, _ = w.plant(Entity.CARROT)
    assert ok
    # plant() costă 200 ticks = 0.5s, timp în care morcovul chiar crește
    remaining_ticks = int(round((6.0 - w.growth[w.y, w.x]) * TICKS_PER_SECOND))
    w.advance_ticks(remaining_ticks - 1)
    assert not w.can_harvest()
    w.advance_ticks(1)
    assert w.can_harvest()
    ok, _ = w.harvest()
    assert ok and w.num_items("carrot") == 1.0
    assert w.get_entity() == Entity.NONE     # solul rămâne gol, tot sol


def test_water_speeds_growth_five_times():
    w0 = FarmWorld(grid_size=4, seed=0, initial_items={"hay": 10**6, "wood": 10**6},
                   randomize_growth=False, water_refills=False)
    w1 = FarmWorld(grid_size=4, seed=0, initial_items={"hay": 10**6, "wood": 10**6},
                   randomize_growth=False, water_refills=False)
    for w in (w0, w1):
        w.till()
        w.plant(Entity.CARROT)
    w1.water[w1.y, w1.x] = 1.0
    w1.advance_ticks(500)          # 1.25s: la 5x => ~6.25s echivalent
    w0.advance_ticks(500)          # 1.25s: la 1x => 1.75s total, încă necopt
    assert w1.can_harvest()
    assert not w0.can_harvest()


def test_use_water_and_refill_and_decay():
    w = FarmWorld(grid_size=4, seed=0, initial_water=0.0, water_refills=False)
    ok, ticks = w.use_water()
    assert not ok and ticks == FAILED_ACTION_COST

    w2 = FarmWorld(grid_size=4, seed=0, initial_water=1.0, water_refills=False)
    ok, ticks = w2.use_water()
    assert ok and ticks == ACTION_COST
    assert w2.water_items == pytest.approx(0.75)
    # 200 ticks = 0.5s de decădere (~1%/s) după aplicare
    assert w2.get_water() == pytest.approx(0.25 * 0.99 ** 0.5, rel=1e-6)

    w3 = FarmWorld(grid_size=4, seed=0, initial_water=0.0, water_refills=True)
    w3.advance_ticks(10 * TICKS_PER_SECOND)
    assert w3.water_items == pytest.approx(0.25)
    w3.advance_ticks(10 * TICKS_PER_SECOND)
    assert w3.water_items == pytest.approx(0.50)

    w4 = FarmWorld(grid_size=4, seed=0)
    w4.water[0, 0] = 1.0
    w4.advance_ticks(TICKS_PER_SECOND)       # 1 secundă
    assert w4.water[0, 0] == pytest.approx(0.99, rel=1e-6)


def test_world_seed_reproducible():
    def run(seed):
        w = FarmWorld(grid_size=4, seed=seed,
                      initial_items={"hay": 10**6, "wood": 10**6})
        needs = []
        for _ in range(5):
            w.till()
            w.plant(Entity.CARROT)
            needs.append(w.growth_needed[w.y, w.x])
            w.move(1)
        return np.array(needs), w.tick

    a, ta = run(7)
    b, tb = run(7)
    c, _ = run(8)
    assert np.allclose(a, b) and ta == tb
    assert not np.allclose(a, c)
