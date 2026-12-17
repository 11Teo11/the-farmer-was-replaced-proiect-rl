"""Constante pentru simularea mecanicii din The Farmer Was Replaced.

Surse: wiki-ul oficial al jocului (pag. *Execution Details*, *Operation Costs*,
*Watering*, *Plant Growth*, *Grounds*, *Carrots*, *Grass*, *Entity Planting Costs*).
Toate valorile care nu sunt confirmate de wiki sunt marcate explicit mai jos.
"""
from __future__ import annotations

from enum import IntEnum

# ---------------------------------------------------------------------------
# Ceasul simulării
# ---------------------------------------------------------------------------
# 1 tick = 2.5 ms la viteza de bază (fără upgrade-uri) => 400 ticks/secundă.
TICKS_PER_SECOND = 400

# Costuri în tick-uri (Operation Costs / Execution Details).
SENSOR_COST = 1          # getter functions: get_pos_x(), can_harvest(), ...
FAILED_ACTION_COST = 1   # funcție eșuată (ex. harvest() pe celulă goală)
ACTION_COST = 200        # funcție care reușește (move, harvest, till, plant, use_item)

# Nu există "wait" în joc. Un ciclu `while not can_harvest(): pass` consumă ~2
# tick-uri. Pentru RL folosim un "idle slot" de aceeași durată cu o acțiune,
# ca timpul să avanseze vizibil. Vezi README secțiunea "Alegere de modelare".
WAIT_TICKS = 200

# ---------------------------------------------------------------------------
# Creșterea plantelor (Plant Growth)
# ---------------------------------------------------------------------------
GRASS_GROWTH_SECONDS = 0.5
# Carrot: Uniform(4.8, 7.2) secunde (min, mean, max).
CARROT_GROWTH_MIN = 4.8
CARROT_GROWTH_MEAN = 6.0
CARROT_GROWTH_MAX = 7.2

# ---------------------------------------------------------------------------
# Apă (Watering)
# ---------------------------------------------------------------------------
WATER_MAX = 1.0              # nivelul solului: 0..1
WATER_TANK = 0.25            # cât adaugă un rezervor (use_item(Items.Water))
WATER_REFILL_SECONDS = 10.0  # un rezervor la fiecare 10 secunde
WATER_REFILL_AMOUNT = 0.25
# "În medie pierde 1% din apa curentă pe secundă, cu oarecare varianță".
# Modelăm determinist: w(t) = w0 * 0.99^t. Vezi README.
WATER_DECAY_PER_SECOND = 0.01

# Viteza de creștere: 1x la water=0, liniar până la 5x la water=1.
WATER_GROWTH_MIN = 1.0
WATER_GROWTH_MAX = 5.0

# ---------------------------------------------------------------------------
# Economie
# ---------------------------------------------------------------------------
# Costul de plantare pentru morcov (Entity Planting Costs): {Hay: 512, Wood: 512}.
CARROT_PLANT_COST = {"hay": 512, "wood": 512}

# ---------------------------------------------------------------------------
# Enumerări
# ---------------------------------------------------------------------------
class Ground(IntEnum):
    GRASSLAND = 0
    SOIL = 1


class Entity(IntEnum):
    NONE = 0
    GRASS = 1
    CARROT = 2


# Direcții în ordinea acțiunilor: N, E, S, W. (x = Est, y = Nord; torus)
DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0))
DIRECTION_NAMES = ("North", "East", "South", "West")

# Acțiunile discrete ale mediului.
ACTIONS = ("N", "E", "S", "W", "till", "plant", "water", "harvest", "wait")
ACTION_INDEX = {name: i for i, name in enumerate(ACTIONS)}
