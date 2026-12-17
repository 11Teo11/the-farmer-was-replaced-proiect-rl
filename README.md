# The Farmer Was Replaced — proiect RL

Repo: <https://github.com/11Teo11/the-farmer-was-replaced-proiect-rl>

Simulator în Python + adaptor **Gymnasium** pentru jocul *The Farmer Was Replaced*, făcut pentru proiectul de *Introducere în Reinforcement Learning* (FMI, an 3, sem. 1).

Scopul mediului: antrenarea unor agenți RL care **minimizează timpul (tick-urile) necesar pentru a obține o cantitate țintă dintr-un item**, pe două task-uri:

| Env | Task | Item țintă | Țintă implicită | Buget implicit |
|---|---|---|---|---|
| `FarmerGrass-v0` | `task="grass"` | Hay | 32 | 100 000 ticks |
| `FarmerCarrot-v0` | `task="carrot"` | Carrot | 8 | 100 000 ticks |

Mecanica e modelată după jocul real: fiecare acțiune costă tick-uri (timp), plantele cresc în functie de apă, iarba crește singură pe pajiște, morcovul cere `till` + `plant` + apă, iar ferma e toroidală.

> **Stadiul actual (v0.1):** mediu complet funcțional pentru `grass` și `carrot`, cu API Gymnasium, render ASCII, baseline scriptat, teste. Urmează: antrenarea algoritmilor (Q-learning / DQN / A2C) și exportul politicii în joc.

### Verificat

- [x] `python -m pytest -q` → **19/19 teste trec** (mecanică, costuri în tick-uri, creștere, apă, economie, API Gymnasium, seed, truncare)
- [x] `examples/check_gym_api.py` → `check_env` OK pe `FarmerGrass-v0` și `FarmerCarrot-v0`
- [x] `pip install -e ".[dev]"` → pachetul `farmer-sim` se instalează și se importă din orice director
- [x] `examples/benchmark.py` → baseline random vs heuristic rulat pe 5 seed-uri (tabel mai jos)
- [ ] validarea față de jocul real prin mod (următorul pas)
- [ ] `train.py` + algoritmi (Q-learning, Double DQN, A2C)
- [ ] `export.py` politică → script în dialectul jocului

---

## Ce conține

```
farmer_sim/
  constants.py      # tick-uri, costuri, reguli de creștere (cu surse în comentarii)
  world.py          # FarmWorld: lumea + API-ul jocului (move, till, plant, harvest, use_water, wait)
  env.py            # FarmerEnv(gym.Env): observație, acțiuni, recompensă, render ANSI
  agents/
    heuristic.py    # baseline scriptat (doar din observație), pentru ambele task-uri
tests/
  test_world.py     # mecanica: costuri în tick-uri, creștere, apă, economie
  test_env.py       # API Gymnasium, recompensă, truncare, seed, checker oficial
examples/
  random_agent.py   # episod cu agent random + render ASCII
  heuristic_agent.py# episod cu baseline-ul scriptat
  benchmark.py      # random vs heuristic, pe 5 seed-uri, ambele task-uri
  check_gym_api.py  # gymnasium.utils.env_checker.check_env
```

---

## Instalare

Python >= 3.10. Din rădăcina repo-ului:

```bash
# (opțional, recomandat) mediu conda
conda create -n tfwr-rl python=3.10 -y
conda activate tfwr-rl

pip install -e ".[dev]"
python -m pytest -q
python examples/check_gym_api.py
python examples/benchmark.py
```

Fără conda merge și cu `venv`, sau direct cu `pip install gymnasium numpy pytest`. (Pe Windows-ul de pe laptop puteți folosi env-ul existent cu torch pentru antrenare; mediul are nevoie doar de `gymnasium` și `numpy`.)

---

## Cum se folosește

```python
import gymnasium as gym
import farmer_sim  # înregistrează FarmerGrass-v0 și FarmerCarrot-v0

env = gym.make("FarmerCarrot-v0")          # sau "FarmerGrass-v0"
obs, info = env.reset(seed=0)

done = False
while not done:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

print(info["ticks"], info["success"], info["collected"])
env.close()
```

Rulează și dintr-un notebook Jupyter (kernel-ul env-ului în care ați făcut `pip install -e ".[dev]"`) sau direct din VSCode cu `python examples/...py`.

Render ASCII (în terminal / notebook):

```python
env = gym.make("FarmerCarrot-v0", render_mode="ansi")
obs, info = env.reset(seed=0)
...
print(env.render())
```

Legendă: `@` drona, `G`/`g` iarbă coaptă/în creștere, `C`/`c` morcov coaptă/în creștere, `_` sol gol, `.` pajiște goală.

### Spațiul de acțiuni (Discrete(9))

| idx | acțiune | corespondent în joc |
|---|---|---|
| 0–3 | `N`, `E`, `S`, `W` | `move(North/East/South/West)` |
| 4 | `till` | `till()` |
| 5 | `plant` | `plant(Entities.Grass)` / `plant(Entities.Carrot)` după task |
| 6 | `water` | `use_item(Items.Water)` (consumă 0.25 apă, adaugă 0.25 pe celulă) |
| 7 | `harvest` | `harvest()` |
| 8 | `wait` | „idle slot" de 200 ticks (vezi *Alegerea de modelare*) |

O acțiune care reușește costă **200 ticks** (0.5 s la viteza de bază); una care eșuează costă **1 tick**, exact ca în joc.

### Observația (`obs_mode="local"`, implicit) — 13 valori în [0, 1]

| idx | semnificație |
|---|---|
| 0, 1 | `x / grid_size`, `y / grid_size` |
| 2 | ground: 0 pajiște, 1 sol |
| 3, 4, 5 | entitate: none / grass / carrot (one-hot) |
| 6 | progres creștere 0..1 (0 dacă nu e nimic) |
| 7 | `can_harvest` |
| 8 | nivelul de apă al celulei curente (0..1) |
| 9 | iteme țintă / target, tăiat la 1 |
| 10 | rezervoare de apă (tăiat la 1 = 4 rezervoare) |
| 11 | `can_plant` (îți permiți costul plantării) |
| 12 | timp rămas: `1 - ticks / max_ticks` |

Observația e **locală** intenționat, ca o politică antrenată pe ea să poată fi tradusă în script de joc doar cu senzori ieftini (`get_pos_x`, `get_ground_type`, `get_entity_type`, `can_harvest`, `get_water`, `num_items`).

Opțional: `obs_mode="full"` dă harta întreagă (6 canale × `grid_size²` + 6 globale) — util ca limită superioară / ablation.

### Recompensa

```
reward = -(ticks_consumați) / 200
```

Deci un pas normal costă `-1`. Return-ul acumulat × 200 = **timpul total în tick-uri** (cu minus). Nu există bonus de terminare: succesul e întotdeauna mai bun decât timeout-ul, pentru că încheie episodul mai devreme (mai puține tick-uri).

- `terminated=True` când `collected >= target` (succes)
- `truncated=True` când `ticks >= max_ticks` (buget epuizat)

`info` conține: `ticks`, `time_seconds`, `steps`, `collected`, `target`, `success`, `action_ok`, `invalid_action`, `action_ticks`, `pos`.

### Parametri utili ai `FarmerEnv`

| parametru | implicit | efect |
|---|---|---|
| `task` | `"grass"` | `"grass"` sau `"carrot"` |
| `grid_size` | `8` | latura fermei (toroidală) |
| `target` | 32 / 8 | iteme necesare pentru terminare |
| `max_ticks` | 100 000 | bugetul de timp (truncare) |
| `obs_mode` | `"local"` | `"local"` sau `"full"` |
| `render_mode` | `None` | `None` sau `"ansi"` |
| `randomize_growth` | `True` | morcov: `Uniform(4.8, 7.2)s`; `False` → fix 6.0s |
| `yield_per_harvest` | `1.0` | multiplicatorul de yield (pentru a calibra cu upgrade-urile din joc) |
| `initial_items` | per task | resurse inițiale (carrot pornește cu hay/wood 1e9, ca leaderboard-ul) |
| `initial_water` | `1.0` | rezervoare de apă la început |
| `water_refills` | `True` | +0.25 apă la fiecare 10s |
| `observation_tick_cost` | `0` | dacă > 0, fiecare observație costă atâtea tick-uri (pentru a imita costul senzorilor în joc) |

Exemplu: `gym.make("FarmerCarrot-v0", grid_size=4, target=4, max_ticks=20_000, randomize_growth=False)`.

---

## Mecanica modelată (și sursele)

| Mecanică | Valoare în simulator | Sursă |
|---|---|---|
| Ceas | 400 ticks/s (1 tick = 2.5 ms, viteză de bază) | wiki *Execution Details* |
| Acțiune reușită | 200 ticks | wiki *Operation Costs* |
| Acțiune eșuată | 1 tick | idem |
| `wait` | 200 ticks | alegere de modelare (jocul nu are `wait`) |
| Iarbă | crește pe pajiște, 0.5 s fix, dă hay | wiki *Grass*, *Plant Growth* |
| Morcov | pe sol, `Uniform(4.8, 7.2)` s, dă carrot | wiki *Carrots*, *Plant Growth* |
| Cost plantare morcov | 512 hay + 512 wood | wiki *Entity Planting Costs* |
| Apă | nivel 0..1 pe celulă; `use_item(Water)` = +0.25, consumă 0.25 | wiki *Watering* |
| Viteza de creștere | 1× la water=0 → 5× la water=1, liniar | wiki *Watering* |
| Uscare | ~1% din apa curentă pe secundă (determinist: `w *= 0.99^t`) | wiki *Watering* |
| Refill apă | +0.25 la fiecare 10 s | wiki *Watering* |
| Fermă | toroidală (wrappa la margini) | wiki *Move* |

### Alegeri de modelare (de știut la prezentare)

1. **`wait` = 200 ticks.** Jocul nu are funcție de așteptare; un `while` de verificare costă ~2 ticks. Am ales un „idle slot" egal cu o acțiune ca timpul să avanseze la o granularitate utilă pentru RL. Costul e că RL poate „aștepta" în pași de 0.5 s.
2. **`till()` șterge entitatea** de pe celulă și comută pajiște ↔ sol. (Wiki-ul spune doar că schimbă terenul.)
3. **Uscarea apei e deterministă** (fără varianța aleatoare din joc). Media e corectă; varianța lipsă nu schimbă politica optimă.
4. **Yield implicit 1 per recoltă.** În joc, upgrade-urile de yield multiplică producția (ex. iarbă 100% → 200% → 400%...). Valoarea exactă pentru „toate unlock-urile" se calibrează rulând un script în joc și se setează din `yield_per_harvest`.
5. **Fără polyculture, fără unlock-uri, fără fertilizator** în acest slice. Sunt planificate pentru etapele următoare.
6. **Costul senzorilor** e 0 implicit în observație; pornește `observation_tick_cost` când compari cu scriptul exportat.

### Un rezultat interesant despre `grass`

Iarba crește în 0.5 s = 200 ticks, exact durata unei recolte. Deci după fiecare `harvest()` iarba e din nou coaptă, iar politica optimă e să recoltezi **aceeași celulă în buclă** (1 hay / 200 ticks), nu să hoinărești prin fermă. Baseline-ul din `heuristic.py` face exact asta. Task-ul e bun ca smoke test pentru algoritmi, dar comparația interesantă e pe `carrot`.

---

## Rezultate baseline (5 seed-uri)

`python examples/benchmark.py`:

| env | agent | succes | ticks (medie) | secunde de joc | pași |
|---|---|---|---|---|---|
| `FarmerGrass-v0` | random | 100% | 57 968 ± 4 873 | 144.9 | 338 |
| `FarmerGrass-v0` | heuristic | 100% | **6 400** | 16.0 | 32 |
| `FarmerCarrot-v0` | random | 0% | timeout 100 000 | 250.0 | 604 |
| `FarmerCarrot-v0` | heuristic | 100% | **45 800** | 114.5 | 229 |

Recompensa return-ului pentru heuristic: `-6400/200 = -32`, respectiv `-45800/200 = -229`.

---

## Cum validăm față de jocul real

Mod-ul BepInEx (`localhost:8787`) expune `POST /run-script` cu `mode="simulate"` (seed fix, unlocks, items) și `GET /poll` (inventar + `sim_time_seconds`).

Pașii de validare:

1. Rulați în joc un script simplu (ex. `harvest()` de 32 de ori pe același loc) cu `simulate`, seed fix, unlocks maxime, items potrivite.
2. Rulați aceleași acțiuni în `FarmWorld` (sau folosiți `examples/heuristic_agent.py` ca referință).
3. Comparați `ticks` / `sim_time_seconds` și inventarul; calibrați `yield_per_harvest`, costurile și eventual `observation_tick_cost`.
4. Orice diferență se documentează în raport (secțiunea „validare").

Ticks-urile din simulator sunt la viteza de bază (400/s); în joc, upgrade-urile de viteză schimbă secundele, dar **nu** costul în tick-uri al acțiunilor — de aceea tick-ul e unitatea potrivită pentru comparații.

---

## Ce urmează

1. Algoritmi: Q-learning tabelar (baseline), Double DQN, A2C (adaptate din laboratoarele 3/5/8).
2. `train.py` cu config YAML, seed-uri, logging CSV, curbe de învățare.
3. `export.py`: politica antrenată → arbore de decizie → script în dialectul jocului (rulabil prin mod).
4. Extindere: mai multe culturi, polyculture, unlock-uri, task-uri de tip leaderboard.
