# E1: deterministic events (TASK-20261223-046, t3)

Written from the two transition logs **before any predictor arm was scored**. This is a measurement instrument, never a model input.
Rule and scorer: `src/pipeline/predictor_scoring.py`. Report: `scripts/report_translog_events.py`, run on the PC (CPU) at commit
`937260a`. Logs: seeds 7400 and 7401, 999,424 transitions each, manifest sha256 `9d69b0c4...` and `8cd958f1...` (E1_LOG.md).
"last30" = updates 172-244 (299,008 transitions). Every action x class, for both seeds and both ranges:
[results/E1/events/tables.md](results/E1/events/tables.md). The achievement bits were not read.

## Summary

* **0.95 pooled accuracy is informative.** On last30, "always fails" gets 41.7 / 38.3 % (seeds 7400 / 7401), the pooled majority 58.3 / 61.7 %, and
  the majority of each type 76.6 / 78.8 %. Failures do not dominate there; over the whole log they do (63.0 / 59.7 %), but far below 95 %.
  The outcome is a function of what is visible in all but 21 of about 544,000 attempts, so 0.95 and 0.998 are both reachable.
* **It says little about rare types.** Stone tools, coal and iron give 1,011 / 1,019 successes on last30: 1.4 % of the attempts and 2.4 / 2.3 % of the
  successes. An arm that misses **all** of them can still pass the accuracy line and the success-recall condition. Read the per-type rows.
* **24.1 / 27.6 % of the last30 attempts cannot fail** (wood, drinking below 9). The pooled figure without constant types is reported next to the line.
* **0.80 exact is reachable and informative, but the usable range is narrow.** "Nothing changes" already gets 74.8 / 73.8 % on last30; the best
  prediction from one observation gets about 87 % (86.9 / 86.6). So 0.80 needs a bit less than half of the gain that is available without memory. Caveat (ii)
  of the README ("0.80 may be above what is reachable") does not hold for these logs.
* The lines are not moved.

## Definition

An **attempt** is one of these actions, awake (sleeping bit 0 before the step), in a step that does not end the episode, and readable:

| type | attempt | success |
|---|---|---|
| `make_*` (6) | actions 11-16, anywhere | the item's count +1 |
| `place_stone`, `_table`, `_furnace`, `_plant` | actions 7-10, anything in front | that class is in front afterwards and was not before |
| `collect_wood`, `_stone`, `_coal`, `_iron`, `_diamond` | DO facing tree, stone, coal, iron, diamond | resource +1; **if the count is already 9: the block in front is gone** |
| `drink_water` | DO facing water | drink +1 |
| `eat_ripe_plant` | DO facing a ripe plant | the cell in front is an unripe plant afterwards |

* The true success uses the true next observation. An arm's predicted success is the same function of its predicted inventory, intrinsics and front class.
* **Front cell after the action:** the cell faced in the *next* observation (true direction bits), class from the next map. For every action except
  movement the agent and its direction stay, so this is the old target cell; no event is a movement. For a movement it is the
  cell faced after it. One definition for all arms; a network is read at that cell (`front_cell`).
* **Count at the cap of 9.** Mining stays readable through the block (179 attempts, all successes). Crafting an item already at 9 (10 attempts) and
  drinking at 9 (18,959 attempts) are unreadable: excluded and counted. This depends only on the observation before the step.
* Attempts with unmet preconditions count; they are the failures.

## What DO did, per class in front (awake, non-ending steps: n / % with the effect)

"Same situation" = equal class and mob in front, inventory, and table / furnace among the 8 neighbours. "Other outcome" = rows that differ from
the most frequent outcome of their situation, of the rows whose situation occurs more than once.

| DO facing | effect | 7400 all | 7400 last30 | 7401 all | 7401 last30 | same situation, other outcome (7400, 7401) |
|---|---|---|---|---|---|---|
| grass | sapling +1 | 91054 / 9.36 | 24078 / 9.04 | 102843 / 8.77 | 22218 / 7.33 | 8344 of 89400, 8884 of 101025 |
| water | drink +1 (when below 9) | 7333 / 100.00 | 2353 / 100.00 | 6979 / 100.00 | 2161 / 100.00 | 0 of 16138, 0 of 16469 |
| tree | wood +1 or tree gone | 39687 / 100.00 | 14745 / 100.00 | 44533 / 100.00 | 17633 / 100.00 | 0 of 37773, 0 of 42721 |
| stone | stone +1 or block gone | 25529 / 58.78 | 10848 / 73.39 | 22963 / 58.53 | 10347 / 72.67 | 0 of 23541, 0 of 21232 |
| coal | coal +1 or block gone | 1479 / 41.24 | 864 / 43.63 | 1181 / 40.90 | 674 / 48.96 | 0 of 1103, 0 of 866 |
| iron | iron +1 or block gone | 1087 / 2.02 | 403 / 4.22 | 665 / 3.91 | 306 / 7.84 | 0 of 981, 0 of 561 |
| diamond | diamond +1 or block gone | 148 / 0.00 | 81 / 0.00 | 50 / 0.00 | 18 / 0.00 | 0 of 129, 0 of 40 |
| ripe_plant | inventory or front cell changes | 0 | 0 | 0 | 0 | -, - |
| plant | none | 5213 / 0.00 | 351 / 0.00 | 6375 / 0.00 | 249 / 0.00 | 0 of 5107, 0 of 6274 |
| table | inventory or front cell changes | 4164 / 0.07 | 953 / 0.10 | 4139 / 0.17 | 739 / 0.41 | 3 of 3950, 6 of 3922 |
| furnace | inventory or front cell changes | 2853 / 0.35 | 621 / 0.48 | 2875 / 0.14 | 740 / 0.27 | 6 of 2633, 3 of 2658 |
| sand | inventory or front cell changes | 7432 / 0.00 | 2133 / 0.00 | 6820 / 0.00 | 1232 / 0.00 | 0 of 7021, 0 of 6328 |
| path | inventory or front cell changes | 5796 / 0.00 | 2659 / 0.00 | 3823 / 0.00 | 1523 / 0.00 | 0 of 5087, 0 of 3133 |
| lava | inventory or front cell changes | 81 / 0.00 | 35 / 0.00 | 33 / 0.00 | 12 / 0.00 | 0 of 62, 0 of 23 |
| out_of_bounds | inventory or front cell changes | 397 / 0.00 | 93 / 0.00 | 228 / 0.00 | 45 / 0.00 | 0 of 335, 0 of 168 |

**Placing** never worked on trees, ores, stone, tables, furnaces, plants or outside the world. Stone went on grass, sand, path, water and lava; table and
furnace on grass, sand, path and lava; a sapling only on grass. For **crafting**, equal inventory and equal table / furnace
nearby always gave the same outcome.

## Borderline cases

* **Sapling from grass: excluded.** 7.3-9.4 % of the tries, and equal situations differ. Random.
* **Cows and hostile mobs: excluded.** Their health is not visible. A mob stands on grass, sand or path, never on an included
  class, so no collecting or drinking attempt has a mob in front (0 of about 170,000, attempts at the cap included).
* **A mob in the target cell when placing: kept.** The mob is visible and the placement failed every time (4,399 of 4,399). An arrow does not block: 65 of 216
  placements with an arrow in the target cell went through.
* **Water: kept, below 9 only.** Drink rose in 14,312 of 14,312 attempts. It never fails, so it carries no information about failures.
* **Ripe plant: kept in the rule, never attempted** (n = 0 in both logs). The data therefore neither support nor refute it, and it has no effect on any
  number. DO on an unripe plant did nothing in 11,588 cases and is not an event.
* **Diamond, iron pickaxe, iron sword: never succeeded.** They stay in the pool as failures. These logs cannot show whether an arm learns them.
* **Table or furnace placed but gone in the same step: 36 attempts** (16 + 20 of about 98,000). The material is paid, but the cell shows path. An
  arrow or a skeleton was in view in all 36, and in the env source an arrow turns a table or furnace into path. They count as failures because the registered effect is not there. This is the only source of the 21 conflicting outcomes.
* **Asleep: excluded.** 61,400 / 53,140 such attempts; none changed the inventory or had an effect.
* **Episode-ending steps: excluded** (5,173 / 5,375); the next observation belongs to a new episode.

## Exact-match ceiling

Two sources limit "all 16 values right":

* **Hidden counters.** Food, drink and energy fall after exactly 26, 21 and 31 awake steps (100 % of about 90,000 undisturbed intervals). One observation
  does not show the counter, but a model with memory of the episode could count. With health recovery and sleep these are most of the unexplained changes.
* **Random or hidden events:** damage of 2 or more (1.4-1.7 % of last30 steps), saplings (0.55-0.73 %), cows (0.3-0.7 %).

| last30, % of non-ending steps | 7400 | 7401 |
|---|---|---|
| "nothing changes" | 74.80 | 73.78 |
| intrinsics change not caused visibly by the action | 12.10 | 12.25 |
| **ceiling from one observation** (all events right, no such change, no sapling, no cow) | **86.94** | **86.62** |
| the same, estimated with the most frequent change per visible context, fitted on the other seed | 86.48 | 86.62 |
| ceiling if every counter were known (memory) | 97.55 | 97.12 |

**Correction (audit, 2026-12-25, after scoring):** the one-observation figure is not an upper bound. X0, without memory, reaches 88.9 / 89.2 % (E1_TREES.md), probably because the light level
shows the time of day. Read "ceiling" and "limit" for it here and in the summary as "estimate that ignores the light level". The event table and the lines are unchanged.

The two estimates of the one-observation ceiling agree. They take the event outcomes as known, so they are upper values. The last row is optimistic
as well: it treats every health change of one point as a counter. X0 has no memory, so about 87 % is its limit; W0-W2 may exceed it. An arm at 0.80 has not
necessarily learned rare events: read `inv_exact` and `intr_exact` apart ("nothing changes": 86.2 / 85.3 and 86.9 / 86.5 % on last30).

# Tables

In the tables, `ceiling_one_observation` and `ceiling_counters_known` are the ceilings above; `modal_*` is the context estimate, fitted on the same data or
on the other seed; `majority_per_type` predicts the majority of each type. A reward ratio of 100.00 % is 1.0.

## Events: attempts and successes

| type | 7400 all: n / success % | 7400 last30: n / success % | 7401 all: n / success % | 7401 last30: n / success % |
|---|---|---|---|---|
| make_wood_pickaxe | 36076 / 18.47 | 7056 / 36.07 | 28003 / 23.43 | 4525 / 55.43 |
| make_stone_pickaxe | 12721 / 3.07 | 4639 / 7.35 | 14432 / 4.82 | 6815 / 9.07 |
| make_iron_pickaxe | 6522 / 0.00 | 903 / 0.00 | 4316 / 0.00 | 188 / 0.00 |
| make_wood_sword | 21768 / 21.48 | 4085 / 46.90 | 23252 / 22.35 | 3442 / 58.43 |
| make_stone_sword | 14936 / 2.30 | 4045 / 6.82 | 5366 / 1.01 | 1776 / 2.65 |
| make_iron_sword | 6550 / 0.00 | 456 / 0.00 | 6305 / 0.00 | 556 / 0.00 |
| place_stone | 27106 / 24.46 | 6962 / 46.64 | 25831 / 23.67 | 7502 / 42.80 |
| place_table | 29539 / 35.56 | 4939 / 75.89 | 30341 / 38.00 | 5316 / 82.73 |
| place_furnace | 17826 / 21.09 | 4264 / 43.13 | 20783 / 18.42 | 5972 / 36.25 |
| place_plant | 29960 / 24.46 | 4358 / 46.10 | 31034 / 24.83 | 4435 / 35.87 |
| collect_wood | 39687 / 100.00 | 14745 / 100.00 | 44533 / 100.00 | 17633 / 100.00 |
| collect_stone | 25529 / 58.78 | 10848 / 73.39 | 22963 / 58.53 | 10347 / 72.67 |
| collect_coal | 1479 / 41.24 | 864 / 43.63 | 1181 / 40.90 | 674 / 48.96 |
| collect_iron | 1087 / 2.02 | 403 / 4.22 | 665 / 3.91 | 306 / 7.84 |
| collect_diamond | 148 / 0.00 | 81 / 0.00 | 50 / 0.00 | 18 / 0.00 |
| drink_water | 7333 / 100.00 | 2353 / 100.00 | 6979 / 100.00 | 2161 / 100.00 |
| eat_ripe_plant | 0 / - | 0 / - | 0 / - | 0 / - |
| pooled | 278267 / 37.00 | 71001 / 58.27 | 266034 / 40.28 | 71666 / 61.70 |
| pooled_types_that_vary | 218027 / 25.65 | 52463 / 46.27 | 203851 / 27.29 | 51110 / 47.78 |

## Baselines, pooled over attempts (%)

| | 7400 all | 7400 last30 | 7401 all | 7401 last30 |
|---|---|---|---|---|
| always_fails | 63.00 | 41.73 | 59.72 | 38.30 |
| majority | 63.00 | 58.27 | 59.72 | 61.70 |
| majority_per_type | 81.51 | 76.56 | 80.56 | 78.82 |
| nothing changes: success_accuracy | 63.00 | 41.73 | 59.72 | 38.30 |
| nothing changes: success_recall | 0.00 | 0.00 | 0.00 | 0.00 |
| nothing changes: inv_intr_exact | 77.85 | 74.80 | 77.25 | 73.78 |
| nothing changes: inv_exact | 89.54 | 86.20 | 89.02 | 85.33 |
| nothing changes: intr_exact | 87.06 | 86.90 | 86.83 | 86.51 |
| nothing changes: front_accuracy | 71.82 | 63.17 | 71.55 | 61.15 |
| nothing changes: front_accuracy_changed | 0.00 | 0.00 | 0.00 | 0.00 |
| nothing changes: reward_mse_ratio | 100.00 | 100.00 | 100.00 | 100.00 |

## Excluded attempts (episode end / asleep / unreadable at the cap)

| type | 7400 all | 7400 last30 | 7401 all | 7401 last30 |
|---|---|---|---|---|
| make_wood_pickaxe | 183 / 9720 / 1 | 18 / 2001 / 0 | 231 / 7839 / 9 | 11 / 580 / 0 |
| make_stone_pickaxe | 117 / 3797 / 0 | 22 / 1749 / 0 | 142 / 2943 / 0 | 60 / 171 / 0 |
| make_iron_pickaxe | 82 / 2991 / 0 | 7 / 494 / 0 | 60 / 5179 / 0 | 6 / 1924 / 0 |
| make_wood_sword | 120 / 6495 / 0 | 3 / 697 / 0 | 147 / 3300 / 0 | 5 / 152 / 0 |
| make_stone_sword | 211 / 6909 / 0 | 44 / 2266 / 0 | 61 / 1482 / 0 | 29 / 644 / 0 |
| make_iron_sword | 105 / 6911 / 0 | 4 / 507 / 0 | 78 / 6399 / 0 | 7 / 800 / 0 |
| place_stone | 241 / 4375 / 0 | 38 / 952 / 0 | 281 / 5838 / 0 | 49 / 1627 / 0 |
| place_table | 148 / 5581 / 0 | 13 / 428 / 0 | 191 / 4422 / 0 | 20 / 48 / 0 |
| place_furnace | 144 / 1920 / 0 | 12 / 145 / 0 | 179 / 3079 / 0 | 25 / 14 / 0 |
| place_plant | 115 / 7836 / 0 | 9 / 937 / 0 | 150 / 6069 / 0 | 22 / 466 / 0 |
| collect_wood | 159 / 1381 / 0 | 46 / 13 / 0 | 263 / 1867 / 0 | 79 / 60 / 0 |
| collect_stone | 241 / 1009 / 0 | 106 / 33 / 0 | 253 / 707 / 0 | 116 / 98 / 0 |
| collect_coal | 16 / 54 / 0 | 13 / 1 / 0 | 7 / 59 / 0 | 5 / 7 / 0 |
| collect_iron | 13 / 60 / 0 | 6 / 0 / 0 | 8 / 27 / 0 | 3 / 0 / 0 |
| collect_diamond | 2 / 0 / 0 | 2 / 0 / 0 | 1 / 8 / 0 | 1 / 0 / 0 |
| drink_water | 165 / 2361 / 9116 | 31 / 22 / 920 | 168 / 3922 / 9843 | 31 / 38 / 655 |
| eat_ripe_plant | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

## Same visible situation, different success? (whole log)

| type | 7400: in repeated situations / minority | 7401: in repeated situations / minority | failed but inventory changed | succeeded, inventory unchanged | mining at count 9 |
|---|---|---|---|---|---|
| make_wood_pickaxe | 33850 / 0 | 25891 / 0 | 0 + 0 | 0 + 0 | - + - |
| make_stone_pickaxe | 10055 / 0 | 11648 / 0 | 0 + 0 | 0 + 0 | - + - |
| make_iron_pickaxe | 5130 / 0 | 3686 / 0 | 0 + 0 | 0 + 0 | - + - |
| make_wood_sword | 20128 / 0 | 21796 / 0 | 0 + 0 | 0 + 0 | - + - |
| make_stone_sword | 12009 / 0 | 4110 / 0 | 0 + 0 | 0 + 0 | - + - |
| make_iron_sword | 5477 / 0 | 5392 / 0 | 0 + 0 | 0 + 0 | - + - |
| place_stone | 23708 / 0 | 22182 / 0 | 0 + 0 | 0 + 0 | - + - |
| place_table | 27867 / 3 | 28806 / 7 | 7 + 9 | 0 + 0 | - + - |
| place_furnace | 15018 / 6 | 17720 / 5 | 12 + 8 | 0 + 0 | - + - |
| place_plant | 27821 / 0 | 28937 / 0 | 0 + 0 | 0 + 0 | - + - |
| collect_wood | 37773 / 0 | 42721 / 0 | 0 + 0 | 5 + 12 | 5 + 12 |
| collect_stone | 23541 / 0 | 21232 / 0 | 0 + 0 | 148 + 14 | 148 + 14 |
| collect_coal | 1103 / 0 | 866 / 0 | 0 + 0 | 0 + 0 | 0 + 0 |
| collect_iron | 981 / 0 | 561 / 0 | 0 + 0 | 0 + 0 | 0 + 0 |
| collect_diamond | 129 / 0 | 40 / 0 | 0 + 0 | 0 + 0 | 0 + 0 |
| drink_water | 7018 / 0 | 6618 / 0 | 0 + 0 | - + - | - + - |
| eat_ripe_plant | - | - | - + - | - + - | - + - |

Attempts while asleep (excluded): 61400, of which 0 would read as success and 0 changed the inventory; 53140, of which 0 would read as success and 0 changed the inventory

## Intrinsics, inventory and the exact-match ceiling (% of non-ending steps)

| | 7400 all | 7400 last30 | 7401 all | 7401 last30 |
|---|---|---|---|---|
| steps | 994251 | 297801 | 994049 | 297688 |
| asleep | 11.13 | 5.76 | 10.47 | 4.19 |
| any_intrinsics_change | 12.94 | 13.10 | 13.17 | 13.49 |
| any_free_change | 12.16 | 12.10 | 12.21 | 12.25 |
| health_plus_1 | 0.67 | 0.73 | 0.70 | 0.80 |
| health_minus_1 | 0.44 | 0.67 | 0.36 | 0.54 |
| food_minus_1 | 3.19 | 3.23 | 3.11 | 3.09 |
| drink_minus_1 | 3.52 | 3.54 | 3.56 | 3.69 |
| energy_change | 3.25 | 3.12 | 3.22 | 3.05 |
| damage_2_or_more | 1.67 | 1.39 | 1.81 | 1.66 |
| drank | 0.74 | 0.79 | 0.70 | 0.73 |
| ate | 0.14 | 0.34 | 0.39 | 0.70 |
| sapling_collected | 0.86 | 0.73 | 0.91 | 0.55 |
| inventory_change | 10.46 | 13.80 | 10.98 | 14.67 |
| inventory_change_outside_events | 0.86 | 0.74 | 0.91 | 0.55 |
| ceiling_one_observation | 86.94 | 86.94 | 86.61 | 86.62 |
| ceiling_counters_known | 97.35 | 97.55 | 96.91 | 97.12 |
| damage_with_hostile_in_front | 0.21 | 0.15 | 0.20 | 0.14 |
| modal_same_data | 87.07 | 87.19 | 86.80 | 86.94 |
| modal_other_seed | 86.79 | 86.48 | 86.63 | 86.62 |

## Intervals between two falls

| seed | food | drink | energy |
|---|---|---|---|
| 7400 | 26 steps in 100.0 % of 15761 | 21 steps in 100.0 % of 18707 | 31 steps in 100.0 % of 11236 |
| 7401 | 26 steps in 100.0 % of 13408 | 21 steps in 100.0 % of 19596 | 31 steps in 100.0 % of 11680 |
