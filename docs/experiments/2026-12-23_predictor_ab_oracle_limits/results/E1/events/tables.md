### Events: attempts and successes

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

### Baselines, pooled over attempts (%)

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

### Excluded attempts (episode end / asleep / unreadable at the cap)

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

### Same visible situation, different success? (whole log)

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

### Intrinsics, inventory and the exact-match ceiling (% of non-ending steps)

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

### Intervals between two falls

| seed | food | drink | energy |
|---|---|---|---|
| 7400 | 26 steps in 100.0 % of 15761 | 21 steps in 100.0 % of 18707 | 31 steps in 100.0 % of 11236 |
| 7401 | 26 steps in 100.0 % of 13408 | 21 steps in 100.0 % of 19596 | 31 steps in 100.0 % of 11680 |

### Action x class in front, seed 7400, all

| action | front | n | mob in front | outcomes (count) | drink up | food up | same situation: repeated / minority | same observation: repeated / minority |
|---|---|---|---|---|---|---|---|---|
| noop | out_of_bounds | 14 | 0 | nothing (14) | 0 | 0 | 0 / 0 | 0 / 0 |
| noop | grass | 2923 | 153 | nothing (2923) | 0 | 0 | 2610 / 0 | 165 / 0 |
| noop | water | 410 | 0 | nothing (410) | 0 | 0 | 368 / 0 | 34 / 0 |
| noop | stone | 495 | 0 | nothing (495) | 0 | 0 | 407 / 0 | 24 / 0 |
| noop | tree | 246 | 0 | nothing (246) | 0 | 0 | 203 / 0 | 16 / 0 |
| noop | path | 221 | 11 | nothing (221) | 0 | 0 | 68 / 0 | 2 / 0 |
| noop | coal | 20 | 0 | nothing (20) | 0 | 0 | 12 / 0 | 2 / 0 |
| noop | iron | 26 | 0 | nothing (26) | 0 | 0 | 11 / 0 | 0 / 0 |
| noop | diamond | 2 | 0 | nothing (2) | 0 | 0 | 0 / 0 | 0 / 0 |
| noop | table | 199 | 0 | nothing (199) | 0 | 0 | 149 / 0 | 10 / 0 |
| noop | furnace | 84 | 0 | nothing (84) | 0 | 0 | 26 / 0 | 4 / 0 |
| noop | sand | 361 | 20 | nothing (361) | 0 | 0 | 278 / 0 | 2 / 0 |
| noop | lava | 2 | 0 | nothing (2) | 0 | 0 | 0 / 0 | 0 / 0 |
| noop | plant | 243 | 0 | nothing (243) | 0 | 0 | 211 / 0 | 13 / 0 |
| left | out_of_bounds | 343 | 0 | nothing (343) | 0 | 0 | 220 / 0 | 9 / 0 |
| left | grass | 82380 | 2940 | nothing (82380) | 0 | 0 | 80370 / 0 | 863 / 0 |
| left | water | 4487 | 0 | nothing (4487) | 0 | 0 | 4232 / 0 | 677 / 0 |
| left | stone | 5765 | 0 | nothing (5765) | 0 | 0 | 5074 / 0 | 594 / 0 |
| left | tree | 7110 | 0 | nothing (7110) | 0 | 0 | 6492 / 0 | 1285 / 0 |
| left | path | 2824 | 117 | nothing (2824) | 0 | 0 | 1717 / 0 | 24 / 0 |
| left | coal | 297 | 0 | nothing (297) | 0 | 0 | 229 / 0 | 50 / 0 |
| left | iron | 482 | 0 | nothing (482) | 0 | 0 | 378 / 0 | 111 / 0 |
| left | diamond | 45 | 0 | nothing (45) | 0 | 0 | 28 / 0 | 11 / 0 |
| left | table | 4534 | 0 | nothing (4534) | 0 | 0 | 4182 / 0 | 531 / 0 |
| left | furnace | 1607 | 0 | nothing (1607) | 0 | 0 | 1233 / 0 | 112 / 0 |
| left | sand | 9975 | 387 | nothing (9975) | 0 | 0 | 9261 / 0 | 86 / 0 |
| left | lava | 13 | 0 | nothing (13) | 0 | 0 | 2 / 0 | 0 / 0 |
| left | plant | 3874 | 0 | nothing (3874) | 0 | 0 | 3611 / 0 | 327 / 0 |
| left | ripe_plant | 7 | 0 | nothing (7) | 0 | 0 | 6 / 0 | 5 / 0 |
| right | out_of_bounds | 169 | 0 | nothing (169) | 0 | 0 | 74 / 0 | 4 / 0 |
| right | grass | 44482 | 2055 | nothing (44482) | 0 | 0 | 42786 / 0 | 687 / 0 |
| right | water | 5479 | 0 | nothing (5479) | 0 | 0 | 5202 / 0 | 520 / 0 |
| right | stone | 6966 | 0 | nothing (6966) | 0 | 0 | 6294 / 0 | 920 / 0 |
| right | tree | 4174 | 0 | nothing (4174) | 0 | 0 | 3652 / 0 | 552 / 0 |
| right | path | 2032 | 123 | nothing (2032) | 0 | 0 | 1273 / 0 | 45 / 0 |
| right | coal | 317 | 0 | nothing (317) | 0 | 0 | 260 / 0 | 48 / 0 |
| right | iron | 396 | 0 | nothing (396) | 0 | 0 | 290 / 0 | 43 / 0 |
| right | diamond | 27 | 0 | nothing (27) | 0 | 0 | 13 / 0 | 2 / 0 |
| right | table | 3836 | 0 | nothing (3836) | 0 | 0 | 3483 / 0 | 233 / 0 |
| right | furnace | 2526 | 0 | nothing (2526) | 0 | 0 | 2042 / 0 | 234 / 0 |
| right | sand | 5845 | 370 | nothing (5845) | 0 | 0 | 5245 / 0 | 122 / 0 |
| right | lava | 21 | 0 | nothing (21) | 0 | 0 | 7 / 0 | 0 / 0 |
| right | plant | 1698 | 0 | nothing (1698) | 0 | 0 | 1535 / 0 | 119 / 0 |
| up | out_of_bounds | 249 | 0 | nothing (249) | 0 | 0 | 196 / 0 | 54 / 0 |
| up | grass | 90039 | 3078 | nothing (90039) | 0 | 0 | 88189 / 0 | 1214 / 0 |
| up | water | 5445 | 0 | nothing (5445) | 0 | 0 | 5159 / 0 | 761 / 0 |
| up | stone | 7065 | 0 | nothing (7065) | 0 | 0 | 6351 / 0 | 1215 / 0 |
| up | tree | 6842 | 0 | nothing (6842) | 0 | 0 | 6187 / 0 | 1082 / 0 |
| up | path | 5294 | 161 | nothing (5294) | 0 | 0 | 3817 / 0 | 83 / 0 |
| up | coal | 504 | 0 | nothing (504) | 0 | 0 | 443 / 0 | 143 / 0 |
| up | iron | 730 | 0 | nothing (730) | 0 | 0 | 627 / 0 | 205 / 0 |
| up | diamond | 166 | 0 | nothing (166) | 0 | 0 | 153 / 0 | 72 / 0 |
| up | table | 5780 | 0 | nothing (5780) | 0 | 0 | 5336 / 0 | 609 / 0 |
| up | furnace | 1763 | 0 | nothing (1763) | 0 | 0 | 1481 / 0 | 272 / 0 |
| up | sand | 11958 | 382 | nothing (11958) | 0 | 0 | 11282 / 0 | 172 / 0 |
| up | lava | 16 | 0 | nothing (16) | 0 | 0 | 4 / 0 | 2 / 0 |
| up | plant | 5545 | 0 | nothing (5545) | 0 | 0 | 5252 / 0 | 379 / 0 |
| down | out_of_bounds | 257 | 0 | nothing (257) | 0 | 0 | 169 / 0 | 16 / 0 |
| down | grass | 56366 | 2774 | nothing (56366) | 0 | 0 | 54530 / 0 | 1030 / 0 |
| down | water | 6145 | 0 | nothing (6145) | 0 | 0 | 5840 / 0 | 663 / 0 |
| down | stone | 8794 | 0 | nothing (8794) | 0 | 0 | 7866 / 0 | 893 / 0 |
| down | tree | 4972 | 0 | nothing (4972) | 0 | 0 | 4390 / 0 | 546 / 0 |
| down | path | 4618 | 218 | nothing (4618) | 0 | 0 | 3235 / 0 | 120 / 0 |
| down | coal | 491 | 0 | nothing (491) | 0 | 0 | 407 / 0 | 81 / 0 |
| down | iron | 636 | 0 | nothing (636) | 0 | 0 | 525 / 0 | 162 / 0 |
| down | diamond | 78 | 0 | nothing (78) | 0 | 0 | 59 / 0 | 20 / 0 |
| down | table | 5739 | 0 | nothing (5739) | 0 | 0 | 5166 / 0 | 303 / 0 |
| down | furnace | 2492 | 0 | nothing (2492) | 0 | 0 | 2042 / 0 | 334 / 0 |
| down | sand | 6754 | 464 | nothing (6754) | 0 | 0 | 6126 / 0 | 165 / 0 |
| down | lava | 35 | 0 | nothing (35) | 0 | 0 | 12 / 0 | 0 / 0 |
| down | plant | 2462 | 0 | nothing (2462) | 0 | 0 | 2259 / 0 | 133 / 0 |
| down | ripe_plant | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| do | out_of_bounds | 397 | 0 | nothing (397) | 0 | 0 | 335 / 0 | 113 / 0 |
| do | grass | 91054 | 5158 | nothing (82533); sapling+1 (8521) | 0 | 1260 | 89400 / 8344 | 46929 / 3182 |
| do | water | 16449 | 0 | nothing (16449) | 7333 | 0 | 16138 / 0 | 4600 / 0 |
| do | stone | 25529 | 0 | stone+1, front -> path (14857); nothing (10524); front -> path (148) | 0 | 0 | 23541 / 0 | 6309 / 0 |
| do | tree | 39687 | 0 | wood+1, front -> grass (39682); front -> grass (5) | 0 | 0 | 37773 / 0 | 8 / 0 |
| do | path | 5796 | 489 | nothing (5796) | 0 | 41 | 5087 / 0 | 2143 / 0 |
| do | coal | 1479 | 0 | nothing (869); coal+1, front -> path (610) | 0 | 0 | 1103 / 0 | 387 / 0 |
| do | iron | 1087 | 0 | nothing (1065); iron+1, front -> path (22) | 0 | 0 | 981 / 0 | 426 / 0 |
| do | diamond | 148 | 0 | nothing (148) | 0 | 0 | 129 / 0 | 85 / 0 |
| do | table | 4164 | 0 | nothing (4161); front -> path (3) | 0 | 0 | 3950 / 3 | 1830 / 0 |
| do | furnace | 2853 | 0 | nothing (2843); front -> path (10) | 0 | 0 | 2633 / 6 | 1109 / 0 |
| do | sand | 7432 | 765 | nothing (7432) | 0 | 111 | 7021 / 0 | 3068 / 0 |
| do | lava | 81 | 0 | nothing (81) | 0 | 0 | 62 / 0 | 22 / 0 |
| do | plant | 5213 | 0 | nothing (5213) | 0 | 0 | 5107 / 0 | 2468 / 0 |
| sleep | out_of_bounds | 9 | 0 | nothing (9) | 0 | 0 | 0 / 0 | 0 / 0 |
| sleep | grass | 20055 | 554 | nothing (20055) | 0 | 0 | 19781 / 0 | 4495 / 0 |
| sleep | water | 3131 | 0 | nothing (3131) | 0 | 0 | 3077 / 0 | 982 / 0 |
| sleep | stone | 1825 | 0 | nothing (1825) | 0 | 0 | 1734 / 0 | 333 / 0 |
| sleep | tree | 1485 | 0 | nothing (1485) | 0 | 0 | 1408 / 0 | 239 / 0 |
| sleep | path | 378 | 7 | nothing (378) | 0 | 0 | 281 / 0 | 54 / 0 |
| sleep | coal | 80 | 0 | nothing (80) | 0 | 0 | 75 / 0 | 10 / 0 |
| sleep | iron | 67 | 0 | nothing (67) | 0 | 0 | 49 / 0 | 5 / 0 |
| sleep | diamond | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| sleep | table | 1028 | 0 | nothing (1027); front -> path (1) | 0 | 0 | 994 / 1 | 184 / 0 |
| sleep | furnace | 106 | 0 | nothing (106) | 0 | 0 | 61 / 0 | 10 / 0 |
| sleep | sand | 1669 | 47 | nothing (1669) | 0 | 0 | 1578 / 0 | 356 / 0 |
| sleep | lava | 11 | 0 | nothing (11) | 0 | 0 | 8 / 0 | 0 / 0 |
| sleep | plant | 1155 | 0 | nothing (1155) | 0 | 0 | 1127 / 0 | 227 / 0 |
| place_stone | out_of_bounds | 114 | 0 | nothing (114) | 0 | 0 | 87 / 0 | 23 / 0 |
| place_stone | grass | 10984 | 507 | nothing (9992); stone-1, front -> stone (992) | 0 | 0 | 9972 / 0 | 1135 / 0 |
| place_stone | water | 1830 | 0 | nothing (1727); stone-1, front -> stone (103) | 0 | 0 | 1691 / 0 | 257 / 0 |
| place_stone | stone | 2375 | 0 | nothing (2375) | 0 | 0 | 2050 / 0 | 335 / 0 |
| place_stone | tree | 722 | 0 | nothing (722) | 0 | 0 | 567 / 0 | 69 / 0 |
| place_stone | path | 6591 | 106 | stone-1, front -> stone (5314); nothing (1277) | 0 | 0 | 5569 / 0 | 1424 / 0 |
| place_stone | coal | 123 | 0 | nothing (123) | 0 | 0 | 88 / 0 | 12 / 0 |
| place_stone | iron | 207 | 0 | nothing (207) | 0 | 0 | 162 / 0 | 31 / 0 |
| place_stone | diamond | 19 | 0 | nothing (19) | 0 | 0 | 13 / 0 | 2 / 0 |
| place_stone | table | 919 | 0 | nothing (918); front -> path (1) | 0 | 0 | 784 / 1 | 108 / 0 |
| place_stone | furnace | 751 | 0 | nothing (748); front -> path (3) | 0 | 0 | 641 / 3 | 155 / 0 |
| place_stone | sand | 1875 | 89 | nothing (1661); stone-1, front -> stone (214) | 0 | 0 | 1554 / 0 | 214 / 0 |
| place_stone | lava | 20 | 0 | nothing (12); stone-1, front -> stone (8) | 0 | 0 | 8 / 0 | 0 / 0 |
| place_stone | plant | 575 | 0 | nothing (575) | 0 | 0 | 522 / 0 | 59 / 0 |
| place_stone | ripe_plant | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_table | out_of_bounds | 8 | 0 | nothing (8) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_table | grass | 21800 | 520 | nothing (11855); wood-2, front -> table (9941); wood-2, front -> path (4) | 0 | 0 | 20995 / 3 | 3252 / 0 |
| place_table | water | 1207 | 0 | nothing (1207) | 0 | 0 | 1152 / 0 | 189 / 0 |
| place_table | stone | 1597 | 0 | nothing (1597) | 0 | 0 | 1488 / 0 | 426 / 0 |
| place_table | tree | 1175 | 0 | nothing (1175) | 0 | 0 | 1068 / 0 | 253 / 0 |
| place_table | path | 459 | 10 | wood-2, front -> table (242); nothing (215); wood-2 (2) | 0 | 0 | 211 / 0 | 18 / 0 |
| place_table | coal | 69 | 0 | nothing (69) | 0 | 0 | 62 / 0 | 20 / 0 |
| place_table | iron | 59 | 0 | nothing (59) | 0 | 0 | 44 / 0 | 17 / 0 |
| place_table | diamond | 6 | 0 | nothing (6) | 0 | 0 | 4 / 0 | 2 / 0 |
| place_table | table | 856 | 0 | nothing (854); front -> path (2) | 0 | 0 | 785 / 1 | 126 / 0 |
| place_table | furnace | 89 | 0 | nothing (88); front -> path (1) | 0 | 0 | 47 / 0 | 16 / 0 |
| place_table | sand | 1014 | 49 | nothing (696); wood-2, front -> table (317); wood-2, front -> path (1) | 0 | 0 | 851 / 0 | 104 / 0 |
| place_table | lava | 7 | 0 | wood-2, front -> table (4); nothing (3) | 0 | 0 | 3 / 0 | 2 / 0 |
| place_table | plant | 1193 | 0 | nothing (1193) | 0 | 0 | 1157 / 0 | 262 / 0 |
| place_furnace | out_of_bounds | 52 | 0 | nothing (52) | 0 | 0 | 28 / 0 | 10 / 0 |
| place_furnace | grass | 6814 | 280 | nothing (6322); stone-1, front -> furnace (491); stone-1, front -> path (1) | 0 | 0 | 6159 / 0 | 703 / 0 |
| place_furnace | water | 1128 | 0 | nothing (1128) | 0 | 0 | 1019 / 0 | 100 / 0 |
| place_furnace | stone | 1837 | 0 | nothing (1837) | 0 | 0 | 1538 / 0 | 234 / 0 |
| place_furnace | tree | 490 | 0 | nothing (490) | 0 | 0 | 376 / 0 | 31 / 0 |
| place_furnace | path | 4518 | 83 | stone-1, front -> furnace (3215); nothing (1292); stone-1 (11) | 0 | 0 | 3446 / 6 | 451 / 0 |
| place_furnace | coal | 152 | 0 | nothing (152) | 0 | 0 | 114 / 0 | 22 / 0 |
| place_furnace | iron | 186 | 0 | nothing (186) | 0 | 0 | 155 / 0 | 36 / 0 |
| place_furnace | diamond | 23 | 0 | nothing (23) | 0 | 0 | 19 / 0 | 2 / 0 |
| place_furnace | table | 512 | 0 | nothing (511); front -> path (1) | 0 | 0 | 399 / 1 | 38 / 0 |
| place_furnace | furnace | 712 | 0 | nothing (709); front -> path (3) | 0 | 0 | 587 / 2 | 154 / 0 |
| place_furnace | sand | 922 | 54 | nothing (873); stone-1, front -> furnace (49) | 0 | 0 | 756 / 0 | 64 / 0 |
| place_furnace | lava | 12 | 0 | nothing (7); stone-1, front -> furnace (5) | 0 | 0 | 4 / 0 | 2 / 0 |
| place_furnace | plant | 468 | 0 | nothing (468) | 0 | 0 | 418 / 0 | 51 / 0 |
| place_plant | out_of_bounds | 25 | 0 | nothing (25) | 0 | 0 | 4 / 0 | 0 / 0 |
| place_plant | grass | 21926 | 465 | nothing (14597); sapling-1, front -> plant (7329) | 0 | 0 | 20973 / 0 | 4873 / 0 |
| place_plant | water | 1139 | 0 | nothing (1139) | 0 | 0 | 1069 / 0 | 193 / 0 |
| place_plant | stone | 1299 | 0 | nothing (1299) | 0 | 0 | 1112 / 0 | 258 / 0 |
| place_plant | tree | 1406 | 0 | nothing (1406) | 0 | 0 | 1266 / 0 | 299 / 0 |
| place_plant | path | 1054 | 21 | nothing (1054) | 0 | 0 | 683 / 0 | 188 / 0 |
| place_plant | coal | 60 | 0 | nothing (60) | 0 | 0 | 41 / 0 | 4 / 0 |
| place_plant | iron | 129 | 0 | nothing (129) | 0 | 0 | 99 / 0 | 25 / 0 |
| place_plant | diamond | 8 | 0 | nothing (8) | 0 | 0 | 5 / 0 | 2 / 0 |
| place_plant | table | 463 | 0 | nothing (462); front -> path (1) | 0 | 0 | 399 / 0 | 69 / 0 |
| place_plant | furnace | 244 | 0 | nothing (242); front -> path (2) | 0 | 0 | 166 / 0 | 41 / 0 |
| place_plant | sand | 1356 | 50 | nothing (1356) | 0 | 0 | 1183 / 0 | 288 / 0 |
| place_plant | lava | 6 | 0 | nothing (6) | 0 | 0 | 2 / 0 | 0 / 0 |
| place_plant | plant | 845 | 0 | nothing (845) | 0 | 0 | 819 / 0 | 162 / 0 |
| make_wood_pickaxe | out_of_bounds | 26 | 0 | nothing (21); wood-1, wood_pickaxe+1 (5) | 0 | 0 | 4 / 0 | 0 / 0 |
| make_wood_pickaxe | grass | 20914 | 697 | nothing (17006); wood-1, wood_pickaxe+1 (3908) | 0 | 0 | 20214 / 0 | 4391 / 0 |
| make_wood_pickaxe | water | 2046 | 0 | nothing (1983); wood-1, wood_pickaxe+1 (63) | 0 | 0 | 1957 / 0 | 370 / 0 |
| make_wood_pickaxe | stone | 2334 | 0 | nothing (2262); wood-1, wood_pickaxe+1 (72) | 0 | 0 | 2081 / 0 | 587 / 0 |
| make_wood_pickaxe | tree | 1302 | 0 | nothing (1159); wood-1, wood_pickaxe+1 (143) | 0 | 0 | 1182 / 0 | 229 / 0 |
| make_wood_pickaxe | path | 1107 | 36 | nothing (1047); wood-1, wood_pickaxe+1 (59); wood-1 (1) | 0 | 0 | 774 / 0 | 196 / 0 |
| make_wood_pickaxe | coal | 129 | 0 | nothing (119); wood-1, wood_pickaxe+1 (10) | 0 | 0 | 110 / 0 | 30 / 0 |
| make_wood_pickaxe | iron | 155 | 0 | nothing (150); wood-1, wood_pickaxe+1 (5) | 0 | 0 | 124 / 0 | 32 / 0 |
| make_wood_pickaxe | diamond | 7 | 0 | nothing (7) | 0 | 0 | 3 / 0 | 2 / 0 |
| make_wood_pickaxe | table | 4348 | 0 | nothing (2198); wood-1, wood_pickaxe+1 (2144); wood-1, wood_pickaxe+1, front -> path (5); front -> path (1) | 0 | 0 | 4037 / 3 | 724 / 0 |
| make_wood_pickaxe | furnace | 472 | 0 | nothing (448); wood-1, wood_pickaxe+1 (22); front -> path (2) | 0 | 0 | 361 / 0 | 94 / 0 |
| make_wood_pickaxe | sand | 1867 | 76 | nothing (1678); wood-1, wood_pickaxe+1 (189) | 0 | 0 | 1689 / 0 | 445 / 0 |
| make_wood_pickaxe | lava | 26 | 0 | nothing (26) | 0 | 0 | 25 / 0 | 5 / 0 |
| make_wood_pickaxe | plant | 1344 | 0 | nothing (1306); wood-1, wood_pickaxe+1 (38) | 0 | 0 | 1289 / 0 | 274 / 0 |
| make_stone_pickaxe | out_of_bounds | 43 | 0 | nothing (43) | 0 | 0 | 28 / 0 | 4 / 0 |
| make_stone_pickaxe | grass | 5563 | 248 | nothing (5412); wood-1, stone-1, stone_pickaxe+1 (151) | 0 | 0 | 4734 / 0 | 544 / 0 |
| make_stone_pickaxe | water | 929 | 0 | nothing (929) | 0 | 0 | 833 / 0 | 99 / 0 |
| make_stone_pickaxe | stone | 1141 | 0 | nothing (1135); wood-1, stone-1, stone_pickaxe+1 (6) | 0 | 0 | 895 / 0 | 120 / 0 |
| make_stone_pickaxe | tree | 349 | 0 | nothing (343); wood-1, stone-1, stone_pickaxe+1 (6) | 0 | 0 | 232 / 0 | 33 / 0 |
| make_stone_pickaxe | path | 1860 | 44 | nothing (1766); wood-1, stone-1, stone_pickaxe+1 (94) | 0 | 0 | 1221 / 0 | 296 / 0 |
| make_stone_pickaxe | coal | 65 | 0 | nothing (65) | 0 | 0 | 51 / 0 | 8 / 0 |
| make_stone_pickaxe | iron | 117 | 0 | nothing (117) | 0 | 0 | 72 / 0 | 11 / 0 |
| make_stone_pickaxe | diamond | 7 | 0 | nothing (7) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_stone_pickaxe | table | 895 | 0 | nothing (781); wood-1, stone-1, stone_pickaxe+1 (113); front -> path (1) | 0 | 0 | 640 / 1 | 131 / 0 |
| make_stone_pickaxe | furnace | 427 | 0 | nothing (420); wood-1, stone-1, stone_pickaxe+1 (5); front -> path (2) | 0 | 0 | 312 / 2 | 64 / 0 |
| make_stone_pickaxe | sand | 965 | 51 | nothing (950); wood-1, stone-1, stone_pickaxe+1 (15) | 0 | 0 | 735 / 0 | 120 / 0 |
| make_stone_pickaxe | lava | 9 | 0 | nothing (9) | 0 | 0 | 2 / 0 | 0 / 0 |
| make_stone_pickaxe | plant | 350 | 0 | nothing (349); wood-1, stone-1, stone_pickaxe+1 (1) | 0 | 0 | 300 / 0 | 19 / 0 |
| make_stone_pickaxe | ripe_plant | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_pickaxe | out_of_bounds | 11 | 0 | nothing (11) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_pickaxe | grass | 3199 | 172 | nothing (3199) | 0 | 0 | 2752 / 0 | 194 / 0 |
| make_iron_pickaxe | water | 537 | 0 | nothing (537) | 0 | 0 | 454 / 0 | 45 / 0 |
| make_iron_pickaxe | stone | 690 | 0 | nothing (690) | 0 | 0 | 537 / 0 | 56 / 0 |
| make_iron_pickaxe | tree | 340 | 0 | nothing (340) | 0 | 0 | 275 / 0 | 23 / 0 |
| make_iron_pickaxe | path | 550 | 16 | nothing (550) | 0 | 0 | 254 / 0 | 40 / 0 |
| make_iron_pickaxe | coal | 26 | 0 | nothing (26) | 0 | 0 | 15 / 0 | 0 / 0 |
| make_iron_pickaxe | iron | 53 | 0 | nothing (53) | 0 | 0 | 27 / 0 | 4 / 0 |
| make_iron_pickaxe | diamond | 4 | 0 | nothing (4) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_pickaxe | table | 224 | 0 | nothing (224) | 0 | 0 | 163 / 0 | 8 / 0 |
| make_iron_pickaxe | furnace | 144 | 0 | nothing (144) | 0 | 0 | 62 / 0 | 10 / 0 |
| make_iron_pickaxe | sand | 449 | 20 | nothing (449) | 0 | 0 | 323 / 0 | 20 / 0 |
| make_iron_pickaxe | lava | 4 | 0 | nothing (4) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_pickaxe | plant | 291 | 0 | nothing (291) | 0 | 0 | 268 / 0 | 27 / 0 |
| make_wood_sword | out_of_bounds | 26 | 0 | nothing (23); wood-1, wood_sword+1 (3) | 0 | 0 | 13 / 0 | 2 / 0 |
| make_wood_sword | grass | 12828 | 395 | nothing (10106); wood-1, wood_sword+1 (2722) | 0 | 0 | 12285 / 0 | 1946 / 0 |
| make_wood_sword | water | 1054 | 0 | nothing (1028); wood-1, wood_sword+1 (26) | 0 | 0 | 982 / 0 | 106 / 0 |
| make_wood_sword | stone | 1027 | 0 | nothing (1002); wood-1, wood_sword+1 (25) | 0 | 0 | 903 / 0 | 121 / 0 |
| make_wood_sword | tree | 655 | 0 | nothing (583); wood-1, wood_sword+1 (72) | 0 | 0 | 560 / 0 | 63 / 0 |
| make_wood_sword | path | 629 | 13 | nothing (554); wood-1, wood_sword+1 (75) | 0 | 0 | 370 / 0 | 62 / 0 |
| make_wood_sword | coal | 62 | 0 | nothing (60); wood-1, wood_sword+1 (2) | 0 | 0 | 52 / 0 | 8 / 0 |
| make_wood_sword | iron | 88 | 0 | nothing (86); wood-1, wood_sword+1 (2) | 0 | 0 | 61 / 0 | 9 / 0 |
| make_wood_sword | diamond | 2 | 0 | nothing (2) | 0 | 0 | 2 / 0 | 0 / 0 |
| make_wood_sword | table | 3214 | 0 | nothing (1620); wood-1, wood_sword+1 (1589); front -> path (4); wood-1, wood_sword+1, front -> path (1) | 0 | 0 | 2977 / 4 | 437 / 0 |
| make_wood_sword | furnace | 173 | 0 | nothing (164); wood-1, wood_sword+1 (9) | 0 | 0 | 109 / 0 | 13 / 0 |
| make_wood_sword | sand | 1247 | 57 | nothing (1125); wood-1, wood_sword+1 (122) | 0 | 0 | 1101 / 0 | 203 / 0 |
| make_wood_sword | lava | 12 | 0 | nothing (12) | 0 | 0 | 11 / 0 | 2 / 0 |
| make_wood_sword | plant | 751 | 0 | nothing (724); wood-1, wood_sword+1 (27) | 0 | 0 | 702 / 0 | 80 / 0 |
| make_stone_sword | out_of_bounds | 45 | 0 | nothing (45) | 0 | 0 | 20 / 0 | 6 / 0 |
| make_stone_sword | grass | 6589 | 347 | nothing (6481); wood-1, stone-1, stone_sword+1 (108) | 0 | 0 | 5680 / 0 | 556 / 0 |
| make_stone_sword | water | 1218 | 0 | nothing (1217); wood-1, stone-1, stone_sword+1 (1) | 0 | 0 | 1103 / 0 | 113 / 0 |
| make_stone_sword | stone | 1496 | 0 | nothing (1487); wood-1, stone-1, stone_sword+1 (9) | 0 | 0 | 1165 / 0 | 140 / 0 |
| make_stone_sword | tree | 587 | 0 | nothing (579); wood-1, stone-1, stone_sword+1 (8) | 0 | 0 | 431 / 0 | 31 / 0 |
| make_stone_sword | path | 1375 | 50 | nothing (1328); wood-1, stone-1, stone_sword+1 (47) | 0 | 0 | 808 / 0 | 149 / 0 |
| make_stone_sword | coal | 85 | 0 | nothing (84); wood-1, stone-1, stone_sword+1 (1) | 0 | 0 | 56 / 0 | 6 / 0 |
| make_stone_sword | iron | 145 | 0 | nothing (142); wood-1, stone-1, stone_sword+1 (3) | 0 | 0 | 93 / 0 | 10 / 0 |
| make_stone_sword | diamond | 19 | 0 | nothing (19) | 0 | 0 | 10 / 0 | 4 / 0 |
| make_stone_sword | table | 1476 | 0 | nothing (1317); wood-1, stone-1, stone_sword+1 (157); front -> path (2) | 0 | 0 | 1174 / 2 | 273 / 0 |
| make_stone_sword | furnace | 357 | 0 | nothing (353); wood-1, stone-1, stone_sword+1 (3); front -> path (1) | 0 | 0 | 222 / 1 | 30 / 0 |
| make_stone_sword | sand | 1029 | 75 | nothing (1024); wood-1, stone-1, stone_sword+1 (5) | 0 | 0 | 810 / 0 | 80 / 0 |
| make_stone_sword | lava | 20 | 0 | nothing (20) | 0 | 0 | 6 / 0 | 2 / 0 |
| make_stone_sword | plant | 495 | 0 | nothing (494); wood-1, stone-1, stone_sword+1 (1) | 0 | 0 | 431 / 0 | 45 / 0 |
| make_iron_sword | out_of_bounds | 18 | 0 | nothing (18) | 0 | 0 | 3 / 0 | 0 / 0 |
| make_iron_sword | grass | 3273 | 167 | nothing (3273) | 0 | 0 | 2961 / 0 | 188 / 0 |
| make_iron_sword | water | 736 | 0 | nothing (736) | 0 | 0 | 688 / 0 | 69 / 0 |
| make_iron_sword | stone | 661 | 0 | nothing (661) | 0 | 0 | 528 / 0 | 28 / 0 |
| make_iron_sword | tree | 296 | 0 | nothing (296) | 0 | 0 | 233 / 0 | 28 / 0 |
| make_iron_sword | path | 369 | 20 | nothing (369) | 0 | 0 | 141 / 0 | 18 / 0 |
| make_iron_sword | coal | 25 | 0 | nothing (25) | 0 | 0 | 20 / 0 | 2 / 0 |
| make_iron_sword | iron | 53 | 0 | nothing (53) | 0 | 0 | 30 / 0 | 5 / 0 |
| make_iron_sword | diamond | 5 | 0 | nothing (5) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_sword | table | 272 | 0 | nothing (272) | 0 | 0 | 222 / 0 | 10 / 0 |
| make_iron_sword | furnace | 92 | 0 | nothing (92) | 0 | 0 | 30 / 0 | 4 / 0 |
| make_iron_sword | sand | 411 | 28 | nothing (411) | 0 | 0 | 312 / 0 | 20 / 0 |
| make_iron_sword | lava | 14 | 0 | nothing (14) | 0 | 0 | 10 / 0 | 2 / 0 |
| make_iron_sword | plant | 325 | 0 | nothing (325) | 0 | 0 | 299 / 0 | 24 / 0 |

### Action x class in front, seed 7400, last30

| action | front | n | mob in front | outcomes (count) | drink up | food up | same situation: repeated / minority | same observation: repeated / minority |
|---|---|---|---|---|---|---|---|---|
| noop | out_of_bounds | 2 | 0 | nothing (2) | 0 | 0 | 0 / 0 | 0 / 0 |
| noop | grass | 163 | 4 | nothing (163) | 0 | 0 | 56 / 0 | 4 / 0 |
| noop | water | 4 | 0 | nothing (4) | 0 | 0 | 2 / 0 | 0 / 0 |
| noop | stone | 17 | 0 | nothing (17) | 0 | 0 | 4 / 0 | 0 / 0 |
| noop | tree | 6 | 0 | nothing (6) | 0 | 0 | 0 / 0 | 0 / 0 |
| noop | path | 42 | 2 | nothing (42) | 0 | 0 | 0 / 0 | 0 / 0 |
| noop | iron | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| noop | table | 17 | 0 | nothing (17) | 0 | 0 | 0 / 0 | 0 / 0 |
| noop | furnace | 6 | 0 | nothing (6) | 0 | 0 | 2 / 0 | 0 / 0 |
| noop | sand | 28 | 0 | nothing (28) | 0 | 0 | 6 / 0 | 0 / 0 |
| left | out_of_bounds | 74 | 0 | nothing (74) | 0 | 0 | 23 / 0 | 0 / 0 |
| left | grass | 30312 | 631 | nothing (30312) | 0 | 0 | 28868 / 0 | 309 / 0 |
| left | water | 742 | 0 | nothing (742) | 0 | 0 | 556 / 0 | 15 / 0 |
| left | stone | 1672 | 0 | nothing (1672) | 0 | 0 | 1246 / 0 | 172 / 0 |
| left | tree | 2007 | 0 | nothing (2007) | 0 | 0 | 1465 / 0 | 116 / 0 |
| left | path | 1360 | 32 | nothing (1360) | 0 | 0 | 656 / 0 | 12 / 0 |
| left | coal | 90 | 0 | nothing (90) | 0 | 0 | 66 / 0 | 12 / 0 |
| left | iron | 149 | 0 | nothing (149) | 0 | 0 | 100 / 0 | 28 / 0 |
| left | diamond | 11 | 0 | nothing (11) | 0 | 0 | 2 / 0 | 2 / 0 |
| left | table | 1249 | 0 | nothing (1249) | 0 | 0 | 973 / 0 | 140 / 0 |
| left | furnace | 437 | 0 | nothing (437) | 0 | 0 | 235 / 0 | 13 / 0 |
| left | sand | 4505 | 84 | nothing (4505) | 0 | 0 | 4003 / 0 | 54 / 0 |
| left | lava | 5 | 0 | nothing (5) | 0 | 0 | 0 / 0 | 0 / 0 |
| left | plant | 622 | 0 | nothing (622) | 0 | 0 | 462 / 0 | 13 / 0 |
| left | ripe_plant | 7 | 0 | nothing (7) | 0 | 0 | 6 / 0 | 5 / 0 |
| right | out_of_bounds | 58 | 0 | nothing (58) | 0 | 0 | 21 / 0 | 2 / 0 |
| right | grass | 21445 | 771 | nothing (21445) | 0 | 0 | 20162 / 0 | 372 / 0 |
| right | water | 1212 | 0 | nothing (1212) | 0 | 0 | 1016 / 0 | 100 / 0 |
| right | stone | 2241 | 0 | nothing (2241) | 0 | 0 | 1796 / 0 | 295 / 0 |
| right | tree | 2029 | 0 | nothing (2029) | 0 | 0 | 1616 / 0 | 192 / 0 |
| right | path | 967 | 46 | nothing (967) | 0 | 0 | 466 / 0 | 26 / 0 |
| right | coal | 147 | 0 | nothing (147) | 0 | 0 | 115 / 0 | 40 / 0 |
| right | iron | 168 | 0 | nothing (168) | 0 | 0 | 110 / 0 | 16 / 0 |
| right | diamond | 15 | 0 | nothing (15) | 0 | 0 | 5 / 0 | 2 / 0 |
| right | table | 1395 | 0 | nothing (1395) | 0 | 0 | 1133 / 0 | 113 / 0 |
| right | furnace | 1167 | 0 | nothing (1167) | 0 | 0 | 823 / 0 | 117 / 0 |
| right | sand | 2531 | 108 | nothing (2531) | 0 | 0 | 2116 / 0 | 59 / 0 |
| right | lava | 11 | 0 | nothing (11) | 0 | 0 | 0 / 0 | 0 / 0 |
| right | plant | 420 | 0 | nothing (420) | 0 | 0 | 329 / 0 | 14 / 0 |
| up | out_of_bounds | 6 | 0 | nothing (6) | 0 | 0 | 0 / 0 | 0 / 0 |
| up | grass | 34603 | 706 | nothing (34603) | 0 | 0 | 33248 / 0 | 346 / 0 |
| up | water | 1405 | 0 | nothing (1405) | 0 | 0 | 1209 / 0 | 135 / 0 |
| up | stone | 1731 | 0 | nothing (1731) | 0 | 0 | 1273 / 0 | 111 / 0 |
| up | tree | 2027 | 0 | nothing (2027) | 0 | 0 | 1533 / 0 | 167 / 0 |
| up | path | 2827 | 52 | nothing (2827) | 0 | 0 | 1825 / 0 | 52 / 0 |
| up | coal | 162 | 0 | nothing (162) | 0 | 0 | 136 / 0 | 38 / 0 |
| up | iron | 302 | 0 | nothing (302) | 0 | 0 | 244 / 0 | 136 / 0 |
| up | diamond | 84 | 0 | nothing (84) | 0 | 0 | 76 / 0 | 50 / 0 |
| up | table | 1350 | 0 | nothing (1350) | 0 | 0 | 1047 / 0 | 33 / 0 |
| up | furnace | 515 | 0 | nothing (515) | 0 | 0 | 358 / 0 | 82 / 0 |
| up | sand | 4804 | 108 | nothing (4804) | 0 | 0 | 4319 / 0 | 107 / 0 |
| up | lava | 11 | 0 | nothing (11) | 0 | 0 | 2 / 0 | 2 / 0 |
| up | plant | 1284 | 0 | nothing (1284) | 0 | 0 | 1080 / 0 | 53 / 0 |
| down | out_of_bounds | 56 | 0 | nothing (56) | 0 | 0 | 34 / 0 | 9 / 0 |
| down | grass | 27693 | 937 | nothing (27693) | 0 | 0 | 26305 / 0 | 454 / 0 |
| down | water | 1566 | 0 | nothing (1566) | 0 | 0 | 1350 / 0 | 151 / 0 |
| down | stone | 3633 | 0 | nothing (3633) | 0 | 0 | 2985 / 0 | 468 / 0 |
| down | tree | 1971 | 0 | nothing (1971) | 0 | 0 | 1482 / 0 | 120 / 0 |
| down | path | 2977 | 94 | nothing (2977) | 0 | 0 | 1886 / 0 | 99 / 0 |
| down | coal | 275 | 0 | nothing (275) | 0 | 0 | 221 / 0 | 62 / 0 |
| down | iron | 265 | 0 | nothing (265) | 0 | 0 | 199 / 0 | 87 / 0 |
| down | diamond | 55 | 0 | nothing (55) | 0 | 0 | 45 / 0 | 20 / 0 |
| down | table | 2262 | 0 | nothing (2262) | 0 | 0 | 1802 / 0 | 35 / 0 |
| down | furnace | 1253 | 0 | nothing (1253) | 0 | 0 | 907 / 0 | 212 / 0 |
| down | sand | 3318 | 134 | nothing (3318) | 0 | 0 | 2864 / 0 | 78 / 0 |
| down | lava | 16 | 0 | nothing (16) | 0 | 0 | 4 / 0 | 0 / 0 |
| down | plant | 562 | 0 | nothing (562) | 0 | 0 | 424 / 0 | 25 / 0 |
| down | ripe_plant | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| do | out_of_bounds | 93 | 0 | nothing (93) | 0 | 0 | 73 / 0 | 31 / 0 |
| do | grass | 24078 | 2693 | nothing (21901); sapling+1 (2177) | 0 | 899 | 22864 / 2050 | 12581 / 895 |
| do | water | 3273 | 0 | nothing (3273) | 2353 | 0 | 3038 / 0 | 383 / 0 |
| do | stone | 10848 | 0 | stone+1, front -> path (7838); nothing (2887); front -> path (123) | 0 | 0 | 9286 / 0 | 2329 / 0 |
| do | tree | 14745 | 0 | wood+1, front -> grass (14743); front -> grass (2) | 0 | 0 | 13187 / 0 | 0 / 0 |
| do | path | 2659 | 300 | nothing (2659) | 0 | 31 | 2242 / 0 | 1167 / 0 |
| do | coal | 864 | 0 | nothing (487); coal+1, front -> path (377) | 0 | 0 | 587 / 0 | 251 / 0 |
| do | iron | 403 | 0 | nothing (386); iron+1, front -> path (17) | 0 | 0 | 347 / 0 | 191 / 0 |
| do | diamond | 81 | 0 | nothing (81) | 0 | 0 | 71 / 0 | 58 / 0 |
| do | table | 953 | 0 | nothing (952); front -> path (1) | 0 | 0 | 834 / 1 | 488 / 0 |
| do | furnace | 621 | 0 | nothing (618); front -> path (3) | 0 | 0 | 488 / 1 | 229 / 0 |
| do | sand | 2133 | 321 | nothing (2133) | 0 | 78 | 1854 / 0 | 985 / 0 |
| do | lava | 35 | 0 | nothing (35) | 0 | 0 | 27 / 0 | 10 / 0 |
| do | plant | 351 | 0 | nothing (351) | 0 | 0 | 303 / 0 | 146 / 0 |
| sleep | grass | 2532 | 35 | nothing (2532) | 0 | 0 | 2435 / 0 | 657 / 0 |
| sleep | water | 150 | 0 | nothing (150) | 0 | 0 | 125 / 0 | 48 / 0 |
| sleep | stone | 292 | 0 | nothing (292) | 0 | 0 | 272 / 0 | 74 / 0 |
| sleep | tree | 44 | 0 | nothing (44) | 0 | 0 | 30 / 0 | 2 / 0 |
| sleep | path | 67 | 0 | nothing (67) | 0 | 0 | 34 / 0 | 10 / 0 |
| sleep | coal | 21 | 0 | nothing (21) | 0 | 0 | 18 / 0 | 2 / 0 |
| sleep | diamond | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| sleep | table | 67 | 0 | nothing (67) | 0 | 0 | 52 / 0 | 12 / 0 |
| sleep | furnace | 8 | 0 | nothing (8) | 0 | 0 | 2 / 0 | 0 / 0 |
| sleep | sand | 237 | 4 | nothing (237) | 0 | 0 | 204 / 0 | 75 / 0 |
| sleep | plant | 28 | 0 | nothing (28) | 0 | 0 | 23 / 0 | 5 / 0 |
| place_stone | out_of_bounds | 9 | 0 | nothing (9) | 0 | 0 | 5 / 0 | 0 / 0 |
| place_stone | grass | 2506 | 68 | nothing (2027); stone-1, front -> stone (479) | 0 | 0 | 1861 / 0 | 250 / 0 |
| place_stone | water | 120 | 0 | nothing (97); stone-1, front -> stone (23) | 0 | 0 | 64 / 0 | 18 / 0 |
| place_stone | stone | 415 | 0 | nothing (415) | 0 | 0 | 270 / 0 | 61 / 0 |
| place_stone | tree | 99 | 0 | nothing (99) | 0 | 0 | 32 / 0 | 4 / 0 |
| place_stone | path | 2989 | 26 | stone-1, front -> stone (2645); nothing (344) | 0 | 0 | 2267 / 0 | 584 / 0 |
| place_stone | coal | 23 | 0 | nothing (23) | 0 | 0 | 11 / 0 | 0 / 0 |
| place_stone | iron | 38 | 0 | nothing (38) | 0 | 0 | 15 / 0 | 7 / 0 |
| place_stone | diamond | 4 | 0 | nothing (4) | 0 | 0 | 3 / 0 | 0 / 0 |
| place_stone | table | 236 | 0 | nothing (236) | 0 | 0 | 148 / 0 | 39 / 0 |
| place_stone | furnace | 76 | 0 | nothing (76) | 0 | 0 | 40 / 0 | 10 / 0 |
| place_stone | sand | 419 | 15 | nothing (322); stone-1, front -> stone (97) | 0 | 0 | 259 / 0 | 50 / 0 |
| place_stone | lava | 4 | 0 | stone-1, front -> stone (3); nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_stone | plant | 23 | 0 | nothing (23) | 0 | 0 | 13 / 0 | 0 / 0 |
| place_stone | ripe_plant | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_table | out_of_bounds | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_table | grass | 4154 | 33 | wood-2, front -> table (3476); nothing (676); wood-2, front -> path (2) | 0 | 0 | 3585 / 1 | 254 / 0 |
| place_table | water | 48 | 0 | nothing (48) | 0 | 0 | 27 / 0 | 4 / 0 |
| place_table | stone | 165 | 0 | nothing (165) | 0 | 0 | 121 / 0 | 35 / 0 |
| place_table | tree | 111 | 0 | nothing (111) | 0 | 0 | 62 / 0 | 23 / 0 |
| place_table | path | 186 | 2 | wood-2, front -> table (144); nothing (42) | 0 | 0 | 33 / 0 | 4 / 0 |
| place_table | coal | 13 | 0 | nothing (13) | 0 | 0 | 10 / 0 | 6 / 0 |
| place_table | iron | 6 | 0 | nothing (6) | 0 | 0 | 3 / 0 | 0 / 0 |
| place_table | table | 64 | 0 | nothing (63); front -> path (1) | 0 | 0 | 18 / 0 | 0 / 0 |
| place_table | furnace | 24 | 0 | nothing (24) | 0 | 0 | 6 / 0 | 2 / 0 |
| place_table | sand | 162 | 2 | wood-2, front -> table (126); nothing (36) | 0 | 0 | 90 / 0 | 5 / 0 |
| place_table | lava | 2 | 0 | wood-2, front -> table (2) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_table | plant | 3 | 0 | nothing (3) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_furnace | out_of_bounds | 3 | 0 | nothing (3) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_furnace | grass | 1456 | 35 | nothing (1255); stone-1, front -> furnace (200); stone-1, front -> path (1) | 0 | 0 | 1107 / 0 | 186 / 0 |
| place_furnace | water | 55 | 0 | nothing (55) | 0 | 0 | 11 / 0 | 4 / 0 |
| place_furnace | stone | 302 | 0 | nothing (302) | 0 | 0 | 191 / 0 | 65 / 0 |
| place_furnace | tree | 59 | 0 | nothing (59) | 0 | 0 | 20 / 0 | 7 / 0 |
| place_furnace | path | 2018 | 27 | stone-1, front -> furnace (1617); nothing (392); stone-1 (9) | 0 | 0 | 1350 / 5 | 161 / 0 |
| place_furnace | coal | 47 | 0 | nothing (47) | 0 | 0 | 35 / 0 | 8 / 0 |
| place_furnace | iron | 27 | 0 | nothing (27) | 0 | 0 | 14 / 0 | 8 / 0 |
| place_furnace | diamond | 3 | 0 | nothing (3) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_furnace | table | 82 | 0 | nothing (82) | 0 | 0 | 30 / 0 | 4 / 0 |
| place_furnace | furnace | 73 | 0 | nothing (73) | 0 | 0 | 31 / 0 | 13 / 0 |
| place_furnace | sand | 130 | 5 | nothing (110); stone-1, front -> furnace (20) | 0 | 0 | 69 / 0 | 17 / 0 |
| place_furnace | lava | 2 | 0 | stone-1, front -> furnace (2) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_furnace | plant | 7 | 0 | nothing (7) | 0 | 0 | 2 / 0 | 0 / 0 |
| place_plant | out_of_bounds | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_plant | grass | 3209 | 54 | sapling-1, front -> plant (2009); nothing (1200) | 0 | 0 | 2627 / 0 | 334 / 0 |
| place_plant | water | 24 | 0 | nothing (24) | 0 | 0 | 4 / 0 | 0 / 0 |
| place_plant | stone | 162 | 0 | nothing (162) | 0 | 0 | 88 / 0 | 29 / 0 |
| place_plant | tree | 206 | 0 | nothing (206) | 0 | 0 | 135 / 0 | 67 / 0 |
| place_plant | path | 366 | 4 | nothing (366) | 0 | 0 | 194 / 0 | 72 / 0 |
| place_plant | coal | 5 | 0 | nothing (5) | 0 | 0 | 2 / 0 | 0 / 0 |
| place_plant | iron | 27 | 0 | nothing (27) | 0 | 0 | 20 / 0 | 8 / 0 |
| place_plant | diamond | 5 | 0 | nothing (5) | 0 | 0 | 3 / 0 | 2 / 0 |
| place_plant | table | 35 | 0 | nothing (35) | 0 | 0 | 15 / 0 | 6 / 0 |
| place_plant | furnace | 44 | 0 | nothing (44) | 0 | 0 | 22 / 0 | 9 / 0 |
| place_plant | sand | 267 | 14 | nothing (267) | 0 | 0 | 185 / 0 | 86 / 0 |
| place_plant | lava | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_plant | plant | 6 | 0 | nothing (6) | 0 | 0 | 3 / 0 | 2 / 0 |
| make_wood_pickaxe | out_of_bounds | 2 | 0 | wood-1, wood_pickaxe+1 (2) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_wood_pickaxe | grass | 4237 | 62 | nothing (2715); wood-1, wood_pickaxe+1 (1522) | 0 | 0 | 3899 / 0 | 1093 / 0 |
| make_wood_pickaxe | water | 96 | 0 | nothing (81); wood-1, wood_pickaxe+1 (15) | 0 | 0 | 60 / 0 | 10 / 0 |
| make_wood_pickaxe | stone | 512 | 0 | nothing (474); wood-1, wood_pickaxe+1 (38) | 0 | 0 | 413 / 0 | 230 / 0 |
| make_wood_pickaxe | tree | 87 | 0 | wood-1, wood_pickaxe+1 (45); nothing (42) | 0 | 0 | 38 / 0 | 7 / 0 |
| make_wood_pickaxe | path | 278 | 5 | nothing (257); wood-1, wood_pickaxe+1 (21) | 0 | 0 | 160 / 0 | 47 / 0 |
| make_wood_pickaxe | coal | 31 | 0 | nothing (27); wood-1, wood_pickaxe+1 (4) | 0 | 0 | 20 / 0 | 0 / 0 |
| make_wood_pickaxe | iron | 11 | 0 | nothing (9); wood-1, wood_pickaxe+1 (2) | 0 | 0 | 3 / 0 | 2 / 0 |
| make_wood_pickaxe | diamond | 2 | 0 | nothing (2) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_wood_pickaxe | table | 1205 | 0 | wood-1, wood_pickaxe+1 (790); nothing (415) | 0 | 0 | 1035 / 0 | 192 / 0 |
| make_wood_pickaxe | furnace | 54 | 0 | nothing (47); wood-1, wood_pickaxe+1 (7) | 0 | 0 | 34 / 0 | 9 / 0 |
| make_wood_pickaxe | sand | 448 | 8 | nothing (356); wood-1, wood_pickaxe+1 (92) | 0 | 0 | 370 / 0 | 130 / 0 |
| make_wood_pickaxe | plant | 93 | 0 | nothing (86); wood-1, wood_pickaxe+1 (7) | 0 | 0 | 85 / 0 | 32 / 0 |
| make_stone_pickaxe | out_of_bounds | 13 | 0 | nothing (13) | 0 | 0 | 11 / 0 | 4 / 0 |
| make_stone_pickaxe | grass | 2077 | 64 | nothing (1936); wood-1, stone-1, stone_pickaxe+1 (141) | 0 | 0 | 1484 / 0 | 312 / 0 |
| make_stone_pickaxe | water | 95 | 0 | nothing (95) | 0 | 0 | 56 / 0 | 19 / 0 |
| make_stone_pickaxe | stone | 278 | 0 | nothing (273); wood-1, stone-1, stone_pickaxe+1 (5) | 0 | 0 | 168 / 0 | 50 / 0 |
| make_stone_pickaxe | tree | 73 | 0 | nothing (68); wood-1, stone-1, stone_pickaxe+1 (5) | 0 | 0 | 22 / 0 | 6 / 0 |
| make_stone_pickaxe | path | 1071 | 10 | nothing (998); wood-1, stone-1, stone_pickaxe+1 (73) | 0 | 0 | 658 / 0 | 222 / 0 |
| make_stone_pickaxe | coal | 22 | 0 | nothing (22) | 0 | 0 | 19 / 0 | 6 / 0 |
| make_stone_pickaxe | iron | 39 | 0 | nothing (39) | 0 | 0 | 20 / 0 | 9 / 0 |
| make_stone_pickaxe | diamond | 3 | 0 | nothing (3) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_stone_pickaxe | table | 534 | 0 | nothing (432); wood-1, stone-1, stone_pickaxe+1 (101); front -> path (1) | 0 | 0 | 323 / 1 | 90 / 0 |
| make_stone_pickaxe | furnace | 100 | 0 | nothing (97); wood-1, stone-1, stone_pickaxe+1 (3) | 0 | 0 | 62 / 0 | 22 / 0 |
| make_stone_pickaxe | sand | 301 | 4 | nothing (288); wood-1, stone-1, stone_pickaxe+1 (13) | 0 | 0 | 162 / 0 | 57 / 0 |
| make_stone_pickaxe | lava | 7 | 0 | nothing (7) | 0 | 0 | 2 / 0 | 0 / 0 |
| make_stone_pickaxe | plant | 25 | 0 | nothing (25) | 0 | 0 | 6 / 0 | 0 / 0 |
| make_stone_pickaxe | ripe_plant | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_pickaxe | grass | 380 | 11 | nothing (380) | 0 | 0 | 140 / 0 | 8 / 0 |
| make_iron_pickaxe | water | 49 | 0 | nothing (49) | 0 | 0 | 23 / 0 | 2 / 0 |
| make_iron_pickaxe | stone | 103 | 0 | nothing (103) | 0 | 0 | 45 / 0 | 2 / 0 |
| make_iron_pickaxe | tree | 25 | 0 | nothing (25) | 0 | 0 | 4 / 0 | 2 / 0 |
| make_iron_pickaxe | path | 191 | 4 | nothing (191) | 0 | 0 | 61 / 0 | 12 / 0 |
| make_iron_pickaxe | coal | 5 | 0 | nothing (5) | 0 | 0 | 2 / 0 | 0 / 0 |
| make_iron_pickaxe | iron | 15 | 0 | nothing (15) | 0 | 0 | 7 / 0 | 0 / 0 |
| make_iron_pickaxe | table | 24 | 0 | nothing (24) | 0 | 0 | 7 / 0 | 0 / 0 |
| make_iron_pickaxe | furnace | 34 | 0 | nothing (34) | 0 | 0 | 11 / 0 | 0 / 0 |
| make_iron_pickaxe | sand | 70 | 1 | nothing (70) | 0 | 0 | 16 / 0 | 0 / 0 |
| make_iron_pickaxe | lava | 3 | 0 | nothing (3) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_pickaxe | plant | 4 | 0 | nothing (4) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_wood_sword | grass | 2710 | 26 | nothing (1522); wood-1, wood_sword+1 (1188) | 0 | 0 | 2444 / 0 | 483 / 0 |
| make_wood_sword | water | 35 | 0 | nothing (27); wood-1, wood_sword+1 (8) | 0 | 0 | 23 / 0 | 3 / 0 |
| make_wood_sword | stone | 74 | 0 | nothing (62); wood-1, wood_sword+1 (12) | 0 | 0 | 47 / 0 | 12 / 0 |
| make_wood_sword | tree | 52 | 0 | wood-1, wood_sword+1 (28); nothing (24) | 0 | 0 | 21 / 0 | 4 / 0 |
| make_wood_sword | path | 158 | 2 | nothing (126); wood-1, wood_sword+1 (32) | 0 | 0 | 68 / 0 | 20 / 0 |
| make_wood_sword | coal | 7 | 0 | nothing (7) | 0 | 0 | 4 / 0 | 0 / 0 |
| make_wood_sword | iron | 3 | 0 | nothing (3) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_wood_sword | table | 793 | 0 | wood-1, wood_sword+1 (585); nothing (206); front -> path (1); wood-1, wood_sword+1, front -> path (1) | 0 | 0 | 650 / 1 | 78 / 0 |
| make_wood_sword | furnace | 17 | 0 | nothing (15); wood-1, wood_sword+1 (2) | 0 | 0 | 11 / 0 | 2 / 0 |
| make_wood_sword | sand | 211 | 9 | nothing (151); wood-1, wood_sword+1 (60) | 0 | 0 | 152 / 0 | 23 / 0 |
| make_wood_sword | plant | 25 | 0 | nothing (25) | 0 | 0 | 17 / 0 | 6 / 0 |
| make_stone_sword | out_of_bounds | 12 | 0 | nothing (12) | 0 | 0 | 7 / 0 | 4 / 0 |
| make_stone_sword | grass | 1614 | 52 | nothing (1526); wood-1, stone-1, stone_sword+1 (88) | 0 | 0 | 1016 / 0 | 208 / 0 |
| make_stone_sword | water | 87 | 0 | nothing (87) | 0 | 0 | 35 / 0 | 10 / 0 |
| make_stone_sword | stone | 309 | 0 | nothing (302); wood-1, stone-1, stone_sword+1 (7) | 0 | 0 | 169 / 0 | 39 / 0 |
| make_stone_sword | tree | 106 | 0 | nothing (98); wood-1, stone-1, stone_sword+1 (8) | 0 | 0 | 13 / 0 | 3 / 0 |
| make_stone_sword | path | 622 | 21 | nothing (585); wood-1, stone-1, stone_sword+1 (37) | 0 | 0 | 307 / 0 | 86 / 0 |
| make_stone_sword | coal | 25 | 0 | nothing (25) | 0 | 0 | 18 / 0 | 4 / 0 |
| make_stone_sword | iron | 46 | 0 | nothing (45); wood-1, stone-1, stone_sword+1 (1) | 0 | 0 | 25 / 0 | 4 / 0 |
| make_stone_sword | diamond | 3 | 0 | nothing (3) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_stone_sword | table | 875 | 0 | nothing (746); wood-1, stone-1, stone_sword+1 (128); front -> path (1) | 0 | 0 | 655 / 0 | 213 / 0 |
| make_stone_sword | furnace | 65 | 0 | nothing (64); wood-1, stone-1, stone_sword+1 (1) | 0 | 0 | 31 / 0 | 8 / 0 |
| make_stone_sword | sand | 232 | 11 | nothing (227); wood-1, stone-1, stone_sword+1 (5) | 0 | 0 | 111 / 0 | 26 / 0 |
| make_stone_sword | lava | 7 | 0 | nothing (7) | 0 | 0 | 2 / 0 | 2 / 0 |
| make_stone_sword | plant | 42 | 0 | nothing (41); wood-1, stone-1, stone_sword+1 (1) | 0 | 0 | 20 / 0 | 3 / 0 |
| make_iron_sword | out_of_bounds | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_sword | grass | 202 | 4 | nothing (202) | 0 | 0 | 87 / 0 | 4 / 0 |
| make_iron_sword | water | 10 | 0 | nothing (10) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_sword | stone | 41 | 0 | nothing (41) | 0 | 0 | 7 / 0 | 0 / 0 |
| make_iron_sword | tree | 19 | 0 | nothing (19) | 0 | 0 | 2 / 0 | 2 / 0 |
| make_iron_sword | path | 103 | 4 | nothing (103) | 0 | 0 | 21 / 0 | 6 / 0 |
| make_iron_sword | iron | 5 | 0 | nothing (5) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_sword | table | 20 | 0 | nothing (20) | 0 | 0 | 3 / 0 | 0 / 0 |
| make_iron_sword | furnace | 9 | 0 | nothing (9) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_sword | sand | 42 | 1 | nothing (42) | 0 | 0 | 7 / 0 | 2 / 0 |
| make_iron_sword | lava | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_sword | plant | 3 | 0 | nothing (3) | 0 | 0 | 0 / 0 | 0 / 0 |

### Action x class in front, seed 7401, all

| action | front | n | mob in front | outcomes (count) | drink up | food up | same situation: repeated / minority | same observation: repeated / minority |
|---|---|---|---|---|---|---|---|---|
| noop | out_of_bounds | 16 | 0 | nothing (16) | 0 | 0 | 2 / 0 | 0 / 0 |
| noop | grass | 3603 | 198 | nothing (3603) | 0 | 0 | 3213 / 0 | 282 / 0 |
| noop | water | 710 | 0 | nothing (710) | 0 | 0 | 629 / 0 | 66 / 0 |
| noop | stone | 621 | 0 | nothing (621) | 0 | 0 | 451 / 0 | 48 / 0 |
| noop | tree | 312 | 0 | nothing (312) | 0 | 0 | 256 / 0 | 29 / 0 |
| noop | path | 249 | 6 | nothing (249) | 0 | 0 | 76 / 0 | 6 / 0 |
| noop | coal | 31 | 0 | nothing (31) | 0 | 0 | 17 / 0 | 0 / 0 |
| noop | iron | 42 | 0 | nothing (42) | 0 | 0 | 22 / 0 | 4 / 0 |
| noop | diamond | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| noop | table | 293 | 0 | nothing (292); front -> path (1) | 0 | 0 | 202 / 0 | 16 / 0 |
| noop | furnace | 171 | 0 | nothing (171) | 0 | 0 | 76 / 0 | 15 / 0 |
| noop | sand | 443 | 26 | nothing (443) | 0 | 0 | 332 / 0 | 40 / 0 |
| noop | lava | 7 | 0 | nothing (7) | 0 | 0 | 3 / 0 | 0 / 0 |
| noop | plant | 480 | 0 | nothing (480) | 0 | 0 | 435 / 0 | 41 / 0 |
| left | out_of_bounds | 214 | 0 | nothing (214) | 0 | 0 | 122 / 0 | 20 / 0 |
| left | grass | 82783 | 2918 | nothing (82783) | 0 | 0 | 80695 / 0 | 1172 / 0 |
| left | water | 2905 | 0 | nothing (2905) | 0 | 0 | 2706 / 0 | 334 / 0 |
| left | stone | 4959 | 0 | nothing (4959) | 0 | 0 | 4343 / 0 | 652 / 0 |
| left | tree | 5202 | 0 | nothing (5202) | 0 | 0 | 4710 / 0 | 1003 / 0 |
| left | path | 3027 | 84 | nothing (3027) | 0 | 0 | 1857 / 0 | 14 / 0 |
| left | coal | 270 | 0 | nothing (270) | 0 | 0 | 211 / 0 | 57 / 0 |
| left | iron | 464 | 0 | nothing (464) | 0 | 0 | 374 / 0 | 101 / 0 |
| left | diamond | 21 | 0 | nothing (21) | 0 | 0 | 12 / 0 | 7 / 0 |
| left | table | 7582 | 0 | nothing (7582) | 0 | 0 | 7081 / 0 | 355 / 0 |
| left | furnace | 2324 | 0 | nothing (2324) | 0 | 0 | 1830 / 0 | 326 / 0 |
| left | sand | 8963 | 336 | nothing (8963) | 0 | 0 | 8313 / 0 | 91 / 0 |
| left | lava | 13 | 0 | nothing (13) | 0 | 0 | 4 / 0 | 0 / 0 |
| left | plant | 6087 | 0 | nothing (6087) | 0 | 0 | 5824 / 0 | 343 / 0 |
| right | out_of_bounds | 166 | 0 | nothing (166) | 0 | 0 | 97 / 0 | 21 / 0 |
| right | grass | 50841 | 2181 | nothing (50841) | 0 | 0 | 49189 / 0 | 1032 / 0 |
| right | water | 5952 | 0 | nothing (5952) | 0 | 0 | 5587 / 0 | 450 / 0 |
| right | stone | 6651 | 0 | nothing (6651) | 0 | 0 | 5916 / 0 | 932 / 0 |
| right | tree | 2972 | 0 | nothing (2972) | 0 | 0 | 2593 / 0 | 744 / 0 |
| right | path | 2312 | 74 | nothing (2312) | 0 | 0 | 1468 / 0 | 32 / 0 |
| right | coal | 314 | 0 | nothing (314) | 0 | 0 | 268 / 0 | 42 / 0 |
| right | iron | 418 | 0 | nothing (418) | 0 | 0 | 318 / 0 | 129 / 0 |
| right | diamond | 37 | 0 | nothing (37) | 0 | 0 | 25 / 0 | 11 / 0 |
| right | table | 4375 | 0 | nothing (4375) | 0 | 0 | 3984 / 0 | 504 / 0 |
| right | furnace | 2455 | 0 | nothing (2455) | 0 | 0 | 1971 / 0 | 215 / 0 |
| right | sand | 7298 | 537 | nothing (7298) | 0 | 0 | 6703 / 0 | 279 / 0 |
| right | lava | 10 | 0 | nothing (10) | 0 | 0 | 5 / 0 | 0 / 0 |
| right | plant | 2786 | 0 | nothing (2786) | 0 | 0 | 2573 / 0 | 245 / 0 |
| up | out_of_bounds | 204 | 0 | nothing (204) | 0 | 0 | 118 / 0 | 24 / 0 |
| up | grass | 74275 | 3931 | nothing (74275) | 0 | 0 | 72191 / 0 | 1126 / 0 |
| up | water | 6236 | 0 | nothing (6236) | 0 | 0 | 5954 / 0 | 1033 / 0 |
| up | stone | 9178 | 0 | nothing (9178) | 0 | 0 | 8264 / 0 | 858 / 0 |
| up | tree | 6037 | 0 | nothing (6037) | 0 | 0 | 5538 / 0 | 899 / 0 |
| up | path | 4025 | 123 | nothing (4025) | 0 | 0 | 2658 / 0 | 55 / 0 |
| up | coal | 467 | 0 | nothing (467) | 0 | 0 | 380 / 0 | 41 / 0 |
| up | iron | 379 | 0 | nothing (379) | 0 | 0 | 241 / 0 | 46 / 0 |
| up | diamond | 39 | 0 | nothing (39) | 0 | 0 | 23 / 0 | 5 / 0 |
| up | table | 4832 | 0 | nothing (4832) | 0 | 0 | 4423 / 0 | 637 / 0 |
| up | furnace | 2262 | 0 | nothing (2262) | 0 | 0 | 1828 / 0 | 239 / 0 |
| up | sand | 8562 | 586 | nothing (8562) | 0 | 0 | 7921 / 0 | 145 / 0 |
| up | lava | 9 | 0 | nothing (9) | 0 | 0 | 3 / 0 | 0 / 0 |
| up | plant | 2481 | 0 | nothing (2481) | 0 | 0 | 2320 / 0 | 204 / 0 |
| down | out_of_bounds | 93 | 0 | nothing (93) | 0 | 0 | 50 / 0 | 14 / 0 |
| down | grass | 78751 | 3019 | nothing (78751) | 0 | 0 | 76870 / 0 | 1094 / 0 |
| down | water | 4760 | 0 | nothing (4760) | 0 | 0 | 4485 / 0 | 732 / 0 |
| down | stone | 4135 | 0 | nothing (4135) | 0 | 0 | 3662 / 0 | 570 / 0 |
| down | tree | 4876 | 0 | nothing (4876) | 0 | 0 | 4401 / 0 | 835 / 0 |
| down | path | 1965 | 49 | nothing (1965) | 0 | 0 | 1093 / 0 | 12 / 0 |
| down | coal | 329 | 0 | nothing (329) | 0 | 0 | 286 / 0 | 82 / 0 |
| down | iron | 366 | 0 | nothing (366) | 0 | 0 | 292 / 0 | 90 / 0 |
| down | diamond | 49 | 0 | nothing (49) | 0 | 0 | 40 / 0 | 7 / 0 |
| down | table | 4676 | 0 | nothing (4676) | 0 | 0 | 4265 / 0 | 452 / 0 |
| down | furnace | 1980 | 0 | nothing (1980) | 0 | 0 | 1654 / 0 | 361 / 0 |
| down | sand | 10447 | 420 | nothing (10447) | 0 | 0 | 9766 / 0 | 150 / 0 |
| down | lava | 16 | 0 | nothing (16) | 0 | 0 | 13 / 0 | 0 / 0 |
| down | plant | 3643 | 0 | nothing (3643) | 0 | 0 | 3418 / 0 | 319 / 0 |
| do | out_of_bounds | 228 | 0 | nothing (228) | 0 | 0 | 168 / 0 | 42 / 0 |
| do | grass | 102843 | 12131 | nothing (93828); sapling+1 (9015) | 0 | 3506 | 101025 / 8884 | 62630 / 4562 |
| do | water | 16822 | 0 | nothing (16822) | 6979 | 0 | 16469 / 0 | 5079 / 0 |
| do | stone | 22963 | 0 | stone+1, front -> path (13426); nothing (9523); front -> path (14) | 0 | 0 | 21232 / 0 | 5882 / 0 |
| do | tree | 44533 | 0 | wood+1, front -> grass (44521); front -> grass (12) | 0 | 0 | 42721 / 0 | 0 / 0 |
| do | path | 3823 | 306 | nothing (3823) | 0 | 70 | 3133 / 0 | 1289 / 0 |
| do | coal | 1181 | 0 | nothing (698); coal+1, front -> path (483) | 0 | 0 | 866 / 0 | 327 / 0 |
| do | iron | 665 | 0 | nothing (639); iron+1, front -> path (26) | 0 | 0 | 561 / 0 | 241 / 0 |
| do | diamond | 50 | 0 | nothing (50) | 0 | 0 | 40 / 0 | 22 / 0 |
| do | table | 4139 | 0 | nothing (4132); front -> path (7) | 0 | 0 | 3922 / 6 | 1587 / 0 |
| do | furnace | 2875 | 0 | nothing (2871); front -> path (4) | 0 | 0 | 2658 / 3 | 1153 / 0 |
| do | sand | 6820 | 1103 | nothing (6820) | 0 | 287 | 6328 / 0 | 2445 / 0 |
| do | lava | 33 | 0 | nothing (33) | 0 | 0 | 23 / 0 | 2 / 0 |
| do | plant | 6375 | 0 | nothing (6375) | 0 | 0 | 6274 / 0 | 3630 / 0 |
| sleep | out_of_bounds | 33 | 0 | nothing (33) | 0 | 0 | 24 / 0 | 10 / 0 |
| sleep | grass | 19063 | 610 | nothing (19063) | 0 | 0 | 18772 / 0 | 5108 / 0 |
| sleep | water | 5930 | 0 | nothing (5930) | 0 | 0 | 5882 / 0 | 2092 / 0 |
| sleep | stone | 1571 | 0 | nothing (1571) | 0 | 0 | 1506 / 0 | 344 / 0 |
| sleep | tree | 1980 | 0 | nothing (1980) | 0 | 0 | 1899 / 0 | 386 / 0 |
| sleep | path | 251 | 6 | nothing (251) | 0 | 0 | 180 / 0 | 65 / 0 |
| sleep | coal | 125 | 0 | nothing (125) | 0 | 0 | 111 / 0 | 25 / 0 |
| sleep | iron | 74 | 0 | nothing (74) | 0 | 0 | 65 / 0 | 30 / 0 |
| sleep | diamond | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| sleep | table | 1293 | 0 | nothing (1290); front -> path (3) | 0 | 0 | 1261 / 2 | 290 / 0 |
| sleep | furnace | 107 | 0 | nothing (107) | 0 | 0 | 67 / 0 | 23 / 0 |
| sleep | sand | 1880 | 71 | nothing (1880) | 0 | 0 | 1793 / 0 | 451 / 0 |
| sleep | lava | 13 | 0 | nothing (13) | 0 | 0 | 11 / 0 | 0 / 0 |
| sleep | plant | 1132 | 0 | nothing (1132) | 0 | 0 | 1111 / 0 | 183 / 0 |
| place_stone | out_of_bounds | 68 | 0 | nothing (68) | 0 | 0 | 33 / 0 | 6 / 0 |
| place_stone | grass | 10566 | 509 | nothing (9308); stone-1, front -> stone (1258) | 0 | 0 | 9351 / 0 | 982 / 0 |
| place_stone | water | 1696 | 0 | nothing (1582); stone-1, front -> stone (114) | 0 | 0 | 1524 / 0 | 166 / 0 |
| place_stone | stone | 2925 | 0 | nothing (2925) | 0 | 0 | 2498 / 0 | 531 / 0 |
| place_stone | tree | 631 | 0 | nothing (631) | 0 | 0 | 451 / 0 | 30 / 0 |
| place_stone | path | 5402 | 58 | stone-1, front -> stone (4580); nothing (822) | 0 | 0 | 4578 / 0 | 1149 / 0 |
| place_stone | coal | 137 | 0 | nothing (137) | 0 | 0 | 104 / 0 | 16 / 0 |
| place_stone | iron | 224 | 0 | nothing (224) | 0 | 0 | 169 / 0 | 39 / 0 |
| place_stone | diamond | 17 | 0 | nothing (17) | 0 | 0 | 11 / 0 | 0 / 0 |
| place_stone | table | 702 | 0 | nothing (700); front -> path (2) | 0 | 0 | 553 / 1 | 77 / 0 |
| place_stone | furnace | 1266 | 0 | nothing (1264); front -> path (2) | 0 | 0 | 1095 / 2 | 285 / 0 |
| place_stone | sand | 1476 | 91 | nothing (1320); stone-1, front -> stone (156) | 0 | 0 | 1171 / 0 | 132 / 0 |
| place_stone | lava | 10 | 0 | nothing (5); stone-1, front -> stone (5) | 0 | 0 | 4 / 0 | 2 / 0 |
| place_stone | plant | 711 | 0 | nothing (711) | 0 | 0 | 640 / 0 | 48 / 0 |
| place_table | out_of_bounds | 40 | 0 | nothing (40) | 0 | 0 | 20 / 0 | 8 / 0 |
| place_table | grass | 22193 | 569 | wood-2, front -> table (11094); nothing (11092); wood-2, front -> path (7) | 0 | 0 | 21345 / 6 | 2869 / 0 |
| place_table | water | 1959 | 0 | nothing (1959) | 0 | 0 | 1917 / 0 | 353 / 0 |
| place_table | stone | 918 | 0 | nothing (918) | 0 | 0 | 830 / 0 | 202 / 0 |
| place_table | tree | 1182 | 0 | nothing (1182) | 0 | 0 | 1084 / 0 | 217 / 0 |
| place_table | path | 221 | 5 | wood-2, front -> table (130); nothing (90); wood-2 (1) | 0 | 0 | 96 / 0 | 8 / 0 |
| place_table | coal | 65 | 0 | nothing (65) | 0 | 0 | 55 / 0 | 20 / 0 |
| place_table | iron | 35 | 0 | nothing (35) | 0 | 0 | 25 / 0 | 5 / 0 |
| place_table | diamond | 3 | 0 | nothing (3) | 0 | 0 | 3 / 0 | 2 / 0 |
| place_table | table | 902 | 0 | nothing (902) | 0 | 0 | 833 / 0 | 185 / 0 |
| place_table | furnace | 118 | 0 | nothing (118) | 0 | 0 | 77 / 0 | 26 / 0 |
| place_table | sand | 1277 | 48 | nothing (972); wood-2, front -> table (304); wood-2, front -> path (1) | 0 | 0 | 1137 / 1 | 199 / 0 |
| place_table | lava | 7 | 0 | nothing (6); wood-2, front -> table (1) | 0 | 0 | 4 / 0 | 2 / 0 |
| place_table | plant | 1421 | 0 | nothing (1421) | 0 | 0 | 1380 / 0 | 330 / 0 |
| place_furnace | out_of_bounds | 33 | 0 | nothing (33) | 0 | 0 | 18 / 0 | 0 / 0 |
| place_furnace | grass | 9294 | 281 | nothing (8333); stone-1, front -> furnace (959); stone-1, front -> path (2) | 0 | 0 | 8353 / 0 | 1233 / 0 |
| place_furnace | water | 2421 | 0 | nothing (2421) | 0 | 0 | 2317 / 0 | 621 / 0 |
| place_furnace | stone | 1562 | 0 | nothing (1562) | 0 | 0 | 1288 / 0 | 246 / 0 |
| place_furnace | tree | 358 | 0 | nothing (358) | 0 | 0 | 274 / 0 | 15 / 0 |
| place_furnace | path | 3620 | 33 | stone-1, front -> furnace (2744); nothing (870); stone-1 (6) | 0 | 0 | 2643 / 5 | 301 / 0 |
| place_furnace | coal | 107 | 0 | nothing (107) | 0 | 0 | 90 / 0 | 19 / 0 |
| place_furnace | iron | 131 | 0 | nothing (131) | 0 | 0 | 96 / 0 | 33 / 0 |
| place_furnace | diamond | 11 | 0 | nothing (11) | 0 | 0 | 8 / 0 | 0 / 0 |
| place_furnace | table | 573 | 0 | nothing (570); front -> path (3) | 0 | 0 | 439 / 2 | 68 / 0 |
| place_furnace | furnace | 927 | 0 | nothing (925); front -> path (2) | 0 | 0 | 757 / 1 | 247 / 0 |
| place_furnace | sand | 1305 | 76 | nothing (1181); stone-1, front -> furnace (124) | 0 | 0 | 1056 / 0 | 163 / 0 |
| place_furnace | lava | 10 | 0 | nothing (9); stone-1, front -> furnace (1) | 0 | 0 | 7 / 0 | 3 / 0 |
| place_furnace | plant | 431 | 0 | nothing (431) | 0 | 0 | 374 / 0 | 26 / 0 |
| place_plant | out_of_bounds | 14 | 0 | nothing (14) | 0 | 0 | 4 / 0 | 3 / 0 |
| place_plant | grass | 22189 | 435 | nothing (14482); sapling-1, front -> plant (7707) | 0 | 0 | 21266 / 0 | 5896 / 0 |
| place_plant | water | 1932 | 0 | nothing (1932) | 0 | 0 | 1842 / 0 | 415 / 0 |
| place_plant | stone | 892 | 0 | nothing (892) | 0 | 0 | 701 / 0 | 142 / 0 |
| place_plant | tree | 1171 | 0 | nothing (1171) | 0 | 0 | 1051 / 0 | 248 / 0 |
| place_plant | path | 707 | 10 | nothing (707) | 0 | 0 | 392 / 0 | 101 / 0 |
| place_plant | coal | 71 | 0 | nothing (71) | 0 | 0 | 57 / 0 | 15 / 0 |
| place_plant | iron | 43 | 0 | nothing (43) | 0 | 0 | 24 / 0 | 0 / 0 |
| place_plant | diamond | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_plant | table | 553 | 0 | nothing (553) | 0 | 0 | 467 / 0 | 102 / 0 |
| place_plant | furnace | 331 | 0 | nothing (329); front -> path (2) | 0 | 0 | 210 / 0 | 32 / 0 |
| place_plant | sand | 1394 | 50 | nothing (1394) | 0 | 0 | 1220 / 0 | 299 / 0 |
| place_plant | lava | 12 | 0 | nothing (12) | 0 | 0 | 7 / 0 | 4 / 0 |
| place_plant | plant | 1724 | 0 | nothing (1724) | 0 | 0 | 1696 / 0 | 555 / 0 |
| make_wood_pickaxe | out_of_bounds | 55 | 0 | nothing (50); wood-1, wood_pickaxe+1 (5) | 0 | 0 | 33 / 0 | 12 / 0 |
| make_wood_pickaxe | grass | 13870 | 612 | nothing (10935); wood-1, wood_pickaxe+1 (2934); wood-1 (1) | 0 | 0 | 13246 / 0 | 2205 / 0 |
| make_wood_pickaxe | water | 1568 | 0 | nothing (1548); wood-1, wood_pickaxe+1 (20) | 0 | 0 | 1493 / 0 | 189 / 0 |
| make_wood_pickaxe | stone | 2001 | 0 | nothing (1858); wood-1, wood_pickaxe+1 (143) | 0 | 0 | 1757 / 0 | 487 / 0 |
| make_wood_pickaxe | tree | 1037 | 0 | nothing (921); wood-1, wood_pickaxe+1 (116) | 0 | 0 | 867 / 0 | 124 / 0 |
| make_wood_pickaxe | path | 477 | 16 | nothing (419); wood-1, wood_pickaxe+1 (58) | 0 | 0 | 286 / 0 | 65 / 0 |
| make_wood_pickaxe | coal | 111 | 0 | nothing (100); wood-1, wood_pickaxe+1 (11) | 0 | 0 | 83 / 0 | 23 / 0 |
| make_wood_pickaxe | iron | 66 | 0 | nothing (60); wood-1, wood_pickaxe+1 (6) | 0 | 0 | 40 / 0 | 13 / 0 |
| make_wood_pickaxe | diamond | 3 | 0 | nothing (2); wood-1, wood_pickaxe+1 (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_wood_pickaxe | table | 5909 | 0 | wood-1, wood_pickaxe+1 (3063); nothing (2839); wood-1, wood_pickaxe+1, front -> path (5); front -> path (2) | 0 | 0 | 5535 / 7 | 978 / 0 |
| make_wood_pickaxe | furnace | 348 | 0 | nothing (305); wood-1, wood_pickaxe+1 (43) | 0 | 0 | 231 / 0 | 64 / 0 |
| make_wood_pickaxe | sand | 1551 | 80 | nothing (1450); wood-1, wood_pickaxe+1 (101) | 0 | 0 | 1389 / 0 | 323 / 0 |
| make_wood_pickaxe | lava | 8 | 0 | nothing (8) | 0 | 0 | 6 / 0 | 2 / 0 |
| make_wood_pickaxe | plant | 1008 | 0 | nothing (952); wood-1, wood_pickaxe+1 (56) | 0 | 0 | 931 / 0 | 170 / 0 |
| make_stone_pickaxe | out_of_bounds | 44 | 0 | nothing (43); wood-1, stone-1, stone_pickaxe+1 (1) | 0 | 0 | 16 / 0 | 4 / 0 |
| make_stone_pickaxe | grass | 7021 | 321 | nothing (6795); wood-1, stone-1, stone_pickaxe+1 (226) | 0 | 0 | 6105 / 0 | 1036 / 0 |
| make_stone_pickaxe | water | 1231 | 0 | nothing (1229); wood-1, stone-1, stone_pickaxe+1 (2) | 0 | 0 | 1148 / 0 | 107 / 0 |
| make_stone_pickaxe | stone | 935 | 0 | nothing (915); wood-1, stone-1, stone_pickaxe+1 (20) | 0 | 0 | 620 / 0 | 74 / 0 |
| make_stone_pickaxe | tree | 403 | 0 | nothing (393); wood-1, stone-1, stone_pickaxe+1 (10) | 0 | 0 | 280 / 0 | 22 / 0 |
| make_stone_pickaxe | path | 1120 | 18 | nothing (949); wood-1, stone-1, stone_pickaxe+1 (171) | 0 | 0 | 608 / 0 | 173 / 0 |
| make_stone_pickaxe | coal | 48 | 0 | nothing (47); wood-1, stone-1, stone_pickaxe+1 (1) | 0 | 0 | 31 / 0 | 4 / 0 |
| make_stone_pickaxe | iron | 71 | 0 | nothing (71) | 0 | 0 | 32 / 0 | 12 / 0 |
| make_stone_pickaxe | diamond | 2 | 0 | nothing (2) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_stone_pickaxe | table | 1841 | 0 | nothing (1600); wood-1, stone-1, stone_pickaxe+1 (237); front -> path (4) | 0 | 0 | 1497 / 3 | 474 / 0 |
| make_stone_pickaxe | furnace | 376 | 0 | nothing (363); wood-1, stone-1, stone_pickaxe+1 (12); front -> path (1) | 0 | 0 | 240 / 0 | 77 / 0 |
| make_stone_pickaxe | sand | 851 | 60 | nothing (836); wood-1, stone-1, stone_pickaxe+1 (15) | 0 | 0 | 631 / 0 | 75 / 0 |
| make_stone_pickaxe | lava | 4 | 0 | nothing (4) | 0 | 0 | 2 / 0 | 0 / 0 |
| make_stone_pickaxe | plant | 485 | 0 | nothing (484); wood-1, stone-1, stone_pickaxe+1 (1) | 0 | 0 | 438 / 0 | 55 / 0 |
| make_iron_pickaxe | out_of_bounds | 9 | 0 | nothing (9) | 0 | 0 | 3 / 0 | 0 / 0 |
| make_iron_pickaxe | grass | 2123 | 116 | nothing (2123) | 0 | 0 | 1894 / 0 | 164 / 0 |
| make_iron_pickaxe | water | 732 | 0 | nothing (732) | 0 | 0 | 687 / 0 | 41 / 0 |
| make_iron_pickaxe | stone | 366 | 0 | nothing (366) | 0 | 0 | 300 / 0 | 31 / 0 |
| make_iron_pickaxe | tree | 256 | 0 | nothing (256) | 0 | 0 | 213 / 0 | 12 / 0 |
| make_iron_pickaxe | path | 94 | 7 | nothing (94) | 0 | 0 | 31 / 0 | 4 / 0 |
| make_iron_pickaxe | coal | 18 | 0 | nothing (18) | 0 | 0 | 11 / 0 | 3 / 0 |
| make_iron_pickaxe | iron | 19 | 0 | nothing (19) | 0 | 0 | 5 / 0 | 0 / 0 |
| make_iron_pickaxe | table | 124 | 0 | nothing (124) | 0 | 0 | 93 / 0 | 8 / 0 |
| make_iron_pickaxe | furnace | 73 | 0 | nothing (73) | 0 | 0 | 24 / 0 | 2 / 0 |
| make_iron_pickaxe | sand | 281 | 33 | nothing (281) | 0 | 0 | 221 / 0 | 4 / 0 |
| make_iron_pickaxe | lava | 5 | 0 | nothing (5) | 0 | 0 | 3 / 0 | 0 / 0 |
| make_iron_pickaxe | plant | 216 | 0 | nothing (216) | 0 | 0 | 201 / 0 | 7 / 0 |
| make_wood_sword | out_of_bounds | 42 | 0 | nothing (41); wood-1, wood_sword+1 (1) | 0 | 0 | 34 / 0 | 12 / 0 |
| make_wood_sword | grass | 14613 | 385 | nothing (11061); wood-1, wood_sword+1 (3552) | 0 | 0 | 14057 / 0 | 2457 / 0 |
| make_wood_sword | water | 1507 | 0 | nothing (1488); wood-1, wood_sword+1 (19) | 0 | 0 | 1465 / 0 | 235 / 0 |
| make_wood_sword | stone | 909 | 0 | nothing (864); wood-1, wood_sword+1 (45) | 0 | 0 | 783 / 0 | 123 / 0 |
| make_wood_sword | tree | 911 | 0 | nothing (818); wood-1, wood_sword+1 (93) | 0 | 0 | 796 / 0 | 81 / 0 |
| make_wood_sword | path | 240 | 4 | nothing (193); wood-1, wood_sword+1 (47) | 0 | 0 | 107 / 0 | 22 / 0 |
| make_wood_sword | coal | 83 | 0 | nothing (78); wood-1, wood_sword+1 (5) | 0 | 0 | 72 / 0 | 17 / 0 |
| make_wood_sword | iron | 39 | 0 | nothing (39) | 0 | 0 | 23 / 0 | 9 / 0 |
| make_wood_sword | diamond | 2 | 0 | nothing (2) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_wood_sword | table | 2544 | 0 | nothing (1286); wood-1, wood_sword+1 (1255); front -> path (2); wood-1, wood_sword+1, front -> path (1) | 0 | 0 | 2341 / 2 | 308 / 0 |
| make_wood_sword | furnace | 123 | 0 | nothing (115); wood-1, wood_sword+1 (8) | 0 | 0 | 78 / 0 | 23 / 0 |
| make_wood_sword | sand | 1463 | 65 | nothing (1324); wood-1, wood_sword+1 (139) | 0 | 0 | 1313 / 0 | 275 / 0 |
| make_wood_sword | lava | 4 | 0 | nothing (4) | 0 | 0 | 2 / 0 | 0 / 0 |
| make_wood_sword | plant | 772 | 0 | nothing (741); wood-1, wood_sword+1 (31) | 0 | 0 | 725 / 0 | 99 / 0 |
| make_stone_sword | out_of_bounds | 10 | 0 | nothing (10) | 0 | 0 | 4 / 0 | 0 / 0 |
| make_stone_sword | grass | 2916 | 177 | nothing (2894); wood-1, stone-1, stone_sword+1 (22) | 0 | 0 | 2461 / 0 | 224 / 0 |
| make_stone_sword | water | 453 | 0 | nothing (453) | 0 | 0 | 390 / 0 | 24 / 0 |
| make_stone_sword | stone | 497 | 0 | nothing (492); wood-1, stone-1, stone_sword+1 (5) | 0 | 0 | 317 / 0 | 31 / 0 |
| make_stone_sword | tree | 233 | 0 | nothing (231); wood-1, stone-1, stone_sword+1 (2) | 0 | 0 | 170 / 0 | 13 / 0 |
| make_stone_sword | path | 296 | 12 | nothing (285); wood-1, stone-1, stone_sword+1 (11) | 0 | 0 | 79 / 0 | 12 / 0 |
| make_stone_sword | coal | 38 | 0 | nothing (37); wood-1, stone-1, stone_sword+1 (1) | 0 | 0 | 26 / 0 | 4 / 0 |
| make_stone_sword | iron | 30 | 0 | nothing (30) | 0 | 0 | 14 / 0 | 6 / 0 |
| make_stone_sword | diamond | 5 | 0 | nothing (5) | 0 | 0 | 2 / 0 | 2 / 0 |
| make_stone_sword | table | 178 | 0 | nothing (169); wood-1, stone-1, stone_sword+1 (9) | 0 | 0 | 123 / 0 | 6 / 0 |
| make_stone_sword | furnace | 129 | 0 | nothing (127); wood-1, stone-1, stone_sword+1 (2) | 0 | 0 | 63 / 0 | 12 / 0 |
| make_stone_sword | sand | 310 | 29 | nothing (308); wood-1, stone-1, stone_sword+1 (2) | 0 | 0 | 203 / 0 | 16 / 0 |
| make_stone_sword | lava | 5 | 0 | nothing (5) | 0 | 0 | 2 / 0 | 0 / 0 |
| make_stone_sword | plant | 266 | 0 | nothing (266) | 0 | 0 | 256 / 0 | 12 / 0 |
| make_iron_sword | out_of_bounds | 10 | 0 | nothing (10) | 0 | 0 | 2 / 0 | 0 / 0 |
| make_iron_sword | grass | 3223 | 157 | nothing (3223) | 0 | 0 | 2935 / 0 | 276 / 0 |
| make_iron_sword | water | 856 | 0 | nothing (856) | 0 | 0 | 798 / 0 | 64 / 0 |
| make_iron_sword | stone | 581 | 0 | nothing (581) | 0 | 0 | 446 / 0 | 45 / 0 |
| make_iron_sword | tree | 256 | 0 | nothing (256) | 0 | 0 | 208 / 0 | 12 / 0 |
| make_iron_sword | path | 267 | 7 | nothing (267) | 0 | 0 | 127 / 0 | 17 / 0 |
| make_iron_sword | coal | 48 | 0 | nothing (48) | 0 | 0 | 35 / 0 | 2 / 0 |
| make_iron_sword | iron | 26 | 0 | nothing (26) | 0 | 0 | 7 / 0 | 0 / 0 |
| make_iron_sword | table | 191 | 0 | nothing (191) | 0 | 0 | 155 / 0 | 8 / 0 |
| make_iron_sword | furnace | 129 | 0 | nothing (129) | 0 | 0 | 59 / 0 | 12 / 0 |
| make_iron_sword | sand | 378 | 20 | nothing (378) | 0 | 0 | 299 / 0 | 18 / 0 |
| make_iron_sword | lava | 7 | 0 | nothing (7) | 0 | 0 | 5 / 0 | 0 / 0 |
| make_iron_sword | plant | 333 | 0 | nothing (333) | 0 | 0 | 316 / 0 | 18 / 0 |

### Action x class in front, seed 7401, last30

| action | front | n | mob in front | outcomes (count) | drink up | food up | same situation: repeated / minority | same observation: repeated / minority |
|---|---|---|---|---|---|---|---|---|
| noop | grass | 297 | 12 | nothing (297) | 0 | 0 | 126 / 0 | 6 / 0 |
| noop | water | 17 | 0 | nothing (17) | 0 | 0 | 2 / 0 | 0 / 0 |
| noop | stone | 60 | 0 | nothing (60) | 0 | 0 | 10 / 0 | 0 / 0 |
| noop | tree | 17 | 0 | nothing (17) | 0 | 0 | 2 / 0 | 0 / 0 |
| noop | path | 42 | 0 | nothing (42) | 0 | 0 | 4 / 0 | 2 / 0 |
| noop | coal | 5 | 0 | nothing (5) | 0 | 0 | 0 / 0 | 0 / 0 |
| noop | iron | 7 | 0 | nothing (7) | 0 | 0 | 0 / 0 | 0 / 0 |
| noop | table | 46 | 0 | nothing (45); front -> path (1) | 0 | 0 | 15 / 0 | 2 / 0 |
| noop | furnace | 17 | 0 | nothing (17) | 0 | 0 | 2 / 0 | 0 / 0 |
| noop | sand | 41 | 0 | nothing (41) | 0 | 0 | 9 / 0 | 2 / 0 |
| noop | lava | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| noop | plant | 4 | 0 | nothing (4) | 0 | 0 | 0 / 0 | 0 / 0 |
| left | out_of_bounds | 47 | 0 | nothing (47) | 0 | 0 | 16 / 0 | 5 / 0 |
| left | grass | 36947 | 983 | nothing (36947) | 0 | 0 | 35614 / 0 | 627 / 0 |
| left | water | 518 | 0 | nothing (518) | 0 | 0 | 387 / 0 | 20 / 0 |
| left | stone | 1342 | 0 | nothing (1342) | 0 | 0 | 1013 / 0 | 127 / 0 |
| left | tree | 1872 | 0 | nothing (1872) | 0 | 0 | 1507 / 0 | 145 / 0 |
| left | path | 1341 | 22 | nothing (1341) | 0 | 0 | 615 / 0 | 5 / 0 |
| left | coal | 70 | 0 | nothing (70) | 0 | 0 | 45 / 0 | 18 / 0 |
| left | iron | 213 | 0 | nothing (213) | 0 | 0 | 165 / 0 | 56 / 0 |
| left | diamond | 14 | 0 | nothing (14) | 0 | 0 | 8 / 0 | 4 / 0 |
| left | table | 2401 | 0 | nothing (2401) | 0 | 0 | 2092 / 0 | 77 / 0 |
| left | furnace | 922 | 0 | nothing (922) | 0 | 0 | 625 / 0 | 105 / 0 |
| left | sand | 4329 | 117 | nothing (4329) | 0 | 0 | 3909 / 0 | 54 / 0 |
| left | lava | 5 | 0 | nothing (5) | 0 | 0 | 0 / 0 | 0 / 0 |
| left | plant | 915 | 0 | nothing (915) | 0 | 0 | 809 / 0 | 14 / 0 |
| right | out_of_bounds | 67 | 0 | nothing (67) | 0 | 0 | 41 / 0 | 15 / 0 |
| right | grass | 27395 | 839 | nothing (27395) | 0 | 0 | 26252 / 0 | 573 / 0 |
| right | water | 1955 | 0 | nothing (1955) | 0 | 0 | 1702 / 0 | 173 / 0 |
| right | stone | 2693 | 0 | nothing (2693) | 0 | 0 | 2232 / 0 | 339 / 0 |
| right | tree | 1356 | 0 | nothing (1356) | 0 | 0 | 1042 / 0 | 184 / 0 |
| right | path | 1048 | 24 | nothing (1048) | 0 | 0 | 507 / 0 | 17 / 0 |
| right | coal | 138 | 0 | nothing (138) | 0 | 0 | 120 / 0 | 29 / 0 |
| right | iron | 188 | 0 | nothing (188) | 0 | 0 | 139 / 0 | 67 / 0 |
| right | diamond | 26 | 0 | nothing (26) | 0 | 0 | 19 / 0 | 11 / 0 |
| right | table | 1850 | 0 | nothing (1850) | 0 | 0 | 1547 / 0 | 131 / 0 |
| right | furnace | 1244 | 0 | nothing (1244) | 0 | 0 | 912 / 0 | 60 / 0 |
| right | sand | 3603 | 143 | nothing (3603) | 0 | 0 | 3186 / 0 | 118 / 0 |
| right | lava | 4 | 0 | nothing (4) | 0 | 0 | 0 / 0 | 0 / 0 |
| right | plant | 691 | 0 | nothing (691) | 0 | 0 | 601 / 0 | 45 / 0 |
| up | out_of_bounds | 47 | 0 | nothing (47) | 0 | 0 | 17 / 0 | 2 / 0 |
| up | grass | 28371 | 1768 | nothing (28371) | 0 | 0 | 26989 / 0 | 639 / 0 |
| up | water | 1287 | 0 | nothing (1287) | 0 | 0 | 1097 / 0 | 223 / 0 |
| up | stone | 4308 | 0 | nothing (4308) | 0 | 0 | 3685 / 0 | 364 / 0 |
| up | tree | 1371 | 0 | nothing (1371) | 0 | 0 | 1027 / 0 | 43 / 0 |
| up | path | 2391 | 60 | nothing (2391) | 0 | 0 | 1367 / 0 | 38 / 0 |
| up | coal | 227 | 0 | nothing (227) | 0 | 0 | 178 / 0 | 17 / 0 |
| up | iron | 201 | 0 | nothing (201) | 0 | 0 | 128 / 0 | 36 / 0 |
| up | diamond | 30 | 0 | nothing (30) | 0 | 0 | 23 / 0 | 5 / 0 |
| up | table | 1390 | 0 | nothing (1390) | 0 | 0 | 1100 / 0 | 58 / 0 |
| up | furnace | 1168 | 0 | nothing (1168) | 0 | 0 | 894 / 0 | 142 / 0 |
| up | sand | 3485 | 226 | nothing (3485) | 0 | 0 | 3037 / 0 | 88 / 0 |
| up | lava | 4 | 0 | nothing (4) | 0 | 0 | 0 / 0 | 0 / 0 |
| up | plant | 282 | 0 | nothing (282) | 0 | 0 | 216 / 0 | 15 / 0 |
| down | out_of_bounds | 26 | 0 | nothing (26) | 0 | 0 | 11 / 0 | 0 / 0 |
| down | grass | 33048 | 1083 | nothing (33048) | 0 | 0 | 31834 / 0 | 459 / 0 |
| down | water | 1181 | 0 | nothing (1181) | 0 | 0 | 982 / 0 | 161 / 0 |
| down | stone | 1030 | 0 | nothing (1030) | 0 | 0 | 770 / 0 | 115 / 0 |
| down | tree | 1522 | 0 | nothing (1522) | 0 | 0 | 1194 / 0 | 126 / 0 |
| down | path | 741 | 9 | nothing (741) | 0 | 0 | 275 / 0 | 8 / 0 |
| down | coal | 70 | 0 | nothing (70) | 0 | 0 | 47 / 0 | 14 / 0 |
| down | iron | 107 | 0 | nothing (107) | 0 | 0 | 74 / 0 | 26 / 0 |
| down | diamond | 3 | 0 | nothing (3) | 0 | 0 | 0 / 0 | 0 / 0 |
| down | table | 1813 | 0 | nothing (1813) | 0 | 0 | 1545 / 0 | 189 / 0 |
| down | furnace | 687 | 0 | nothing (687) | 0 | 0 | 513 / 0 | 116 / 0 |
| down | sand | 4332 | 138 | nothing (4332) | 0 | 0 | 3931 / 0 | 60 / 0 |
| down | lava | 5 | 0 | nothing (5) | 0 | 0 | 3 / 0 | 0 / 0 |
| down | plant | 647 | 0 | nothing (647) | 0 | 0 | 535 / 0 | 17 / 0 |
| do | out_of_bounds | 45 | 0 | nothing (45) | 0 | 0 | 30 / 0 | 10 / 0 |
| do | grass | 22218 | 5851 | nothing (20590); sapling+1 (1628) | 0 | 1904 | 21138 / 1571 | 13973 / 1029 |
| do | water | 2816 | 0 | nothing (2816) | 2161 | 0 | 2555 / 0 | 293 / 0 |
| do | stone | 10347 | 0 | stone+1, front -> path (7509); nothing (2828); front -> path (10) | 0 | 0 | 9093 / 0 | 2183 / 0 |
| do | tree | 17633 | 0 | wood+1, front -> grass (17625); front -> grass (8) | 0 | 0 | 16393 / 0 | 0 / 0 |
| do | path | 1523 | 149 | nothing (1523) | 0 | 32 | 1135 / 0 | 497 / 0 |
| do | coal | 674 | 0 | nothing (344); coal+1, front -> path (330) | 0 | 0 | 437 / 0 | 184 / 0 |
| do | iron | 306 | 0 | nothing (282); iron+1, front -> path (24) | 0 | 0 | 232 / 0 | 94 / 0 |
| do | diamond | 18 | 0 | nothing (18) | 0 | 0 | 13 / 0 | 6 / 0 |
| do | table | 739 | 0 | nothing (736); front -> path (3) | 0 | 0 | 615 / 2 | 277 / 0 |
| do | furnace | 740 | 0 | nothing (738); front -> path (2) | 0 | 0 | 642 / 1 | 307 / 0 |
| do | sand | 1232 | 500 | nothing (1232) | 0 | 148 | 978 / 0 | 317 / 0 |
| do | lava | 12 | 0 | nothing (12) | 0 | 0 | 8 / 0 | 2 / 0 |
| do | plant | 249 | 0 | nothing (249) | 0 | 0 | 217 / 0 | 142 / 0 |
| sleep | grass | 1702 | 52 | nothing (1702) | 0 | 0 | 1626 / 0 | 326 / 0 |
| sleep | water | 156 | 0 | nothing (156) | 0 | 0 | 147 / 0 | 76 / 0 |
| sleep | stone | 288 | 0 | nothing (288) | 0 | 0 | 269 / 0 | 87 / 0 |
| sleep | tree | 140 | 0 | nothing (140) | 0 | 0 | 123 / 0 | 41 / 0 |
| sleep | path | 22 | 2 | nothing (22) | 0 | 0 | 4 / 0 | 0 / 0 |
| sleep | coal | 13 | 0 | nothing (13) | 0 | 0 | 5 / 0 | 0 / 0 |
| sleep | iron | 13 | 0 | nothing (13) | 0 | 0 | 10 / 0 | 8 / 0 |
| sleep | table | 68 | 0 | nothing (67); front -> path (1) | 0 | 0 | 64 / 1 | 2 / 0 |
| sleep | furnace | 17 | 0 | nothing (17) | 0 | 0 | 8 / 0 | 4 / 0 |
| sleep | sand | 189 | 6 | nothing (189) | 0 | 0 | 167 / 0 | 52 / 0 |
| sleep | lava | 2 | 0 | nothing (2) | 0 | 0 | 2 / 0 | 0 / 0 |
| sleep | plant | 3 | 0 | nothing (3) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_stone | out_of_bounds | 12 | 0 | nothing (12) | 0 | 0 | 4 / 0 | 0 / 0 |
| place_stone | grass | 2733 | 112 | nothing (2200); stone-1, front -> stone (533) | 0 | 0 | 2053 / 0 | 216 / 0 |
| place_stone | water | 261 | 0 | nothing (205); stone-1, front -> stone (56) | 0 | 0 | 177 / 0 | 40 / 0 |
| place_stone | stone | 685 | 0 | nothing (685) | 0 | 0 | 477 / 0 | 126 / 0 |
| place_stone | tree | 102 | 0 | nothing (102) | 0 | 0 | 21 / 0 | 0 / 0 |
| place_stone | path | 2888 | 25 | stone-1, front -> stone (2552); nothing (336) | 0 | 0 | 2311 / 0 | 534 / 0 |
| place_stone | coal | 49 | 0 | nothing (49) | 0 | 0 | 36 / 0 | 6 / 0 |
| place_stone | iron | 68 | 0 | nothing (68) | 0 | 0 | 49 / 0 | 15 / 0 |
| place_stone | diamond | 4 | 0 | nothing (4) | 0 | 0 | 2 / 0 | 0 / 0 |
| place_stone | table | 85 | 0 | nothing (85) | 0 | 0 | 36 / 0 | 8 / 0 |
| place_stone | furnace | 220 | 0 | nothing (220) | 0 | 0 | 130 / 0 | 27 / 0 |
| place_stone | sand | 375 | 21 | nothing (308); stone-1, front -> stone (67) | 0 | 0 | 223 / 0 | 29 / 0 |
| place_stone | lava | 4 | 0 | stone-1, front -> stone (3); nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_stone | plant | 16 | 0 | nothing (16) | 0 | 0 | 4 / 0 | 0 / 0 |
| place_table | out_of_bounds | 2 | 0 | nothing (2) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_table | grass | 4682 | 73 | wood-2, front -> table (4214); nothing (468) | 0 | 0 | 4167 / 0 | 114 / 0 |
| place_table | water | 18 | 0 | nothing (18) | 0 | 0 | 8 / 0 | 4 / 0 |
| place_table | stone | 124 | 0 | nothing (124) | 0 | 0 | 87 / 0 | 32 / 0 |
| place_table | tree | 79 | 0 | nothing (79) | 0 | 0 | 43 / 0 | 12 / 0 |
| place_table | path | 79 | 0 | wood-2, front -> table (74); nothing (4); wood-2 (1) | 0 | 0 | 8 / 0 | 2 / 0 |
| place_table | coal | 23 | 0 | nothing (23) | 0 | 0 | 21 / 0 | 14 / 0 |
| place_table | iron | 9 | 0 | nothing (9) | 0 | 0 | 4 / 0 | 2 / 0 |
| place_table | diamond | 3 | 0 | nothing (3) | 0 | 0 | 3 / 0 | 2 / 0 |
| place_table | table | 91 | 0 | nothing (91) | 0 | 0 | 48 / 0 | 12 / 0 |
| place_table | furnace | 66 | 0 | nothing (66) | 0 | 0 | 48 / 0 | 15 / 0 |
| place_table | sand | 119 | 0 | wood-2, front -> table (109); nothing (10) | 0 | 0 | 52 / 0 | 2 / 0 |
| place_table | lava | 1 | 0 | wood-2, front -> table (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_table | plant | 20 | 0 | nothing (20) | 0 | 0 | 14 / 0 | 10 / 0 |
| place_furnace | out_of_bounds | 5 | 0 | nothing (5) | 0 | 0 | 4 / 0 | 0 / 0 |
| place_furnace | grass | 2719 | 29 | nothing (2293); stone-1, front -> furnace (425); stone-1, front -> path (1) | 0 | 0 | 2226 / 0 | 358 / 0 |
| place_furnace | water | 87 | 0 | nothing (87) | 0 | 0 | 46 / 0 | 7 / 0 |
| place_furnace | stone | 271 | 0 | nothing (271) | 0 | 0 | 185 / 0 | 36 / 0 |
| place_furnace | tree | 18 | 0 | nothing (18) | 0 | 0 | 2 / 0 | 0 / 0 |
| place_furnace | path | 2163 | 11 | stone-1, front -> furnace (1679); nothing (483); stone-1 (1) | 0 | 0 | 1542 / 1 | 206 / 0 |
| place_furnace | coal | 28 | 0 | nothing (28) | 0 | 0 | 26 / 0 | 8 / 0 |
| place_furnace | iron | 29 | 0 | nothing (29) | 0 | 0 | 20 / 0 | 11 / 0 |
| place_furnace | diamond | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_furnace | table | 133 | 0 | nothing (132); front -> path (1) | 0 | 0 | 64 / 0 | 17 / 0 |
| place_furnace | furnace | 148 | 0 | nothing (148) | 0 | 0 | 85 / 0 | 22 / 0 |
| place_furnace | sand | 355 | 14 | nothing (294); stone-1, front -> furnace (61) | 0 | 0 | 212 / 0 | 47 / 0 |
| place_furnace | lava | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_furnace | plant | 14 | 0 | nothing (14) | 0 | 0 | 5 / 0 | 0 / 0 |
| place_plant | out_of_bounds | 6 | 0 | nothing (6) | 0 | 0 | 3 / 0 | 3 / 0 |
| place_plant | grass | 3374 | 44 | nothing (1783); sapling-1, front -> plant (1591) | 0 | 0 | 2839 / 0 | 310 / 0 |
| place_plant | water | 87 | 0 | nothing (87) | 0 | 0 | 46 / 0 | 11 / 0 |
| place_plant | stone | 179 | 0 | nothing (179) | 0 | 0 | 100 / 0 | 23 / 0 |
| place_plant | tree | 139 | 0 | nothing (139) | 0 | 0 | 70 / 0 | 21 / 0 |
| place_plant | path | 219 | 3 | nothing (219) | 0 | 0 | 66 / 0 | 13 / 0 |
| place_plant | coal | 19 | 0 | nothing (19) | 0 | 0 | 12 / 0 | 4 / 0 |
| place_plant | iron | 13 | 0 | nothing (13) | 0 | 0 | 5 / 0 | 0 / 0 |
| place_plant | table | 68 | 0 | nothing (68) | 0 | 0 | 20 / 0 | 5 / 0 |
| place_plant | furnace | 83 | 0 | nothing (82); front -> path (1) | 0 | 0 | 42 / 0 | 6 / 0 |
| place_plant | sand | 244 | 7 | nothing (244) | 0 | 0 | 149 / 0 | 24 / 0 |
| place_plant | lava | 3 | 0 | nothing (3) | 0 | 0 | 0 / 0 | 0 / 0 |
| place_plant | plant | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_wood_pickaxe | out_of_bounds | 3 | 0 | nothing (3) | 0 | 0 | 2 / 0 | 0 / 0 |
| make_wood_pickaxe | grass | 2174 | 67 | wood-1, wood_pickaxe+1 (1130); nothing (1044) | 0 | 0 | 1946 / 0 | 296 / 0 |
| make_wood_pickaxe | water | 14 | 0 | nothing (12); wood-1, wood_pickaxe+1 (2) | 0 | 0 | 4 / 0 | 0 / 0 |
| make_wood_pickaxe | stone | 191 | 0 | nothing (155); wood-1, wood_pickaxe+1 (36) | 0 | 0 | 130 / 0 | 24 / 0 |
| make_wood_pickaxe | tree | 81 | 0 | nothing (55); wood-1, wood_pickaxe+1 (26) | 0 | 0 | 49 / 0 | 10 / 0 |
| make_wood_pickaxe | path | 48 | 0 | nothing (32); wood-1, wood_pickaxe+1 (16) | 0 | 0 | 10 / 0 | 2 / 0 |
| make_wood_pickaxe | coal | 26 | 0 | nothing (23); wood-1, wood_pickaxe+1 (3) | 0 | 0 | 15 / 0 | 8 / 0 |
| make_wood_pickaxe | iron | 8 | 0 | nothing (5); wood-1, wood_pickaxe+1 (3) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_wood_pickaxe | table | 1784 | 0 | wood-1, wood_pickaxe+1 (1233); nothing (548); wood-1, wood_pickaxe+1, front -> path (2); front -> path (1) | 0 | 0 | 1630 / 3 | 181 / 0 |
| make_wood_pickaxe | furnace | 23 | 0 | nothing (14); wood-1, wood_pickaxe+1 (9) | 0 | 0 | 2 / 0 | 0 / 0 |
| make_wood_pickaxe | sand | 111 | 8 | nothing (73); wood-1, wood_pickaxe+1 (38) | 0 | 0 | 66 / 0 | 17 / 0 |
| make_wood_pickaxe | lava | 6 | 0 | nothing (6) | 0 | 0 | 6 / 0 | 2 / 0 |
| make_wood_pickaxe | plant | 56 | 0 | nothing (46); wood-1, wood_pickaxe+1 (10) | 0 | 0 | 44 / 0 | 13 / 0 |
| make_stone_pickaxe | out_of_bounds | 17 | 0 | nothing (17) | 0 | 0 | 9 / 0 | 2 / 0 |
| make_stone_pickaxe | grass | 3344 | 116 | nothing (3135); wood-1, stone-1, stone_pickaxe+1 (209) | 0 | 0 | 2674 / 0 | 792 / 0 |
| make_stone_pickaxe | water | 63 | 0 | nothing (62); wood-1, stone-1, stone_pickaxe+1 (1) | 0 | 0 | 35 / 0 | 7 / 0 |
| make_stone_pickaxe | stone | 369 | 0 | nothing (355); wood-1, stone-1, stone_pickaxe+1 (14) | 0 | 0 | 184 / 0 | 46 / 0 |
| make_stone_pickaxe | tree | 87 | 0 | nothing (79); wood-1, stone-1, stone_pickaxe+1 (8) | 0 | 0 | 19 / 0 | 2 / 0 |
| make_stone_pickaxe | path | 810 | 10 | nothing (667); wood-1, stone-1, stone_pickaxe+1 (143) | 0 | 0 | 435 / 0 | 141 / 0 |
| make_stone_pickaxe | coal | 20 | 0 | nothing (20) | 0 | 0 | 10 / 0 | 2 / 0 |
| make_stone_pickaxe | iron | 42 | 0 | nothing (42) | 0 | 0 | 19 / 0 | 7 / 0 |
| make_stone_pickaxe | table | 1494 | 0 | nothing (1270); wood-1, stone-1, stone_pickaxe+1 (220); front -> path (4) | 0 | 0 | 1195 / 3 | 447 / 0 |
| make_stone_pickaxe | furnace | 203 | 0 | nothing (194); wood-1, stone-1, stone_pickaxe+1 (8); front -> path (1) | 0 | 0 | 128 / 0 | 61 / 0 |
| make_stone_pickaxe | sand | 319 | 9 | nothing (305); wood-1, stone-1, stone_pickaxe+1 (14) | 0 | 0 | 177 / 0 | 55 / 0 |
| make_stone_pickaxe | lava | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_stone_pickaxe | plant | 46 | 0 | nothing (45); wood-1, stone-1, stone_pickaxe+1 (1) | 0 | 0 | 28 / 0 | 16 / 0 |
| make_iron_pickaxe | grass | 98 | 9 | nothing (98) | 0 | 0 | 37 / 0 | 2 / 0 |
| make_iron_pickaxe | water | 11 | 0 | nothing (11) | 0 | 0 | 6 / 0 | 0 / 0 |
| make_iron_pickaxe | stone | 24 | 0 | nothing (24) | 0 | 0 | 7 / 0 | 2 / 0 |
| make_iron_pickaxe | tree | 8 | 0 | nothing (8) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_pickaxe | path | 18 | 2 | nothing (18) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_pickaxe | coal | 3 | 0 | nothing (3) | 0 | 0 | 2 / 0 | 0 / 0 |
| make_iron_pickaxe | iron | 2 | 0 | nothing (2) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_pickaxe | table | 2 | 0 | nothing (2) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_pickaxe | furnace | 12 | 0 | nothing (12) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_pickaxe | sand | 10 | 0 | nothing (10) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_wood_sword | grass | 2298 | 38 | wood-1, wood_sword+1 (1384); nothing (914) | 0 | 0 | 2029 / 0 | 215 / 0 |
| make_wood_sword | water | 18 | 0 | nothing (13); wood-1, wood_sword+1 (5) | 0 | 0 | 6 / 0 | 0 / 0 |
| make_wood_sword | stone | 92 | 0 | nothing (78); wood-1, wood_sword+1 (14) | 0 | 0 | 65 / 0 | 5 / 0 |
| make_wood_sword | tree | 48 | 0 | nothing (32); wood-1, wood_sword+1 (16) | 0 | 0 | 19 / 0 | 2 / 0 |
| make_wood_sword | path | 61 | 1 | nothing (40); wood-1, wood_sword+1 (21) | 0 | 0 | 16 / 0 | 4 / 0 |
| make_wood_sword | coal | 11 | 0 | nothing (11) | 0 | 0 | 8 / 0 | 0 / 0 |
| make_wood_sword | iron | 4 | 0 | nothing (4) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_wood_sword | diamond | 2 | 0 | nothing (2) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_wood_sword | table | 662 | 0 | wood-1, wood_sword+1 (505); nothing (157) | 0 | 0 | 555 / 0 | 37 / 0 |
| make_wood_sword | furnace | 25 | 0 | nothing (20); wood-1, wood_sword+1 (5) | 0 | 0 | 12 / 0 | 2 / 0 |
| make_wood_sword | sand | 186 | 5 | nothing (131); wood-1, wood_sword+1 (55) | 0 | 0 | 131 / 0 | 34 / 0 |
| make_wood_sword | lava | 1 | 0 | nothing (1) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_wood_sword | plant | 34 | 0 | nothing (28); wood-1, wood_sword+1 (6) | 0 | 0 | 28 / 0 | 17 / 0 |
| make_stone_sword | out_of_bounds | 7 | 0 | nothing (7) | 0 | 0 | 4 / 0 | 0 / 0 |
| make_stone_sword | grass | 812 | 71 | nothing (792); wood-1, stone-1, stone_sword+1 (20) | 0 | 0 | 421 / 0 | 41 / 0 |
| make_stone_sword | water | 88 | 0 | nothing (88) | 0 | 0 | 45 / 0 | 2 / 0 |
| make_stone_sword | stone | 252 | 0 | nothing (248); wood-1, stone-1, stone_sword+1 (4) | 0 | 0 | 100 / 0 | 6 / 0 |
| make_stone_sword | tree | 55 | 0 | nothing (53); wood-1, stone-1, stone_sword+1 (2) | 0 | 0 | 6 / 0 | 0 / 0 |
| make_stone_sword | path | 213 | 5 | nothing (204); wood-1, stone-1, stone_sword+1 (9) | 0 | 0 | 41 / 0 | 6 / 0 |
| make_stone_sword | coal | 21 | 0 | nothing (20); wood-1, stone-1, stone_sword+1 (1) | 0 | 0 | 11 / 0 | 2 / 0 |
| make_stone_sword | iron | 18 | 0 | nothing (18) | 0 | 0 | 4 / 0 | 2 / 0 |
| make_stone_sword | diamond | 4 | 0 | nothing (4) | 0 | 0 | 2 / 0 | 2 / 0 |
| make_stone_sword | table | 69 | 0 | nothing (61); wood-1, stone-1, stone_sword+1 (8) | 0 | 0 | 21 / 0 | 2 / 0 |
| make_stone_sword | furnace | 109 | 0 | nothing (108); wood-1, stone-1, stone_sword+1 (1) | 0 | 0 | 54 / 0 | 12 / 0 |
| make_stone_sword | sand | 123 | 13 | nothing (121); wood-1, stone-1, stone_sword+1 (2) | 0 | 0 | 37 / 0 | 6 / 0 |
| make_stone_sword | lava | 2 | 0 | nothing (2) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_stone_sword | plant | 3 | 0 | nothing (3) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_sword | out_of_bounds | 3 | 0 | nothing (3) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_sword | grass | 266 | 21 | nothing (266) | 0 | 0 | 133 / 0 | 7 / 0 |
| make_iron_sword | water | 50 | 0 | nothing (50) | 0 | 0 | 25 / 0 | 3 / 0 |
| make_iron_sword | stone | 56 | 0 | nothing (56) | 0 | 0 | 15 / 0 | 0 / 0 |
| make_iron_sword | tree | 11 | 0 | nothing (11) | 0 | 0 | 2 / 0 | 0 / 0 |
| make_iron_sword | path | 70 | 4 | nothing (70) | 0 | 0 | 14 / 0 | 4 / 0 |
| make_iron_sword | coal | 10 | 0 | nothing (10) | 0 | 0 | 5 / 0 | 0 / 0 |
| make_iron_sword | iron | 9 | 0 | nothing (9) | 0 | 0 | 0 / 0 | 0 / 0 |
| make_iron_sword | table | 15 | 0 | nothing (15) | 0 | 0 | 2 / 0 | 0 / 0 |
| make_iron_sword | furnace | 26 | 0 | nothing (26) | 0 | 0 | 10 / 0 | 4 / 0 |
| make_iron_sword | sand | 38 | 1 | nothing (38) | 0 | 0 | 12 / 0 | 2 / 0 |
| make_iron_sword | plant | 2 | 0 | nothing (2) | 0 | 0 | 0 / 0 | 0 / 0 |
