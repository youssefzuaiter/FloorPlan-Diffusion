# v2 gate G3 and pilot (G4): results (23 Dec 2026)

Code: commit `8f10b10` (Colab T4). Results copied to `outputs/v2/pilot_8f10b10/` (not in git). Validation split only.

## G3 (memorize 100 training floors, 3,000 steps): PASSED, narrowly
Reproduction IoU **0.906** (needs >= 0.9), invalid polygons **0.23 %** (needs < 5), accepted 98 %.

## G4 pilot (4,391 floors, 20,000 steps, 27 min): NOT PASSED
200 validation floors, one attempt each.

| Measure | Real room list | Sampled from (area, rooms) only | Target (plan C2) |
|---|---|---|---|
| Accepted (small corrections only) | 38.5 % [32.0, 45.4] | 43.0 % [36.3, 49.9] | fulfilment >= 90 % |
| Rooms exact, raw | 87.5 % | 83.0 % | >= 99 % |
| Rooms exact, repaired | 98.0 % | 98.0 % | >= 99 % |
| Area error before scaling, median | 7.1 % | 6.2 % | none |
| Area within 2 % after scaling | 100 % | 100 % | >= 99 % (true by construction) |
| Overlap, median | 5.8 % | 5.4 % | <= 5 % per plan |

**Why plans fail:** overlap is the only failed rule for 96 of 123 (real) and 84 of 114 (sampled) rejected plans.
Accepted by room count (sampled): 1-5 rooms 59 %, 6-8 rooms 52 %, 9-11 rooms 40 %, 12+ rooms 14 %.

**Retries (new seeds, sampled programs):** fulfilled within 1 / 2 / 4 / 8 tries: 46.0 / 62.5 / 78.0 / 87.5 %. The 25 floors
never fulfilled all have 9 or more rooms.

**Still improving when training stopped (one attempt, 200 floors):** accepted 4.5 % (step 6,000), 23.0 % (12,000), 46.0 %
(20,000); median overlap 16.2, 8.4, 5.0 %. Final train/validation loss 0.1425 / 0.1457, so no sign of overfitting. The
learning rate also fell to 0 over the same steps, so this trend does not prove that longer training will help.
Guidance 2.0 gave 44.5 %: no clear difference.

## The acceptance rule is too weak
A random gallery (`gallery_random12.png`) shows accepted plans whose rooms float apart. The rule does not check that rooms
fit together. Medians:

| | Real floors | Pilot, all | Pilot, accepted |
|---|---|---|---|
| Room outline within 40 cm of another room | 64 % | 54 % | 51 % |
| Rooms fill the bounding box | 86 % | 75 % | 78 % |
| Floors with a detached room | 8 % | 21 % | 12 % |

Cause: the model draws each room as an independent polygon. Plan C5 decided on a complete layout with shared boundaries and
an exterior boundary; this first model does not have them.
Not measured yet: comparison with v1 on the same metric, copying of training floors, the v1 VALID rule.
