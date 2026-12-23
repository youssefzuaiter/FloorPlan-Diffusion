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

# Registered before the 80,000-step run (23 Dec 2026)

**Stricter acceptance rule** (`accepted` in `src/v2/sample.py`): the old small-corrections rule AND rooms fit together like in
real homes: share of room outline within 40 cm of another room, and share of the bounding box filled, each at least the 5th
percentile of real *training* floors with a similar room count (`scripts/v2_fit_limits.py`). A single limit for all sizes was
rejected because no real 2-room floor would pass it.

| All 432 validation floors, first try | Accepted (stricter) | Old rule | Fits like real |
|---|---|---|---|
| Real floors | 92.1 % | 100 % | 92.1 % |
| Pilot, sampled programs (area + room count only) | **25.7 %** | 45.8 % | 53.7 % |
| Pilot, real room lists | 25.2 % | 43.5 % | 53.0 % |

**The run:** same code, data, model and settings as the pilot, 80,000 steps instead of 20,000 (the cosine learning rate is
spread over 80,000). Only the length changes.

**Decision rule (owner, 23 Dec 2026):** `accepted_pct` at step 80,000, averaged weights, all 432 validation floors, sampled
programs, first try, 100 DDIM steps, guidance 1, seed 0. **At least 60 %: continue with this model. Below 60 %: stop it and
build the shared-wall version.** Everything else (earlier checkpoints, real room lists, retries) is reported, not decisive.
