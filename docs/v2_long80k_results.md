# v2, 80,000-step run: results (23 Dec 2026)

Code `e9de381`, Colab T4, 1 h 46 min of training. Rule and limit were registered before the run (`docs/v2_pilot_results.md`).
Validation split only; the test split has not been used for v2. Checks: `scripts/v2_long80k_checks/` (run with `PYTHONPATH=.`).

## Decision: PASSED. 68.5 % accepted on the first try [95 % CI 64.0, 72.7], limit 60 %

All 432 validation floors, one attempt, request = area and room count only (sampled room lists) unless noted.

| Step | Accepted | Old rule | Fits like real | Overlap, median | Plans with a detached room |
|---|---|---|---|---|---|
| Pilot, 20,000 | 25.7 % | 45.8 % | 53.7 % | about 5 % | 19.7 % |
| 20,000 | 20.8 % | 44.2 % | 47.0 % | 5.2 % | 20.6 % |
| 40,000 | 48.1 % | 73.2 % | 62.7 % | 2.4 % | 12.7 % |
| 60,000 | 65.3 % | 83.1 % | 76.4 % | 1.5 % | 10.2 % |
| **80,000** | **68.5 %** | 81.9 % | 79.6 % | 1.3 % | 8.6 % |
| 80,000, real room lists | 70.1 % | 88.2 % | 78.5 % | 1.4 % | 10.2 % |
| Real floors | 92.1 % | 100 % | 92.1 % | 0 % | 6.3 % |

- Better than the pilot on the same floors: 196 floors gained, 11 lost (McNemar p < 0.001).
- 60,000 vs 80,000 steps: 51 gained, 37 lost, p = 0.17. No clear difference, so the gains have levelled off.
- By size (pilot -> now): 1-3 rooms 73 -> 81 %, 4-5 rooms 51 -> 86 %, 6-8 rooms 24 -> 71 %, 9-11 rooms 11 -> 60 %, 12+ rooms 0 -> 48 %.
- The 136 rejected plans fail: fit 88 (58 only that), overlap 59 (40 only that), gaps 12, room count 8, scale 3, straightening 1.

## Retries: 99.3 % of requests fulfilled within 8 tries
A new plan is drawn until one passes the rule: 68.5 / 87.5 / 93.5 / 96.3 % within 1 / 2 / 3 / 4 tries, 99.3 % within 8 (plan target
>= 90 %), 1.6 plans per request on average. The 3 unfulfilled requests all have 19 rooms.

## Copying: not found overall, a few near-copies
Validation loss was lowest at step 47,000 (0.1303) and rose to 0.1351 while training loss kept falling (0.110), so copying was checked.
Nearest training floor, 8 symmetries, share of area with the same room type in the same place (IoU):

| | Median | 5+ rooms: >= 0.9 | 5+ rooms: >= 0.8 |
|---|---|---|---|
| Real validation floors | 0.551 | 15 of 386 | 44 of 386 |
| v2, 20,000 | 0.460 | 1 | 10 |
| v2, 80,000 | 0.495 | 5 | 18 |

v2 is less similar to the training floors than real unseen floors are (the plan allows real median + 0.05). Similarity does grow slowly
with training, and 5 plans with 5+ rooms are near-copies. More steps on this data are not advised.

## Against v1, same 432 floors, measured with v1's own raster reader

| One draw | Median area error | Area within 10 % | Rooms exact | Rooms within 1 |
|---|---|---|---|---|
| v1 | 37.6 % | 17.1 % | 3.2 % | 9.7 % |
| v2, raw model output | 3.4 % | 94.9 % | 38.2 % | 60.9 % |
| v2, final plan | 0.6 % | 100 % | 98.4 % | 100 % |

v2's final area and room count are largely enforced: the count is an input and the plan is scaled to the area. The raw row shows what the
model does alone; v1's reader merges rooms that touch or overlap, which lowers its room count (counted on polygons: 92.8 % exact).

## Limits
- No walls, doors or entrance yet, so v1's VALID verdict (33.5 % for v1), access between rooms and the building-code rules cannot be measured.
- "Accepted" checks geometry only, not whether the layout is sensible to live in.
- Room lists are borrowed from similar training homes, so some requests get odd ones (for example no kitchen).
- Raw room count (92.8 %) and first-try repaired room count (98.1 %) miss the plan's 99 % target.
- The 432 floors exclude 61 of v1's 493 validation floors that the v2 data rules dropped.

# Sampling changes (23 Dec 2026), and the target for walls and doors

**Now the default in `src/v2/sample.py`, no retraining:** fresh noise at every drawing step (eta = 1), and room lists for 5+ rooms borrowed
only from training floors that have a kitchen, a bath and a bedroom. Same acceptance rule, all 432 validation floors, first try:

| | Seed 9000 | Seed 13000 | Mean |
|---|---|---|---|
| Before | 66.9 % | 68.1 % | 67.5 % [64.1, 70.8] |
| After | 81.5 % | 84.3 % | 82.9 % [80.3, 85.4] |

The two changes were picked from four tried on seed 5000 (baseline 71.8, eta 1 77.3, full room lists 73.6, guidance 2 63.4 %) and then
confirmed on the new seeds above. The final code scored 84.3 % on a further seed (21000).
**Copying after the change (5+ rooms):** highest similarity 0.796 (before 0.976), none >= 0.8 (before 18, of which 15 were plans of mostly
untyped rooms); median 0.480 (before 0.476).

## Registered before measuring finished plans with walls and doors
A plan is **finished** if it is `accepted` (unchanged rule) AND, after walls, doors and an entrance are added: every requested room still
exists, the interior area (walls excluded) is within 2 % of the request, and every room can be reached from the entrance through doors.
A separate block of only garage, storage or utility rooms may have its own outside door instead.
**Target: at least 75 % finished on the first try**, all 432 validation floors, sampled programs, seed 21000. Reported, not decisive: the
same builder on real validation floors, v1's validator, and rooms reached only through a bedroom, bath or closet (45 % of real training
homes have such a room, so this cannot be a rule).

# Finished plans: walls, doors and an entrance (23 Dec 2026)
`src/v2/build.py` (no neural network, no training). Neighbouring edges move onto one shared line, walls get a fixed thickness (0.12 m
inside, 0.25 m outside) and only the rooms are scaled to the requested area. Doors (0.80 m) follow which rooms real training homes connect
(`src/v2/door_stats.json`, 4,391 floors) and form a tree from the entrance. Scored with `scripts/v2_finish_eval.py`.

**Registered target (>= 75 % finished, first try, seed 21000): met, 78.5 % [74.4, 82.1].**

| All 432 validation floors, first try | Accepted (shape) | Finished |
|---|---|---|
| Seed 21000 (registered) | 84.3 % | **78.5 %** |
| Seed 33000 | 81.7 % | 76.9 % |
| Seed 45000 | 80.1 % | 76.9 % |
| Mean of the three | 82.0 % | **77.4 % [74.9, 79.8]** |
| Real validation floors, same builder | 92.1 % | 86.6 % |

Within 2 tries 93.1 %, within 3 tries 96.5 %. By rooms (v2 / real): 1-3: 95 / 100 %, 4-5: 87 / 91, 6-8: 82 / 86, 9-11: 75 / 85, 12+: 49 / 80.

**Correction made after the first measurement.** The first version scored 78.2 / 76.9 / 76.9 %. A failing test then exposed two bugs: doors
placed on a part of a room that vanishes inside the walls (3 plans passed although not connected) and a slanted wall (1 plan). Both are fixed;
the table is the fixed builder. All 10,303 doors now touch both their rooms and cut into none.
**Independent check:** v1's validator (pixels) finds the same room count on every finished plan of seed 21000 and calls 323 of 338 VALID in the
first version. The other 15: 13 have a separate garage, storage or utility block, which the registered rule allows; 2 are homes under 25 m2
with no room of 8 m2.

**Weak points, finished homes with 5+ rooms:** a living room, kitchen, dining room or hall reached only through a bedroom, bath, closet,
storage or garage: v2 19 %, real room shapes with the same builder 4 %. A bedroom reached only through such a room: 14 % against 5 %.
There are no windows yet. The validation floors have been used many times; the test split is untouched.

# Stricter rule and the 95 % target (registered 23 Dec 2026, before measuring)
A plan is **sensible** if it is finished AND every living room, kitchen, dining room, hall and bedroom is reached without crossing a bedroom,
bath, closet, storage room or garage (an entrance into such a room counts as crossing it). The builder now picks the entrance that leaves
the fewest awkward rooms. On the three seeds used while building this: 58.3 / 60.4 / 58.3 % on the first try, 87.3 % within three; real
validation floors 81.0 %.

**Target: at least 95 % of the 432 validation requests get a sensible plan within 8 automatic tries** (`src/v2/request.py`), new seeds 60000 and
160000 (odd and even floors run separately). The curve up to 16 tries is reported but does not decide.
First-try results are always reported next to it: "within 8 tries" is the success rate of the whole program, not the accuracy of one drawing.

## Result: target met, 97.5 % [95.5, 98.6] within 8 tries

| Within k tries | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| Sensible plan delivered | 59.7 % | 80.6 | 90.3 | 93.3 | 95.6 | 97.2 | **97.5** | 99.1 | 99.5 |

| Rooms (requests) | 1-3 (26) | 4-5 (79) | 6-8 (177) | 9-11 (85) | 12-14 (35) | 15-18 (23) | 19+ (7) |
|---|---|---|---|---|---|---|---|
| First try | 92 % | 76 | 63 | 47 | 40 | 35 | 0 |
| Within 8 | 100 % | 100 | 100 | 98.8 | 91.4 | 91.3 | 28.6 |

1.86 tries per request on average (cap 8); single requests of 6-12 rooms took 0.9-6.6 s on the Mac (12 timed). Interior area within 0.03 %.
**Independent checks on the 421 delivered plans:** one connected space 100 %; v1's pixel reader finds the requested room count on 100 %; v1
VALID with doors 96.0 %, the other 17 all have a separate garage, storage or utility block; all 3,005 doors touch both rooms; every home with
5+ rooms has a kitchen, bath and bedroom. **Copying (5+ rooms):** median similarity to the nearest training home 0.499, highest 0.813; real
validation homes: 44 of 386 at 0.8 or more.
**How to quote it:** "97.5 % of requests get a plan that passes all rules within 8 automatic tries; 59.7 % on the first". It is not a
97.5 % accurate model, and the rules do not measure taste, daylight (no windows) or building regulations.

# Windows, and the final rule (registered 23 Dec 2026, before measuring)
Windows are placed by the builder on outside walls: living rooms, bedrooms, kitchens, dining rooms and untyped rooms from 7 m2, about 0.15 m
of window per m2 of floor, 0.6-2.2 m wide, clear of the entrance and with 0.6 m of free ground outside. The numbers come from 600 real
training floors (4,109 windows): 98 % of living rooms and bedrooms have one, 76 % of kitchens, 25 % of baths.

A plan is **complete** if it is sensible AND every living room and bedroom has a window. On the three seeds used while building: 57.6 / 60.0 /
57.4 % on the first try (without the window rule 58.3 / 60.4 / 58.3 %); real validation floors 80.3 %.

**Target: at least 95 % of the 432 validation requests get a complete plan within 8 tries**, new seeds 70000 and 170000.

## Result of the final rule: target met, 97.5 % [95.5, 98.6] within 8 tries

| Within k tries | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Complete plan delivered (432 requests) | **61.8 %** | 81.5 | 88.9 | 92.8 | 94.7 | 96.1 | 97.5 | **97.5** |

Up to 18 rooms, the app's limit (425 requests): 62.8 % on the first try, 98.8 % [97.3, 99.5] within 8. By rooms within 8: 1-8 rooms 100 %,
9-11 98.8 %, 12-14 97.1 %, 15-18 87.0 % (20 of 23), 19+ 1 of 7. Average 1.87 tries.
All 421 delivered plans pass the independent check (one connected space, and v1's reader finds the requested room count).
**Known weak point:** 1.7 % of delivered plans have a hall narrower than 70 cm. There is no rule for that yet.

# App (`app_v2.py`)
`python app_v2.py`, then http://127.0.0.1:7861. Area (25-190 m2) and rooms (1-18) in; drawing with room names, areas, doors and windows, 3D
model, checks (including the walking path) and downloads (.png, .glb) out. The same seed gives the same plan. When no plan passes in 8 tries the page says so instead of
showing a weaker one. Requests that are rare in the data get a note. v1's `app.py` is unchanged.

# Walking path (registered 23 Dec 2026, before measuring)
Correction: "1.7 % of plans have a hall narrower than 70 cm" above only counted halls that are narrow everywhere. Counting pinch points,
8.8 / 11.6 / 10.5 % of complete plans on the three building seeds have no clear 70 cm path to some main room or bath; real homes 1.7 %.
**New rule, part of "complete":** a clear path of 0.70 m leads from an entrance to every living room, kitchen, dining room, hall, bedroom and
bath, and each of these rooms is itself at least 0.70 m wide somewhere (`tight_rooms` in `src/v2/build.py`).
**Check on validation:** at least 95 % of the 432 requests get a complete plan within 8 tries, new seeds 80000 and 180000.
Result: met, but narrowly: **95.1 % [92.7, 96.8] within 8 tries, 45.1 % on the first** (up to 18 rooms: 96.2 / 45.9 %).

**Builder change afterwards:** doors used to go 5 cm from a corner; now the place with 70 cm of free floor on both sides comes first. On the
three building seeds complete plans rise from 51.4 / 52.5 / 50.5 % to 53.9 / 56.0 / 55.1 % on the first try (real homes 77.5 to 78.5 %); no
other rule changed. Confirmed on new validation seeds 90000 and 190000 before the test split is opened.
Confirmed: **97.0 % [94.9, 98.2] within 8 tries, 56.7 % [52.0, 61.3] on the first** (up to 18 rooms: 97.9 / 57.2 %).

# Final test (registered 23 Dec 2026, before the test split was opened)
Frozen: weights `step_080000.pt`, sampler, builder and every rule, at the commit that adds this section. The 410 test floors have not been
used for training, for any choice, or for any measurement of v2 before. They give the requests (area and number of rooms).
- **Decisive:** share of all 410 requests that get a complete plan within 8 tries, seeds 110000 and 210000. **Target: at least 95 %.**
- Reported next to it: first try; up to 18 rooms (the app's limit); by number of rooms; one plain drawing per floor (seed 110000) for the raw
  room count and area before any repair; the real test floors through the same builder and rules.
- Run once. Whatever comes out is the result, and the rules do not change afterwards.

## Final test result: target met, 97.1 % [95.0, 98.3] within 8 tries

| Within k tries (410 test requests) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Complete plan delivered | **51.5 %** | 74.6 | 84.9 | 89.8 | 93.7 | 95.9 | 96.8 | **97.1** |

| | First try | Within 8 tries |
|---|---|---|
| All 410 requests | 51.5 % [46.6, 56.3] | **97.1 % [95.0, 98.3]** |
| Up to 18 rooms, the app's limit (404) | 52.2 % [47.4, 57.1] | **98.0 % [96.1, 99.0]** |
| 1-3 rooms (12) | 83.3 % | 100 % |
| 4-5 rooms (72) | 69.4 % | 100 % |
| 6-8 rooms (157) | 58.0 % | 99.4 % |
| 9-11 rooms (103) | 42.7 % | 99.0 % |
| 12-14 rooms (36) | 38.9 % | 97.2 % |
| 15-18 rooms (24) | 8.3 % | 79.2 % |
| 19+ rooms (6) | 0 % | 33.3 % |

Validation with the same frozen code: 97.0 % and 56.7 %. 2.13 tries per request on average. Real test floors through the same builder and
rules: 79.0 %.
**One plain drawing, before any repair (410):** exact room count 95.4 %, median area error 1.7 %. After repair 98.8 % and within 0.1 %;
accepted shapes 78.8 % (real test floors 94.9 %).
**Delivered plans (398):** all pass the independent check; largest area error 0.03 %; v1 VALID with doors 91.2 %. Copying (5+ rooms): median
similarity to the nearest training home 0.502, 99th percentile 0.802, highest 0.870.
**Limits:** "complete" means the plan passes these written rules. No architect has judged the plans, and the rules do not cover building
regulations. The builder draws walls, doors and windows; the neural network draws the room shapes.

# Hallway layouts (after the final test; registered 23 Dec 2026, before measuring)
The owner looked at the plans and found layouts that no rule caught: bedrooms reached through the living room, bathrooms through a closet, and
rooms called only "Room". Measured on homes with 5 or more rooms:

| | Delivered validation plans, final-test version (373) | Real training homes (3,718) |
|---|---|---|
| Some bedroom only reached through a living room, kitchen or dining room (or worse) | 48.8 % | 11.9 % |
| A bathroom only reached through a closet, storage, utility room or another bathroom | 8.0 % | 9.0 % |
| Has a room called only "Room" | 69.7 % | 86.9 % |

**The final test result above stays as it is: it describes commit `f63adeb`.** The test split is used up, so this change is measured on validation only.

**What changes (same weights, no training):**
- Room lists come only from the 959 training homes built around a hall (`src/v2/hub_homes.json`); untyped rooms get a name by size and doors.
- Rooms may swap names until the routes make sense (`name_rooms` in `src/v2/routes.py`); the mix of rooms stays the same.
- A hall may be extended by a strip 1.10 m wide to a room, or to the outside wall, that it does not reach (`hall_extensions` in `src/v2/build.py`).
- Up to 16 automatic tries instead of 8.

**New rules, added to all earlier ones.** With 5 or more rooms: the front door leads into a hall and all halls are joined; every bedroom, the living room
and a bathroom open from a hall; further bathrooms open from a hall, a bedroom or another bathroom; kitchen and dining room open from a hall, the
living room or each other; no hall takes more than 25 % of the home. In every home: no main room is behind a closet, storage room or garage; only a
closet or bathroom is behind a bedroom; living room, bedrooms, kitchen, dining room and main bathroom have at least a usual size (about the 5th
percentile of training homes); the building is in one piece.

Built on two sets of single drawings (seeds 7000 and 8000): about a third pass on the first try.
**Target: at least 95 % of the 425 validation requests with up to 18 rooms (the app's limit) get such a plan within 16 tries**, new seeds 120000 and
220000. Reported next to it: first try, within 8, all 432 requests, and by number of rooms.

**Result (23 Dec 2026, seeds 120000 and 220000): target missed.** 386 of 425 requests with up to 18 rooms got a plan within 16 tries: **90.8 %**
[87.7, 93.2]. First try 33.6 % [29.3, 38.3], within 8 tries 82.1 % [78.2, 85.5]. All 432 requests: 33.3 % first try, 90.0 % within 16.

| Rooms | First try | Within 16 |
|---|---|---|
| 1-3 | 20 of 26 | 26 of 26 |
| 4-5 | 28 of 79 | 62 of 79 |
| 6-8 | 67 of 177 | 170 of 177 |
| 9-11 | 23 of 85 | 77 of 85 |
| 12-14 | 4 of 35 | 32 of 35 |
| 15-18 | 1 of 23 | 19 of 23 |

The delivered plans do what was asked: counted from the drawn doors, 0 of 389 have a bedroom without a door to a hall (5 or more rooms) or a
bathroom that only opens from a closet, storage or utility room, and none has a room called only "Room".

**Why it was missed.** With at least 6.5 m² per room, 93 to 100 % of the requests succeeded; below that, only 44 of 73 did. The minimum room sizes were wrong
for small homes: only about 23 % of the real training homes with less than 6.5 m² per room would pass them. Large homes (12 to 18 rooms) fail mostly
because of the shapes the model draws (about 4 in 10), which only more drawings can fix.

## Second version of the hallway layouts (registered 23 Dec 2026, before measuring)
- Minimum room sizes below 8 m² per room follow real homes of that kind (5th percentile of the 691 training homes below 6.5 m² per room).
- Homes below 6.5 m² per room may have no separate bedroom; their living room is then called "Studio room". Hall homes to borrow from: 1,075.
- New rule for homes with fewer than 5 rooms: bedrooms and a bathroom open from the living room or a hall, not only from the kitchen.
- Up to 32 tries instead of 16. The app draws 8 plans at a time, which takes about 1.5 s, so this costs little waiting time.

Checked during development on the hard requests only (seeds 15000 and 16000, before the bathroom rule for small homes): 68 of 73 small homes and 46 of 58 large homes within 16 tries.
**Target: at least 95 % of the 425 validation requests with up to 18 rooms within 32 tries**, new seeds 130000 and 230000. This is the second attempt
at the same target, on the same 425 requests, after changing the rules because of the first attempt; read the result with that in mind.

**Result (23 Dec 2026, seeds 130000 and 230000): target met.** 421 of 425 requests with up to 18 rooms got a plan within 32 tries: **99.1 %**
[97.6, 99.6]. First try 33.2 % [28.9, 37.8], within 8 tries 88.9 % [85.6, 91.6]. All 432 requests: 33.1 % first try, 98.6 % within 32.

| Rooms | First try | Within 8 | Within 32 |
|---|---|---|---|
| 1-3 | 22 of 26 | 26 of 26 | 26 of 26 |
| 4-5 | 32 of 79 | 74 of 79 | 79 of 79 |
| 6-8 | 61 of 177 | 169 of 177 | 177 of 177 |
| 9-11 | 19 of 85 | 68 of 85 | 83 of 85 |
| 12-14 | 5 of 35 | 27 of 35 | 35 of 35 |
| 15-18 | 2 of 23 | 14 of 23 | 21 of 23 |
| 19+ (not offered in the app) | 2 of 7 | 3 of 7 | 5 of 7 |

- Counted from the drawn doors, 0 of the 426 delivered plans have a bedroom without a door to a hall (5 or more rooms) or a bathroom that only opens
  from a closet, storage or utility room, and none has a room called only "Room".
- **One defect found by the independent check:** version 1's reader counted 10 rooms instead of 9 in one plan. A 0.7 m² corner of the hall was joined
  to the rest only by a gap of a few millimetres. A rule was added (`pinched` in `src/v2/build.py`): no room may be split by a neck narrower than 0.5 m.
  Two more delivered halls break it. Counting all three as failures gives **418 of 425, 98.4 %**. The program now redraws such plans; this was not measured again.
- Copying (5 or more rooms, 380 plans): overlap with the closest training home, same rooms in the same place: median 0.500, highest 0.807. Real validation
  homes: median 0.539.
- Time on the M-series laptop, 8 plans at a time: median 2.0 s, longest 6.1 s in 21 requests from 45 to 170 m².
- This version has no test-split result. It was developed on the validation requests, so expect somewhat lower numbers on new homes.

## Choosing the rooms, and a size limit for bathrooms and closets (24 December 2026)

**A gap in the rules.** 18 of the 426 plans delivered by the hall version (4.2 %) have a bathroom, closet or utility room that is
larger than usual; the worst is a 52 m² bathroom. The rules only had a smallest size for these rooms. New rule: a bathroom is at
most 9 m², a closet 7 m², a utility room 13 m² and a storage room 14 m² (`SERVICE` in `src/v2/routes.py`). The 99.1 % above was measured without it.

**Choosing the rooms.** `ChosenRoomsSampler` makes a room list with exactly the rooms someone asks for, plus one or two halls. No new training.
Development runs on 100 made-up wishes (seed 1): 91 within 32 tries before the size limit; 63 within 8 tries after it (69 before).

**Registered before measuring, new seeds:**
1. Number of rooms, the 425 validation requests with up to 18 rooms, all rules (also the narrow-neck rule), seed 140000: **at least 95 %** within 32 tries.
2. Chosen rooms, 200 new made-up wishes (`scripts/v2_wish_eval.py`, seed 260000): **at least 90 %** within 32 tries, each with exactly the rooms asked for.

**Results (24 December 2026): both targets met.** Validation homes and made-up wishes only; the test homes were not used.

| | First try | Within 8 | Within 16 | Within 32 | Target |
|---|---|---|---|---|---|
| 1. Number of rooms, up to 18 rooms (425) | 41.4 % (176) | 90.4 % (384) | – | **99.1 %** [97.6, 99.6] (421) | 95 % |
| 2. Chosen rooms (200) | 12.0 % (24) | 60.0 % (120) | 77.5 % (155) | **92.5 %** [88.0, 95.4] (185) | 90 % |

- All 185 delivered wishes have exactly the rooms asked for. By size: up to 8 rooms 42 of 42, 9–11 rooms 110 of 115, 12 or more 33 of 43.
- All 432 requests of check 1: 98.1 % within 32 tries (424).
- **The first try depends a lot on the seeds, not on the new rule.** Same requests, first try: seed 140000 gives 178 of 425 with the old rules and
  176 with the new ones; seed 130000 gives 141 and 139. So the size limit costs about 2 homes in 425, and the first-try rate is best read as 33–42 %.

## Smaller halls, and no bathroom behind a bathroom (24 December 2026)

**The problem.** Four plans for the same request (110 m², 3 bedrooms, 2 bathrooms) all had a hall of about 20 m², and in two of them one bathroom could only be reached
through the other. On 180 development requests (90 wishes, 90 validation homes, seed 500000, 12 tries) this was common:

| | Real training homes | Delivered plans, old rules |
|---|---|---|
| All halls together, share of the home (median) | 12.1 % | 16 % |
| Homes with 2 or more bathrooms: one opens only from another | 95 of 1,135 (8 %) | 24 of 62 (39 %) |

**New rules** (`src/v2/routes.py`). A further bathroom opens from a hall or a bedroom, never only from another bathroom. All halls together take at most 16 % of the
home (`HALL_SHARE`; before, 25 % for each hall), in homes with 5 or more rooms. The room lists given to the model have at most 14 % (`HALL_ASK`), because
halls come out larger than asked. The limits were chosen on the development requests: a limit alone rejects many plans, asking for smaller halls wins them back.
In real homes the halls take more than 16 % in more than one of five, so this is a choice of taste, not a rule every home follows.

**Registered before measuring, new seeds:**
1. Number of rooms, the 425 validation requests with up to 18 rooms, seed 330000: **at least 95 %** within 32 tries.
2. Chosen rooms, 200 new made-up wishes, seed 340000: **at least 90 %** within 32 tries.
3. In the plans of both checks: no bathroom that opens only from another bathroom, and a median hall share of **at most 14 %**.

**Results of the first check (24 December 2026): target 2 missed, so it was not merged.**

| | First try | Within 8 | Within 16 | Within 32 | Target | |
|---|---|---|---|---|---|---|
| 1. Number of rooms, up to 18 rooms (425) | 31.3 % (133) | 80.2 % (341) | 90.8 % (386) | **96.7 %** (411) | 95 % | met |
| 2. Chosen rooms (200) | 8.5 % (17) | 47.5 % (95) | 65.0 % (130) | **84.0 %** (168) | 90 % | **missed** |
| 3. Halls (median share) / only behind another bathroom | | | | 13.0 % / none | 14 % / none | met |

- The loss is real, not the seeds: the old rules answer 181 of the same 200 wishes (90.5 %). By size, new against old: up to 8 rooms 42 and 44 of 44,
  9–11 rooms 95 and 105 of 112, 12 or more 31 and 32 of 44.
- What costs plans (development, 90 wishes, seed 500000, 32 tries, the same drawings for every row, so 1 point is about 1 wish):

| Bathroom rule | Halls at most | Within 32 | Median hall share |
|---|---|---|---|
| old | 25 % | 95.6 % | 16.0 % |
| new | 25 % | 93.3 % | 15.7 % |
| new | 20 % | 92.2 % | 15.1 % |
| new | 18 % | 92.2 % | 14.4 % |
| new | 16 % | 91.1 % | 14.0 % |

  Both rules cost about 2 points each.

**Winning the plans back** (development, 150 new wishes, seed 520000, 32 tries, 4,800 drawings; none of these wishes is used in a check). Counting why drawings fail
showed a larger loss that has nothing to do with halls: 5.8 % of the first 1,200 drawings fail only because the building is in two pieces, and nearly all of those are
good homes with a storage room drawn a little apart (median gap 0.5 m). For comparison, 11 % of the drawings pass. Three changes:
- A detached storage room, utility room or garage is moved against the home, with most of a side touching, and everything is checked again (`moved_against`).
- One of these rooms that could only open from a bedroom or bathroom gets its own door from outside instead.
- A plan whose halls take 16–25 % (`HALL_MOST`) is kept in reserve, and only given when 32 tries bring nothing with smaller halls. The app says so.

| The same 4,800 drawings | Within 8 | Within 16 | Within 32 | With the reserve |
|---|---|---|---|---|
| Rules that missed the target | 40.0 % | 62.0 % | 82.7 % | – |
| With the three changes | 60.7 % | 81.3 % | 90.7 % | **94.7 %** |

**Registered before measuring, second check, new seeds** (a plan from the reserve counts, and is also reported separately):
1. Number of rooms, the 425 validation requests with up to 18 rooms, seed 350000: **at least 95 %** within 32 tries.
2. Chosen rooms, 200 new made-up wishes, seed 360000: **at least 90 %** within 32 tries.
3. In the plans of both checks: no bathroom that opens only from another bathroom, a median hall share of **at most 14 %**, and **at most 10 %** of the plans from the reserve.

**Results of the second check (24 December 2026, commit `e9e2120`): all targets met.** Validation homes and made-up wishes only; the test homes were not used.

| | First try | Within 8 | Within 16 | Within 32 | Target |
|---|---|---|---|---|---|
| 1. Number of rooms, up to 18 rooms (425) | 39.5 % (168) | 87.3 % (371) | 94.4 % (401) | **98.1 %** [96.3, 99.0] (417) | 95 % |
| 2. Chosen rooms (200) | 13.0 % (26) | 61.5 % (123) | 81.0 % (162) | **97.0 %** [93.6, 98.6] (194) | 90 % |

- 3. A bathroom that opens only from another: 0 of 196 plans with several. Median hall share 13.0 % (90th percentile 15–16 %). From the reserve: 13 of 611 plans (2.1 %).
- Without the reserve: 416 of 425 (97.9 %) and 182 of 200 (91.0 %), so both targets would also be met with small halls only.
- All 194 delivered wishes have exactly the rooms asked for. By size: up to 8 rooms 49 of 49, 9–11 rooms 96 of 96, 12 or more 49 of 55.
- All 432 requests of check 1: 96.8 % within 32 tries (418).
- The Colab bundle for the outline training was made before these rules. The training is the same, but its evaluation uses the older rules, so the trained model has to be measured again with these.

## Filling a building outline (started 24 December 2026)

**Goal:** the user gives the outside shape of a building, and every plan fills exactly that shape. This needs training: until now the model never saw an outline.

**Data.** The outline of a home is the outer edge of its rooms, with walls between them closed and steps under 30 cm removed (`src/v2/outline.py`).
4,019 of 4,391 training homes and 392 of 432 validation homes have one; the others are in several blocks or have more than 32 corners. They are trained without an outline.

**Trials (development, validation homes).** The error of the predicted room corners is compared with the home's own outline and with another home's.

| Design, starting from the 80,000-step weights | Steps | A wrong outline costs |
|---|---|---|
| Outline corners placed next to the room corners (all homes) | 1,500 | 0.00 m |
| The same (homes up to 7 rooms) | 300 | 0.01 m |
| Summary of the outline added to every corner (up to 7 rooms) | 300 / 1,500 | 0.05 / 0.14 m |
| Summary and an attention step of its own (up to 7 rooms) | 1,000 | 0.20 m |

The first design was dropped: with it, 11 of 48 homes got a plan within 8 tries with the outline shown and 10 of 48 with it hidden. The old model gets 6 of 48.
The last design is now `OutlineInput` in `src/v2/model.py`.

**Exact outline.** Rooms are moved onto the outline and never scaled. In 392 validation homes (real rooms, also with their walls moved by 10 and 20 cm at random)
every finished building had exactly the given outline.

**Registered before the training run** (`notebooks/colab_v2_outline.ipynb`, 40,000 steps, start: the 80,000-step weights, `--outline_drop 0.2`):
1. Check at step 5,000: a wrong outline costs at least **0.10 m** on average (`scripts/v2_outline_check.py`). If not, the run stops.
2. Validation homes with a usable outline and up to 18 rooms, seed 310000: **at least 80 %** get a plan within 32 tries that fills the outline exactly and passes
   every other rule (`scripts/v2_outline_eval.py`). For comparison, the same model without seeing the outline, within 8 tries.
3. The old way of asking (area and rooms, no outline) must not get worse: at least 95 % within 32 tries on the 425 validation requests, new seeds.
   If it does, the app keeps the old weights for requests without an outline.

**Result of the training run (26 December 2026, Colab T4, commit `d3236f2`, 71 minutes of training, the rules from before the hall and bathroom change):**

| | Result | Target | |
|---|---|---|---|
| 1. Step 5,000: a wrong outline costs | 0.30 m (0.45 m at step 40,000) | 0.10 m | met |
| 2. 388 validation homes, plan fills the outline exactly, within 32 tries | **95.9 %** (1 try 40.2 %, 8 tries 86.6 %) | 80 % | met |
| The same model without seeing the outline, within 8 tries | 16.2 % | for comparison | |

- Validation loss was lowest at step 9,000 (0.117) and rose to 0.188 at step 40,000, while training loss kept falling (0.120 to 0.067). So copying was checked
  (`scripts/v2_copy_check.py`, 5 or more rooms, overlap with the closest training home). Plans that fill an outline: median 0.485, two of 330 at 0.8 or more, none
  at 0.9. Real validation homes: 0.539, 44 and 15 of 386. The old weights: 0.502, two and none of 372. So these plans are not copies.
- With the outline hidden the few plans that fit are closer to training homes (46 plans, median 0.597, one at 0.92). Requests without an outline need their own check.

**Registered before measuring, with the current rules (small halls, bathrooms), new seeds.** Weights: step 40,000, as planned; no other step was tried. A plan from the
reserve counts, as in the app.
1. The same outlines, number of rooms, seed 370000: **at least 80 %** within 32 tries.
2. The same outlines with chosen rooms (the rooms of the home, within what the app offers), seed 380000: **at least 80 %** within 32 tries. This is what the app asks by default
   and was never measured.
3. In the plans of both: the building is exactly the outline (difference under 0.1 % of its area), no bathroom that opens only from another bathroom, median hall share
   **at most 14 %**.
4. Without an outline: number of rooms, 425 validation requests, seed 390000, **at least 95 %**; 200 made-up wishes, seed 400000, **at least 90 %**; and the plans of the
   first are no closer to training homes than real validation homes are (median at most 0.539, at most 3.9 % at 0.9 or more). If one of these is missed, the app keeps the
   old weights for requests without an outline.

**Results (26 December 2026, commit `72e7e2e`): all targets met.** Validation homes and made-up wishes only; the test homes were not used.

| | First try | Within 8 | Within 16 | Within 32 | Target |
|---|---|---|---|---|---|
| 1. Outline, number of rooms (388) | 33.5 % (130) | 84.0 % (326) | 92.3 % (358) | **97.4 %** [95.3, 98.6] (378) | 80 % |
| 2. Outline, chosen rooms (309) | 33.3 % (103) | 78.0 % (241) | 86.4 % (267) | **92.9 %** [89.5, 95.3] (287) | 80 % |
| 4. No outline, number of rooms (425) | 32.2 % (137) | 84.9 % (361) | 94.8 % (403) | **99.3 %** [97.9, 99.8] (422) | 95 % |
| 4. No outline, chosen rooms (200) | 17.5 % (35) | 62.0 % (124) | 79.5 % (159) | **94.0 %** [89.8, 96.5] (188) | 90 % |

- 3. Largest difference between a building and its outline: 0.005 m², under 0.01 % of its area. A bathroom that opens only from another: 0 of 95 and 0 of 96 plans with several.
  Median hall share 12.7 % in both. From the reserve: 3 of 378 and 8 of 287 plans. Without the reserve: 96.6 % and 90.3 %.
- All 287 and 188 plans with chosen rooms have exactly the rooms asked for. 79 of the 388 homes have too few rooms to choose them in the app.
- 4. Copying, 5 or more rooms: median similarity 0.506 (at most 0.539 allowed), 1 of 379 at 0.9 or more (0.3 %, at most 3.9 % allowed). Plans for outlines: 0.485 and 0.484,
  1 of 332 and 0 of 287 at 0.9 or more, highest 0.923.
- **Which weights the app uses.** The new weights met every target, so they could answer all requests. But they are not clearly better without an outline: 99.3 % against 98.1 % by number of
  rooms, 94.0 % against 97.0 % for chosen rooms, the app's default (other wishes and seeds, the intervals overlap). So requests without an outline keep the old weights, and
  only outlines use the new ones.
- **What fails with chosen rooms:** 11 of the 22 misses are rectangles of 14 to 55 m², most of them with many rooms for their size.
- **Twelve simple shapes, three seeds each** (development, not a check; `box` shapes from 64 to 240 m², long and narrow, L, T, U, cross): 11 always got at least one plan. The U-shaped
  building of 14 × 10 m did not. In a second look with two other seeds, 56 of its 64 drawings missed the shape by more than 10 %, and one passed. The likely reason: by a rough count
  only 7 of the 4,019 training homes with an outline have a deep notch.
  A shallower U (12 × 8 m) with 2 bedrooms works.
- In the app, a drawing of an L-shaped building (9.5 × 7.6 m) gave four plans in 8 seconds. The four CAD files were read back: the same shape and size as the drawing, difference 0.0 m².
