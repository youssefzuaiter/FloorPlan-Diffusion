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
