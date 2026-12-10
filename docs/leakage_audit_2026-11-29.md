# Leakage audit, 29 Nov 2026

`scripts/leakage_audit.py` (CPU, about 2 minutes; tests in `tests/test_leakage_audit.py`). For every validation and test floor it finds the
nearest training floor by intersection-over-union (IoU) of the three channels, over the 8 symmetries of the square (the augmentation's own
symmetries, so a rotated copy of a training plan counts). Reference: each training floor against the other training floors.
Output: `outputs/diagnose/leakage_audit.json`; flagged floors: `outputs/diagnose/leakage_flags.csv`.

| Split | floors | median IoU to nearest training floor | p90 | IoU >= 0.90 | >= 0.95 | >= 0.98 |
|---|---|---|---|---|---|---|
| training, leave-one-out (reference) | 493 | 0.646 | 0.755 | 1.4 % | 0.8 % | 0.2 % |
| validation | 493 | 0.634 | 0.747 | 1.6 % | 1.2 % | 1.0 % |
| test | 504 | 0.634 | 0.754 | 2.8 % | 1.4 % | 0.6 % |

## What it found

1. **Seven exact cross-split duplicates.** Seven pairs have byte-identical masks and identical area and room count, one copy in training and
   one in validation or test: four validation floors and three test floors. They come from the same drawing submitted under two plan IDs.
   The plan-level split cannot see them (no plan appears in two splits), so the split is leaky by 7 of 997 held-out floors (0.7 %).
2. **Near-duplicates are common inside the training set too.** 1.4 % of training floors have a training neighbour at IoU >= 0.90, so the
   dataset itself contains many close duplicates. Validation (1.6 %) matches that rate; test (2.8 %) is higher.
3. **The 16-floor sweep floors are clean.** None of the 16 floors used in every sweep so far is flagged. The published sweep numbers stand.
4. **Subset.** Close matches come from the high-quality architectural subset (9 of 648 held-out floors at >= 0.95) and the other subsets
   (1 of 148 colorful, 3 of 201 high quality).

## What changes

- Held-out results are reported on all floors and on the unflagged floors (`scripts/eval_checkpoint.py` does both). Flagged floors: the 8 validation
  floors at IoU >= 0.90 listed in `outputs/diagnose/leakage_flags.csv`; the test floors are not used until the final evaluation.
- Memorization check: the nearest-training-IoU of generated plans is compared with the real validation floors (median 0.634). A generator that
  copies its training set would score above that reference.
- The test split is not modified; the 7 duplicates are reported, not removed, so the split stays comparable with the course's own definition.
