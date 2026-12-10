# Sampler diagnosis, 28-29 Oct 2026

The first samples from the finished run (step 50,000, EMA weights) were speckled and missed their
constraints. This records what was measured, in order. All numbers come from Colab logs of the
scripts in `scripts/` (`diagnose_sampling.py`, `diagnose_sampler_variants.py`, `sweep_sampler.py`,
`best_of_n.py`). Validation split only; the test split has not been used.

## 1. The weights and the denoising loop are fine

eps-MSE at fixed timesteps on 32 real floors per split (training loss over all t was ~0.0005):

| t | EMA train | EMA val | raw train | raw val |
|---|---|---|---|---|
| 10 | 0.00181 | 0.00193 | 0.00465 | 0.00462 |
| 50 | 0.00037 | 0.00040 | 0.00104 | 0.00103 |
| 100 | 0.00021 | 0.00023 | 0.00054 | 0.00054 |
| 250 | 0.00014 | 0.00015 | 0.00027 | 0.00028 |
| 500 | 0.00025 | 0.00028 | 0.00033 | 0.00036 |
| 750 | 0.00048 | 0.00044 | 0.00056 | 0.00051 |
| 950 | 0.00031 | 0.00030 | 0.00035 | 0.00033 |

Train equals val, so no overfitting; EMA is better than raw at low t, so the EMA is healthy.
A real val floor noised to t0 and denoised back (guidance 1, 50 DDIM steps, EMA): pixel error
0.00% at t0 = 100 and 300, 0.40% (floor pixels) at 600, 37% at 999 (a different plan, not a failure).

## 2. Cause of the speckle: DDIM started at t=980

`DDIMScheduler` defaults to "leading" timestep spacing, which starts 50-step sampling at t=980. The
cosine schedule still leaves ~3% of the image in x_t there. Training always saw that trace; pure
noise has none. Starting at t=999 ("trailing") removed most speckle. Four plans (asked 50/50/110/110 m2,
5/10/5/10 rooms), guidance 1, same seed; "isolated" = set pixels with no set 4-neighbour (real plans: 0):

| Sampler | isolated % walls / rooms / doors | got m2 | got rooms |
|---|---|---|---|
| ddim 50, leading (old default) | 27.6 / 14.8 / 34.7 | 46, 16, 113, 63 | 20, 18, 29, 60 |
| ddim 50, trailing | 1.4 / 0.2 / 20.8 | 52, 34, 146, 34 | 6, 8, 29, 115 |
| ddpm 1000 | 0.7 / 0.0 / 4.7 | 54, 1, 114, 105 | 7, 6, 11, 10 |

Guidance 7.5 (the old default) was not the cause: guidance 0 and 1 were just as speckled.

## 3. Validation sweep (16 val floors, each floor's own area and room count is the request)

Reader on the real floors: area error 0.8%, rooms exact 81.2%, within 1 100%, VALID 100%.
Registered single-draw targets: area error <= 10%, rooms exact >= 40%, within 1 >= 80%, VALID >= 70%, <= 30 s.

| Setting | area err | rooms == | +-1 | collapsed | isolated % (w/r/d) | VALID | corr area / rooms |
|---|---|---|---|---|---|---|---|
| ddim 50, g1 | 35.8% | 6.2% | 25.0% | 2/16 | 8.0 / 5.3 / 20.3 | 12.5% | |
| ddim 50, g2 | 36.5% | 0.0% | 12.5% | 2/16 | 8.2 / 6.0 / 21.3 | 37.5% | |
| ddim 50, g3 | 33.8% | 12.5% | 12.5% | 2/16 | 8.4 / 6.3 / 21.3 | 37.5% | |
| ddim 50, g5 | 43.7% | 6.2% | 18.8% | 2/16 | 8.4 / 5.0 / 20.9 | 25.0% | |
| ddim 250, g1 | 29.1% | 18.8% | 18.8% | 2/16 | 12.7 / 9.4 / 28.5 | 18.8% | |
| ddpm 100, g1 | 22.8% | 0.0% | 6.2% | 3/16 | 0.3 / 0.0 / 2.9 | 50.0% | 0.88 / 0.31 |
| ddpm 100, g2 | 27.3% | 6.2% | 6.2% | 3/16 | 0.2 / 0.1 / 2.7 | 50.0% | 0.91 / 0.43 |
| ddpm 100, g3 | 37.2% | 6.2% | 6.2% | 3/16 | 0.2 / 0.1 / 2.5 | 37.5% | 0.92 / 0.48 |

- DDIM keeps its speckle at any step count (250 steps is worse than 50). Ancestral DDPM sampling removes it.
- Guidance raises the correlations but makes large plans overshoot (102 -> 196 m2 at g3), so the median error worsens. Guidance 1 is best.
- Three small requests (20, 40, 45 m2) collapse to 0-7 m2 at guidance 1-3, but not on every draw (see section 4).
- Time: ddpm 100 steps, g1, took 165 s for 16 plans on a T4 (10 s per plan, batch 8).
- **No setting meets any registered target.**

## 4. Best-of-8 probe (ddpm 100, g1, 8 candidates per request)

Per plan = averaged over all 128 candidates; pass@k = share of the 16 requests with at least one
matching candidate among the first k. "all" = area <= 10%, rooms within 1 and VALID. The check uses the
same reader that scores it, so this is a separate "draw several, keep a match" result, not single-draw performance.

| | area <= 10% | rooms == | rooms +-1 | VALID | all |
|---|---|---|---|---|---|
| per plan | 23% | 5% | 11% | 40% | 4% |
| pass@1 | 31% | 0% | 6% | 50% | 0% |
| pass@2 | 38% | 0% | 12% | 69% | 0% |
| pass@4 | 69% | 19% | 31% | 88% | 12% |
| pass@8 | 94% | 38% | 56% | 100% | 25% |

Read-back room counts per request are wide and mostly above the request (e.g. asked 7: 8-52;
asked 12: 14-60; one 20 m2 request gave 243 rooms), with a tail of near-empty plans (0 rooms).

## 5. Conclusions and what is open

- The model draws clean, plausible plans with the right sampler and follows area reasonably (corr 0.88),
  but room count is weakly enforced (corr 0.31) and a single draw rarely meets all constraints (4%).
- Sampling changes cannot reach the registered targets; only selection among candidates gets part of the way, at ~8x compute.
- Open: whether the plans selected by best-of-8 look like real plans (`best_of_n.png`), and whether a
  fine-tune with stronger conditioning improves the single-draw hit rate.

Code changes from this work: `generate.py` (trailing spacing default, `--spacing`, ancestral sampling spacing,
guidance 1 skips the second pass), `onnx_inference.py` (trailing spacing), two tests added/updated.

## 6. Reference conditions on real floors (12 Nov 2026)

`scripts/real_baselines.py` (laptop, no model, ~10 s) reads real floors with the same reader and validator as the sweep, on the
same 16 validation requests. Output: `outputs/diagnose/real_baselines.json`.

| Condition | plans | area err | area <= 10% | rooms == | +-1 | VALID | corr area / rooms |
|---|---|---|---|---|---|---|---|
| requested floor itself (reader ceiling) | 16 | 0.8% | 100% | 81.2% | 100% | 100% | 1.00 / 0.99 |
| random real training floor, ignores the request (25 per request) | 400 | 46.0% | 9.0% | 7.2% | 25.2% | 86.2% | -0.07 / -0.04 |
| nearest real training floor (same room count, closest area) | 16 | 0.3% | 100% | 93.8% | 100% | 100% | 1.00 / 1.00 |

- The model (ddpm 100, g1) beats a random real floor on area (22.8% vs 46.0%) but is **below it on room count** (0% exact and 6.2% +-1,
  against 7.2% and 25.2%): its plans are fragmented, 13 of 16 read back more rooms than requested.
- Intervals on 16 floors are wide (Wilson / bootstrap / Fisher z in `docs/ain4311_report_build/results_data.py`): the median area error
  23% has a 95% bootstrap interval of 8.6-35.1%; VALID 50% has 28-72%.
