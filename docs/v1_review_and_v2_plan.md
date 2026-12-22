# FloorPlan-Diffusion: Full v1 Project Report and v2 Design Plan

*A self-contained brief for planning version 2. Section A describes version 1 in full detail, with every measured number. Section B diagnoses what limited it. Section C is the proposed v2 design, with evidence gates. Section D lists open questions for reviewers (other AI assistants or people).*

- Code (v1): https://github.com/youssefzuaiter/FloorPlan-Diffusion
- v1 period: 6 Oct – 10 Dec 2026. Course: AIN 4311 (solo project).
- Status markers used below: **measured** (a number from a logged run), **decided** (a design choice), **not done** (planned but never run).

---

# A. VERSION 1: WHAT WAS BUILT AND MEASURED

## A1. Goal and requirements

**Task.** Input: total floor area (m²) and number of rooms. Output: a residential floor plan that matches both, a validity verdict, and a 3D model, generated offline on a laptop.

**Performance requirements (fixed in October 2026, before any results):**

| ID | Requirement | Target |
|---|---|---|
| PR1 | Room count exact / within ±1 | ≥ 40 % / ≥ 80 % (reader ceiling on real floors: 91 % / 100 %) |
| PR2 | Median relative area error | ≤ 10 % (reader on real floors: median ratio 0.994) |
| PR3 | Constraint metrics vs two controls (unconditional, shuffled constraints) | Clearly better than both |
| PR4 | Realism: KID against the 504 test floors | Reported per guidance scale |
| PR5 | Share of plans with verdict VALID | ≥ 70 % (real floors: 87.2 %) |
| PR6 | Latency for one plan on the laptop | ≤ 30 s |
| PR7 | Watertight meshes | 100 % |
| PR8 | Training budget | 50,000 steps, about 35 GPU-hours on a free T4 |

Functional requirements FR1–FR9 covered: constraint input, multiple alternatives per request (different seeds), reading the plan back, validation, 3D export, a browser UI (FR7), offline running, and resumable training (lose at most 1,000 steps).

## A2. Dataset: CubiCasa5K

**Source facts (checked 7 Oct 2026):**
- Kalervo et al., *CubiCasa5K*, SCIA 2019 (arXiv 1904.01920). Zenodo record 2613548, `cubicasa5k.zip`, 5.5 GB, MD5 `0ce0b203d1e3c125b51087b219bd23b9`.
- **License: the two official sources disagree** (checked 22 Dec 2026). The Zenodo record (where the data was downloaded) says **CC BY-NC-SA 4.0**; the GitHub repository LICENSE says **CC BY-NC 4.0**. The project follows the stricter one (non-commercial, share-alike) for the data, derived masks and trained weights. Dataset, annotation and model-weight licensing should be documented separately in v2.
- 5,000 plans with polygon annotations in 80+ categories, in three subsets: `high_quality_architectural`, `high_quality`, `colorful`.
- Official plan splits: **4,200 / 400 / 400** plans (train / val / test).
- **Units: 1 SVG unit = 1 cm** (verified: room polygons match their printed dimension labels at 1.000 unit/cm on every sampled plan). Doors measure 67–94 units (p10–p90), walls about 15.
- **Structure:** each floor is a `<g class="Floorplan Floor-N">`. **1,021 plans have 2+ floors** drawn side by side in one image. Rooms are `<g class="Space <Type>">` with **about 65 raw room types**; walls `<g id="Wall">`; railings; doors and windows nested in their walls. Room polygons do not overlap.
- **Likely single-market bias:** the dataset paper describes Finnish listings (risk R4, to be confirmed).
- Zenodo throttles to about 250 KB/s per connection; the downloader uses 8 resumable parallel range requests.

**Important: the dataset already stores every room as a typed polygon.** v1 threw this structure away by rasterizing to pixels. v2 can use it directly (see C).

## A3. Data pipeline (decided and measured)

**Design decisions:**

| ID | Decision |
|---|---|
| D1 | Image representation: 3 binary channels, 0 = walls, 1 = rooms, 2 = doors/windows. Channels may overlap (a door is also wall). **Room types are not in the image.** |
| D2 | Fixed metric scale: **10 cm per pixel**, 256×256 canvas (25.6 m × 25.6 m), floor centred. Floors larger than the canvas are **skipped, never shrunk**, so pixel area stays proportional to real area. |
| D4 | Constraint encoding: structured tokens, no text encoder. Area → Fourier features of the **log-normalized** area → MLP; room count → `nn.Embedding` (clamped at 64). |
| D5 | **What counts as a room:** every indoor `Space` polygon ≥ 0.25 m², all types except `Outdoor` (balconies, terraces) and `CarPort`. Closets, baths and "Undefined" spaces count. Outdoor spaces and railings are not drawn either, so the label counts exactly what channel 1 shows. |
| D6 | One floor per sample. Floors of one plan stay in that plan's split. |

**Rasterizer finding (Phase 4):** in a plain room channel, open-plan spaces (kitchen / living / entry with no wall between them) merge into one region, so only **21 %** of real floors showed their labelled room count. Fix: `rasterize()` clears every room outline (a 1-pixel gap between touching rooms) and drops spaces under 0.25 m². After the fix the reader recovers the count on 91 % of real floors.

**Results (measured):**
- All 5,000 SVGs parse. **6,089 floors kept**: train **5,092** / val **493** / test **504**.
- **81 skipped:** 63 larger than the 25.6 m canvas, 18 with no indoor rooms.
- Kept floors: **area p5–p95 30–150 m², median 66 m²; room count p5–p95 4–16, median 8, max 29.**
- 10 cm/px keeps 99.0 % of floors (8 cm/px: 96.0 %; 12 cm/px: 99.5 %).
- Build takes about 1 minute on one core; cache 24 MB (mask PNGs, `index.csv`, `skipped.csv`, `meta.json`).
- Area normalization bounds (train split): **6.5144–271.9905 m²**.
- Training augmentation: random flips and 90° rotations (all 8 symmetries of the square, uniform).

**Leakage audit (29 Nov 2026, measured).** Nearest training floor by 3-channel IoU over the 8 symmetries:

| Split | Floors | Median IoU | p90 | IoU ≥ 0.90 | ≥ 0.95 | ≥ 0.98 |
|---|---|---|---|---|---|---|
| Train, leave-one-out (reference) | 493 | 0.646 | 0.755 | 1.4 % | 0.8 % | 0.2 % |
| Validation | 493 | 0.634 | 0.747 | 1.6 % | 1.2 % | 1.0 % |
| Test | 504 | 0.634 | 0.754 | 2.8 % | 1.4 % | 0.6 % |

- **7 exact cross-split duplicates** (byte-identical masks; the same drawing submitted under two plan IDs): 4 in validation, 3 in test. The plan-level split cannot detect them.
- Near-duplicates are common inside the training set too (1.4 % at IoU ≥ 0.90).
- 8 validation floors at IoU ≥ 0.90 were flagged; results are reported on all 493 floors and on the 485 unflagged floors. Duplicates were reported, not removed, to keep the course's split definition.

## A4. Model

- **Diffusers `UNet2DConditionModel`**, 3 → 3 channels, blocks **64 → 128 → 256 → 512** (256 → 32 px), 2 ResNet layers per block, **61.6 M parameters** (exact: 61,606,531).
- **Cross-attention only in the 512-channel bottleneck** (mid block, 32×32, 8 heads × 64). *The constraints influence the image only at the lowest resolution.* This is a likely contributor to weak room-count control (see B).
- **Constraint encoder:** `[area, room_count]` → **two 512-d tokens** (area: Fourier features + MLP; room count: learned embedding). Each token has a learned **null token**.
- **Classifier-free guidance:** with p = 0.1 the whole constraint vector is replaced by the null tokens during training.
- Pixel-space diffusion (latent diffusion with a photo VAE was rejected because it can blur thin walls and doors).

## A5. Training (measured)

- **DDPM, 1,000 timesteps, cosine noise schedule, ε-prediction, MSE loss.**
- **AdamW, LR 1e-4, 500 warmup steps, gradient clip 1.0.**
- **50,000 steps at batch 16**, FP16 mixed precision, gradient checkpointing.
- **EMA 0.9999** (with warmup); EMA weights used for sampling.
- Full-state checkpoints every 1,000 steps (newest 3 kept, about 1 GB each); `train_log.csv`; `config.json` and `model_config.json` (architecture, area bounds, scale) next to the weights.
- Graceful stop: a `STOP` file in the run folder makes the trainer save a checkpoint and exit.
- **Hardware:** the laptop (Apple M2, 8 GB) cannot train it (exceeds the 9 GiB MPS limit even at batch 8, fp32). Trained on a **free Google Colab T4** at about **2.6 s/step**, about **36–39 GPU-hours** over several sessions, finished **28 Oct 2026**. Final training loss about 0.0005.
- Kaggle was tried first and abandoned: dataset mounts delivered only part of the 6,114 bundle files, draft sessions dropped runs, and GPU commits sat queued.

## A6. Sampling and the speckle diagnosis (28–29 Oct, measured)

**Symptom:** the first samples (DDIM 50 steps, guidance 7.5) were speckled and missed their constraints.

**Step 1: the weights were healthy.** ε-MSE at fixed timesteps on 32 real floors per split:

| t | EMA train | EMA val | raw train | raw val |
|---|---|---|---|---|
| 10 | 0.00181 | 0.00193 | 0.00465 | 0.00462 |
| 100 | 0.00021 | 0.00023 | 0.00054 | 0.00054 |
| 500 | 0.00025 | 0.00028 | 0.00033 | 0.00036 |
| 950 | 0.00031 | 0.00030 | 0.00035 | 0.00033 |

Train ≈ val (no overfitting); EMA better than raw. A real floor noised to t = 100–300 and denoised back returned with 0.00 % pixel error.

**Step 2: the cause.** `DDIMScheduler` defaults to **"leading" spacing**, which starts 50-step sampling at **t = 980**. The cosine schedule still leaves about 3 % of the image in x_t there, which the network always saw during training; pure noise has none. Starting at t = 999 (**"trailing"** spacing) removed most speckle; **ancestral DDPM removed it almost completely**. Guidance was not the cause (guidance 0 and 1 were just as speckled).

| Sampler | Isolated pixels % (walls / rooms / doors), real plans = 0 |
|---|---|
| DDIM 50, leading (old default) | 27.6 / 14.8 / 34.7 |
| DDIM 50, trailing | 1.4 / 0.2 / 20.8 |
| DDPM 1000 | 0.7 / 0.0 / 4.7 |

**Step 3: sweep on 16 validation floors** (each floor's own area and room count as the request):

| Setting | Median area error | Rooms exact | ±1 | VALID | corr(asked, got) area / rooms |
|---|---|---|---|---|---|
| DDIM 50, g1 | 35.8 % | 6.2 % | 25.0 % | 12.5 % | |
| DDIM 50, g3 | 33.8 % | 12.5 % | 12.5 % | 37.5 % | |
| DDIM 250, g1 | 29.1 % | 18.8 % | 18.8 % | 18.8 % | |
| **DDPM 100, g1 (selected)** | **22.8 %** | 0.0 % | 6.2 % | 50.0 % | **0.88 / 0.31** |
| DDPM 100, g2 | 27.3 % | 6.2 % | 6.2 % | 50.0 % | 0.91 / 0.43 |
| DDPM 100, g3 | 37.2 % | 6.2 % | 6.2 % | 37.5 % | 0.92 / 0.48 |

- DDIM keeps speckle at any step count. Higher guidance raises the correlations but makes large plans overshoot (102 → 196 m² at g3), so guidance 1 is best.
- Small requests (20–45 m²) sometimes collapse to 0–7 m².
- DDPM 100 at g1: about 10 s per plan on a T4 (batch 8). **No setting met any target.**

**Step 4: best-of-8** (DDPM 100, g1, 8 candidates per request, 16 requests):

| | Area ≤ 10 % | Rooms exact | Rooms ±1 | VALID | All three |
|---|---|---|---|---|---|
| Per plan (128 candidates) | 23 % | 5 % | 11 % | 40 % | 4 % |
| pass@1 | 31 % | 0 % | 6 % | 50 % | 0 % |
| pass@4 | 69 % | 19 % | 31 % | 88 % | 12 % |
| pass@8 | 94 % | 38 % | 56 % | **100 %** | 25 % |

Read-back room counts are wide and **mostly above the request** (asked 7 → 8–52; asked 12 → 14–60; one 20 m² request gave 243 regions), with a tail of near-empty plans.

**Selected configuration for all later evaluations:** DDPM, 100 steps, trailing spacing, guidance 1, seed = batch index, batches of 8.

## A7. Reader, validator and 3D (measured)

**Reader** (`topology.py`): room regions = 4-connected components of (channel 1 minus walls). Area = pixels + half the boundary pixels. Adjacency: rooms share a wall ≥ 0.5 m or an open boundary; access: that wall has a door/window. On **122 real floors**: count exact **91 %**, within ±1 **100 %**; area ratio median **0.994** (p5–p95 0.976–1.008); about 5 ms per floor.

**Validator** (`validator.py`), VALID = all pass:
1. **Topology:** every room reachable from the largest room through adjacency (BFS).
2. **Code compliance:** at least **1 room ≥ 8 m²** (per plan).
3. **Structure:** no room pixel whose clear span between walls exceeds **10 m** in both row and column.

Measured on **997 real val+test floors** (all built, so every flag is a false alarm or a strict rule):

| Check | Real floors flagged |
|---|---|
| Topology (adjacency) | 6.7 % (detached sheds/garages on the same floor, slivers) |
| Topology with door access (optional) | about 23 % (closets with no annotated door) |
| 8 m² for every room (original spec) | 98.2 % (55 % of real rooms are under 8 m², median 3.4 m²) |
| **≥ 1 room of 8 m² (adopted)** | **0.6 %** |
| Span > 10 m | 6.1 % (4.6 % annotation gaps / open spaces, 1.5 % true long spans) |
| **All checks (VALID)** | **87.2 % pass** |

The per-plan 8 m² rule was adopted because the mask has no room types and size cannot separate rooms from service spaces (entries, utility and storage span 5–15 m² like bedrooms). **Per-room code checks need room types in the representation.**

**3D** (`mesh_generator.py`): walls minus openings → disjoint rectangles → trimesh boxes 2.8 m tall; openings up to 2.1 m with a lintel; `.obj` export. **Watertight on 100 % of 122 real floors.** Windows get no sill because channel 2 cannot tell doors from windows.

## A8. Reference conditions on real floors (16 requests, measured)

| Condition | Area error | Area ≤ 10 % | Rooms exact | ±1 | VALID | corr area / rooms |
|---|---|---|---|---|---|---|
| Requested floor itself (reader ceiling) | 0.8 % | 100 % | 81.2 % | 100 % | 100 % | 1.00 / 0.99 |
| Random real training floor (ignores request) | 46.0 % | 9.0 % | 7.2 % | 25.2 % | 86.2 % | −0.07 / −0.04 |
| **Nearest real training floor** (same room count, closest area) | **0.3 %** | 100 % | 93.8 % | 100 % | 100 % | 1.00 / 1.00 |

**Key observation: a simple retrieval baseline (pick the training floor with the same room count and closest area) almost perfectly satisfies both constraints.** Any v2 generator must justify itself against this baseline (novelty, variety, flexibility), not only against random floors.

## A9. Main result: all 493 validation floors (30 Nov 2026, measured)

| Measure | Model | Random real floor | Real floor itself | Target |
|---|---|---|---|---|
| Median area error | **36.1 %** | — | — | ≤ 10 % |
| Area within 10 % | **18.3 %** | 11.4 % | 99.0 % | — |
| Rooms exact | **3.9 %** [2.5–5.9] | 9.4 % | — | ≥ 40 % |
| Rooms ±1 | **10.8 %** [8.3–13.8] | 26.3 % | — | ≥ 80 % |
| VALID | **33.5 %** [29.4–37.7] | 88.9 % | 86.4 % | ≥ 70 % |
| Collapsed (< 20 % of requested area) | 91 / 493 | | | |

Intervals are 95 % Wilson. Unflagged floors (485) give almost identical numbers.

**The 16-floor sweep was too optimistic:** median area error 22.8 % on 16 floors became 36.1 % on 493.

**Memorization check:** nearest training floor IoU over 8 symmetries. Generated median **0.371** vs real validation **0.634**; none ≥ 0.90. **No copying.**

**Acceptance summary:**

| ID | Result | Verdict |
|---|---|---|
| PR1 | 3.9 % / 10.8 % (best of 8: 38 % / 56 % of requests) | Not met |
| PR2 | 36.1 % (best of 8: area match for 94 % of requests) | Not met |
| PR3 | Better than random on area, worse on rooms; controls with the model not run | Not assessed |
| PR4 | KID not measured | Not assessed |
| PR5 | 33.5 % (best of 8: 100 % of requests) | Not met |
| PR6 | 13.7 s (50-step DDIM ONNX export); 19.7 s end to end with trained weights; selected 100-step DDPM on the laptop not measured (estimate 27 s) | Met for the export |
| PR7 | 100 % on real floors; generated plans not systematically meshed | Met on real floors |
| PR8 | 50,000 steps, about 36–39 GPU-hours | Met |

## A10. Fine-tune experiment (stage 4)

**Idea:** add a second conditioning route: constraint embeddings added to the **time embedding**, so they modulate every ResNet block at every resolution (not only the 32×32 bottleneck). New layers: +330,240 parameters (total 61,936,771).

**Settings:** initialized from the baseline EMA; `--time-conditioning`, LR 5e-5, cosine schedule, 200 warmup steps, **new-layer LR ×20**, batch 16, fp16, 10,000 steps. Finished 9 Dec 2026 (final loss 0.000307, about 2.49 s/step).

**Pre-registered rule:** adopt only if the candidate's Wilson interval for rooms exact or rooms ±1 lies **entirely above** the baseline's, and the generated median nearest-neighbour IoU ≤ real median + 0.05.

**Result at checkpoint 2,000** (same 493 floors, same seeds; paired):

| Measure | Baseline | FT @2,000 | Only FT / only base | McNemar exact p |
|---|---|---|---|---|
| Rooms exact | 19 (3.9 %) | 11 (2.2 %) | 7 / 15 | 0.134 |
| Rooms ±1 | 53 (10.8 %) | 41 (8.3 %) | 21 / 33 | 0.134 |
| Area ≤ 10 % | 90 (18.3 %) | 85 (17.2 %) | 32 / 37 | 0.63 |
| VALID | 165 (33.5 %) | 138 (28.0 %) | 20 / 47 | **0.0013** |

Other FT numbers: median area error 38.6 %; collapsed 82/493; isolated pixels 1.5 / 0.4 / 4.8 %; **corr(asked, got) area 0.18, rooms −0.01** on 493 floors (vs 0.88 / 0.31 on the 16-floor sweep for the baseline, a different sample). Memorization clean (0.389 vs 0.634).

**Verdict: not adopted.** **The final 10,000-step weights have not been evaluated** (an 80-minute Colab run with the existing notebook).

## A11. Deployment (measured)

- Export: EMA → ONNX (opset 17, fixed batch 2 = one CFG step, since Core ML needs static shapes) → FP16 (float32 I/O). Fixed a converter Cast bug. Trained export vs PyTorch: max difference 0.0143 on outputs up to 4.90 (**0.29 %** of the range).
- Speed on the M2 (50 DDIM steps with CFG): **Core ML ML Program (CPU+GPU) 13.7 s**; CPU FP16 about 218 s; Neural Engine 18.6 s/step; Core ML FP32 default 66.9 s/step. The speedup comes from running FP16 on the GPU via Core ML.
- Gradio app: sliders, sampling options, 2D plan, validator verdict, `.obj` 3D viewer, timing; `--share` gives a temporary public link. Demo run: 80 m², 4 rooms → 92 m², 11 rooms, VALID, 13.9 s; an earlier run gave 128 m², 10 rooms, VALID, 19.7 s. **The same seed did not reproduce the same plan across runs.**

## A12. Issues log (what went wrong and how it was fixed)

| ID | Issue | Cause | Fix | Status |
|---|---|---|---|---|
| I1 | Laptop cannot train | 8 GB M2 exceeds MPS limit | Colab T4 | Closed |
| I2 | Kaggle lost training progress | Partial dataset mounts, dropped sessions | Moved to Colab with Drive checkpoints | Closed |
| I3 | Resume restored EMA on the CPU | Bug in `train.py` | Fixed | Closed |
| I4 | Colab's `torchao` incompatible | Preinstalled package | Uninstalled in the notebook | Closed |
| I5 | "Run all" overwrote the final weights with a 680-byte file | Trainer writes final files even with 0 steps left | Rebuilt from checkpoint-50000 | **Root cause still in the code** |
| I6 | Trained weights not on the laptop | Drive-only storage | Copied 6 Dec, exported | Closed |
| — | Speckled samples | DDIM "leading" spacing starts at t = 980 | DDPM 100 trailing | Closed |
| — | Fine-tune resume crashed | 447 null bytes in `train_log.csv` after a disconnect | Stripped NULs and rows > 2,000, resumed | Closed; logging not hardened |
| — | Test-split evaluation crashed | Drive code bundle older than local code (`timestep_spacing` missing) | Not rerun before the deadline | **Open** |
| — | No version control until the end | Process | Repo created 10 Dec | Closed late |
| — | Same seed gave different plans in the app | Seed handling / nondeterminism not checked | — | **Open** |

## A13. What was never done
- KID/FID realism (PR4); controls with the model (unconditional, shuffled constraints) for PR3.
- Test-split (504 floors) evaluation; final fine-tune weights evaluation.
- Meshing and graph statistics for generated plans.
- Fewer-step samplers (DPM-Solver++) and validity-guided rejection sampling in the app.

---

# B. DIAGNOSIS: WHY V1 FELL SHORT

1. **Wrong output representation for the goal.** The model draws pixels; "a room" exists only after a reader finds connected regions. It fragments rooms into small regions (13 of 16 sweep plans read back *more* rooms than requested; up to 243 regions). Room count cannot be controlled precisely when it is an emergent property of pixels.
2. **Conditioning reaches the network too weakly.** Two tokens, read by cross-attention only at the 32×32 bottleneck. Room count correlation was 0.31 (16 floors) and −0.01 for the fine-tune on 493 floors.
3. **The loss ignores the constraints.** ε-prediction MSE rewards pixel accuracy; nothing penalizes a wrong room count or area directly.
4. **Area is not enforced either.** Median area error 36 %, and small requests collapse (91/493 plans under 20 % of the requested area).
5. **Small, noisy, single-market data.** 5,092 training floors, near-duplicates, annotation gaps, likely Finnish only.
6. **The fine-tune did not touch the cause.** It moved the same two numbers to more layers; the pixel representation and the loss stayed the same.
7. **Evaluation came late.** 50,000 steps (about 37 GPU-hours) were spent before any constraint metric was measured; the 16-floor sweep misled; the full evaluation happened a month after training.
8. **A strong simple baseline existed and was not used as the bar.** Retrieval of the nearest real floor already gives 0.3 % area error and 94 % exact room count.

---


# C. VERSION 2: DESIGN PLAN (revised after two external reviews)

*Revision 22 Dec 2026. This section merges reviews from Gemini and ChatGPT. Every point is marked **Decided**, **Proposed** (not yet tested) or **Open** (still to resolve). Nothing in this section has been implemented or measured yet.*

## C1. Positioning

**Decided.** Exact area and room count can be enforced algorithmically, and nearest-floor retrieval already satisfies them on real floors (A8). v2's contribution is therefore **a controllable, diverse residential layout generator** that:
1. satisfies area and room count as reliably as retrieval;
2. produces **novel and varied** layouts (not copies; different alternatives for the same request);
3. supports **control that retrieval cannot provide**: room types ("2 bedrooms, no dining room"), adjacencies ("kitchen next to living"), and partial editing (fix some rooms, regenerate the rest).

## C2. Targets (Proposed; to be confirmed after G0)

| Measure | Target | Note |
|---|---|---|
| Room count exact (valid rooms only) | ≥ 99 % | A degenerate, tiny or contained polygon does not count as a room |
| Interior area within 2 % of request | ≥ 99 % | Area definition in C4 |
| **Request fulfilment rate** | Reported, target ≥ 90 % | Share of requests that yield an accepted plan within a fixed number of attempts; the 99 % figures are only meaningful next to it |
| VALID (multi-level, C8) | ≥ 70 % at G4, ≥ 80 % final | Real floors: 87.2 % on v1 rules |
| Raw (pre-repair) geometric validity | Reported | Post-processing must not hide a broken model |
| Memorization | Generated median NN-IoU ≤ real median + 0.05 | As in v1 |
| Latency | ≤ 30 s per plan on the laptop | |

All thresholds are fixed before each gate runs. They are targets, not evidence that the architecture can reach them.

## C3. Architecture (Proposed)

```
User input: area A + room count N (+ optional room types, adjacencies)
   │
   ▼
1. Room program (empirical sampler, no neural network at first)
   P(T1..TN | A, N): room types from similar real floors
   P(S1..SN | T, A): target room areas
   │
   ▼
2. Adjacency graph (simple data-driven sampling at first)
   which rooms connect, where the entrance is
   │
   ▼
3. Geometry diffusion (the main learned component)
   exterior boundary + room regions with shared boundaries
   │
   ▼
4. Constrained geometry processing
   snap, close gaps/overlaps, adjust to area A, add walls and doors at fixed real sizes
   │
   ▼
5. Multi-level validation (geometry, topology, architecture, code, area)
   │
   ▼
Output: 2D plan + validation report + 3D model
```

**Decided:** only stage 3 is a neural network in the first version. Stages 1 and 2 start as empirical samplers and become models only if they measurably limit the results.

**Key difference from HouseDiffusion (Decided to design explicitly):** HouseDiffusion generates geometry **given a room graph and an exterior boundary**. v2 starts from only (A, N), so stages 1 and 2 (room program and adjacency) and the exterior boundary must be designed and evaluated in their own right, not assumed.

## C4. Area definition (Decided)

A_floor = Σᵢ A_interior,i : the sum of usable interior room areas, **excluding walls and outdoor space**. This matches v1 (room-channel area, D5 room definition). Area is measured again **after** walls and doors are built.

## C5. Geometry representation (Decided: staged; Open: final form)

**Decided progression**, each step only if the previous one works:
1. Axis-aligned rectangles (bounding boxes).
2. Rectangles with shared boundaries.
3. L-shaped rooms.
4. General orthogonal polygons.
5. Arbitrary polygons only if the data needs them.

**Decided:** generate a **complete layout**, not N independent polygons: an explicit **exterior boundary**, room regions that tile it, shared boundaries between rooms, and adjacency relations. Independent polygons can overlap, leave gaps or float apart.

**Open:** the exact parameterization of shared boundaries (a planar partition / graph of walls, or rooms plus a repair step) is decided after Investigation 3 (C11).

## C6. Area adjustment (Decided)

Scaling is a **constrained** operation, not an unconditional final step:
1. Generate geometry; measure interior areas.
2. Adjust room geometry to reach A: uniform scaling s = √(A_requested / A_generated) first; later possibly a constrained optimizer that changes individual room dimensions while keeping shared boundaries and adjacency.
3. **Scale only room geometry.** Walls (e.g. 15 cm exterior, 10–12 cm interior) and doors (e.g. 80–90 cm) are added afterwards at fixed real sizes.
4. Check **type-specific minimum dimensions** (shortest side): proposed hallway ≥ 0.9 m, bath ≥ 1.2 m, bedroom ≥ 2.1 m; plus aspect-ratio limits (no "spaghetti rooms").
5. Recompute areas after walls and doors; reject if requirements fail; **report the rejection rate**.

## C7. Room program sampler (Decided for v2.0)

1. Find real training floors with the same N and the closest A (log scale); sample one floor's room-type multiset.
2. Sample room area fractions for that multiset (empirical or Dirichlet), multiply by A.
3. **Required check:** generated room-type frequencies and room-size distributions match held-out real floors.

## C8. Validation levels (Decided)

The single v1 VALID verdict is split into separate, separately reported levels:

| Level | Checks |
|---|---|
| Geometric | Valid polygons (`shapely.is_valid`), no self-intersection, overlap area, gap area, every room ≥ minimum area, no room contained in another |
| Topological | Every room reachable; doors on shared edges; entrance on the exterior boundary |
| Architectural plausibility | Room-type sizes and aspect ratios vs real distributions; plausible circulation (e.g. bedrooms not only reachable through other bedrooms) |
| Code compliance | v1 rules (≥ 1 room ≥ 8 m², spans ≤ 10 m) and, with room types, per-room rules (e.g. bedrooms ≥ 8 m²) |
| Constraints | Area within 2 %, room count exact (valid rooms only) |

## C9. Data plan (Decided)

1. **CubiCasa5K first**, alone, through G4: same floors, same split and same leakage flags as v1, so v1 and v2 are directly comparable.
2. **ResPlan second**, only if G4 shows data starvation (overfitting, weak realism). Its repository describes about 17,000 plans, metric-scale vector geometry, room categories and connectivity graphs; **these claims and its license must be verified from the original source first** (reviews disagreed on the license and on its regional scope).
3. **RPLAN** mainly as a literature reference (HouseDiffusion uses it); raster format and access by request.
4. MSD and others only for a specific, identified gap.
5. One **internal schema** for all sources, a **dataset_id** token (with CFG dropout), cross-dataset leakage audit, and evaluation **only on CubiCasa5K** validation/test.
6. **Open:** cross-dataset transfer can degrade results; adding data is kept only if a paired comparison on the same validation floors shows it helps.

## C10. Evaluation plan (Decided)

**Metrics:** request fulfilment rate; rejection rate; area error and within 2 % / 10 %; rooms exact (valid rooms); each validation level of C8; raw vs repaired metrics and the amount of geometric change made by repair; overlap and gap area; adjacency accuracy (requested adjacencies sharing a wall ≥ 0.5 m); room aspect-ratio and shape-complexity distributions; diversity (pairwise IoU across 8 seeds for the same request); novelty (nearest-neighbour IoU to the training set); latency.

**Realism:** KID on consistently rasterized plans **plus** geometric, graph-structure and human (visual) evaluation; KID is not the only realism measure.

**Baselines:** (1) nearest real floor (retrieval); (2) retrieval + geometric edit; (3) random real floor; (4) v1; (5) v2 unconditional; (6) v2 conditioned. Shuffled-constraint control for v2.

**Statistics:** Wilson intervals; McNemar on paired comparisons (same floors, same seeds); decision rules written before each comparison. Pilot decisions on ≥ 200 floors; **final numbers on all 493 validation floors**; one test-split run at the very end.

**Logging rule:** raw and repaired outputs are both saved and evaluated for every sample, on 20 fixed validation floors visualized side by side at every checkpoint.

## C11. Work plan and gates

**Before any GPU training (Decided):**
- **Investigation 1:** CubiCasa polygon → mask → v1 reader round trip (gate G1).
- **Investigation 2:** ResPlan audit: real geometry, taxonomy, license, compatibility with CubiCasa.
- **Investigation 3:** a deterministic (non-learned) rectangle-based layout generator, to test geometric validity, area adjustment and the validator before adding diffusion.

| Gate | Content | Pass rule (Proposed) |
|---|---|---|
| G0 | Literature and dataset audit | Reference table of HouseDiffusion / House-GAN++ results and datasets; licenses verified from original sources |
| G1 | Polygon round trip, annotation integrity | Room count correct ≥ 95 % of floors, area within 2 % ≥ 98 %, VALID ≈ v1 real-floor rate |
| G2 | Baselines: retrieval, retrieval + edit, random, simple geometric generator | Implemented and measured on all v2 metrics |
| G3 | Overfit 100 floors | Reproduction IoU ≥ 0.9; `shapely` invalid polygons < 5 % (else simplify the parameterization) |
| G4 | Pilot, about 10 % of budget, ≥ 200 validation floors | C2 targets on **raw and repaired** outputs, fulfilment rate reported, overlap/gap below tolerance, visual review of 50 plans |
| G5 | Full training → all 493 validation floors → one test run | Pre-registered comparison against every baseline |

**Training-time monitoring:** overlap ratio, disconnected rate, invalid polygon rate and constraint metrics on a small fixed set every 500 steps.

## C12. Engineering rules (Decided, from the v1 issues)

| v1 problem | v2 rule |
|---|---|
| No git until the end; Drive bundle drifted from local code | Git from day one; every Colab run checks out a commit hash and logs it |
| "Run all" overwrote weights (I5) | Never overwrite weight files; new names; checksums; fix the trainer bug with a test |
| Null bytes broke resume | Append-safe logging (flush + fsync, validated on resume) |
| Evaluation a month after training | Constraint and geometry metrics logged during training |
| Default sampler settings caused speckle | Sampler and step count chosen by a measured sweep |
| 16-floor results misled | Decisions on ≥ 200 floors; final numbers on all 493 |
| Same seed, different plan | Determinism test (fixed seed → same output on the same device) |
| Fine-tune judged at an early checkpoint | Evaluate the final and the best checkpoint by a pre-registered rule |
| KID, controls and test split never done | Built into the evaluation script from the start |

## C13. Risks

| Risk | Mitigation |
|---|---|
| Polygon soup (overlaps, gaps, floating rooms) | Shared-boundary representation; overlap/gap metrics during training |
| Degenerate polygons (self-intersection, slivers) | `shapely` validity checks; simpler parameterization if > 5 % invalid |
| Post-processing hides a broken model | Raw vs repaired metrics mandatory |
| Area adjustment breaks room sizes | Type-specific minimum dimensions; constrained adjustment; rejection rate reported |
| Geometrically valid but architecturally nonsensical | Separate plausibility level (C8) and visual review |
| Implausible room programs | Empirical sampler checked against real distributions |
| Dataset domain mismatch | CubiCasa-only first; paired test before keeping extra data |
| Small data for a transformer | Augmentation; ResPlan if G4 shows starvation; smaller model |
| Wins on constraints but loses on realism to retrieval | Report KID, structure and diversity honestly |

## C14. Review decisions (Gemini and ChatGPT, 22 Dec 2026)

| Recommendation | Source | Decision |
|---|---|---|
| V-A (vector), rectangles before L-shapes | Both | Adopted (C5) |
| Don't scale walls and doors; type-specific minimum dimensions | Both | Adopted (C6) |
| Empirical room-program sampler | Both | Adopted (C7) |
| CubiCasa first, ResPlan second | Both | Adopted (C9) |
| Report rejection rate; raw vs repaired metrics | Both | Adopted (C2, C10) |
| Beat retrieval on diversity and control | Both | Adopted (C1) |
| Explicit area definition | Claude, ChatGPT | Adopted (C4) |
| Shared-boundary layout instead of independent polygons; explicit exterior boundary | ChatGPT | Adopted (C5), parameterization Open |
| Exact count = valid rooms only; request fulfilment rate | ChatGPT | Adopted (C2) |
| Multi-level validation | ChatGPT | Adopted (C8) |
| Retrieval + edit baseline | ChatGPT | Adopted (C10) |
| KID not the only realism metric | ChatGPT | Adopted (C10) |
| Investigations 1–3 before GPU work | ChatGPT | Adopted (C11) |
| Evaluate the final 10,000-step v1 fine-tune | Gemini: skip; ChatGPT: optional | **Optional v1 closure experiment**; does not affect v2 |
| License claims about ResPlan, RPLAN, MSD | Both (they disagree) | **Unverified** until checked at the original source |

# D. OPEN QUESTIONS (remaining)

1. How exactly should shared boundaries be represented (planar partition / wall graph vs rooms plus repair)?
2. How should the exterior boundary be generated from only (A, N): sampled from real floors, or generated?
3. Is uniform scaling enough, or is a constrained per-room optimizer needed from the start?
4. Which room-type grouping (about 10–12 groups) best balances realism and data per class?
5. What minimum dimensions and aspect ratios per room type are defensible (building codes vs data percentiles)?
6. How should the adjacency sampler handle requests whose room program has few similar real floors?
7. Does ResPlan help or hurt on CubiCasa validation floors (to be measured, not assumed)?
8. Is a learned graph generator needed, or does empirical sampling suffice?
