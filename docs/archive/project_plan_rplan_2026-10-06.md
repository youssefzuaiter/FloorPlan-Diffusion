# Project Plan: Constraint-Conditioned Floor Plan Diffusion

**Goal:** A diffusion model that takes architectural constraints (building type, area,
room program, style) through cross-attention and generates 256×256 floor plan images.
Each generated plan is vectorized, validated against structural and code rules, and
extruded into a 3D mesh.

**Stack:** PyTorch, Hugging Face Diffusers, Accelerate, OpenCV, trimesh, Gradio. Python 3.12.

```
constraints ──► Constraint Encoder ──► tokens ──┐
                                                ▼ (cross-attention)
noise ──► UNet2DConditionModel + scheduler ──► 256×256 semantic plan image
                                                │
             ┌──────────────────────────────────┘
             ▼
  decode palette ─► vectorize (rooms, walls, doors) ─► validate ─► extrude ─► .glb
```

---

## Cross-cutting design decisions (to settle in Phase 1)

| ID | Decision | Default proposal | Why it matters |
|----|----------|------------------|----------------|
| D1 | Image representation | Semantic map: one fixed RGB color per class (room types, wall, door, window, exterior), decoded by nearest-palette snapping | Clean class boundaries make Phase 4 vectorization feasible. Raw drawings would not. |
| D2 | Metric scale | Fixed scale, e.g. 0.1 m/px (256 px = 25.6 m). Plans that do not fit are excluded or tiled. | If every plan is resized to fill the canvas, the image no longer encodes absolute area, so the area constraint can't be learned or checked. |
| D3 | Pixel vs. latent diffusion | Pixel-space baseline first. Try latent diffusion with a pretrained VAE only if throughput is the bottleneck. | VAEs trained on photos can blur thin walls and doors. Measure before switching. |
| D4 | Constraint encoding | Structured tokens (below), not a text encoder | The constraints are structured, so a learned encoder avoids a CLIP dependency and keeps every attribute controllable. |
| D5 | Compute | Local Apple Silicon (MPS) for development. Free cloud GPU (Kaggle, Colab free tier) for full training runs. | See the compute note at the end. |

**Constraint encoder (D4):** each attribute becomes one token of width `cross_attention_dim`:
- `building_type`, `style` → `nn.Embedding`
- `area` → Fourier features of normalized log-area → MLP
- room program → one token per room type: type embedding + count embedding

Each token is independently replaced by a learned null token with probability p≈0.1
during training. This gives classifier-free guidance (CFG) and lets users specify only
some of the constraints at inference.

---

## Phase 1 — Data Pipeline

**Objective:** a reproducible dataset of `(semantic plan image, constraint vector)` pairs.

- Candidate sources (check each license and access terms before downloading):
  - **RPLAN**: ~80k residential plans; access is by request form, for academic use.
  - **CubiCasa5K**: 5k annotated plans, CC BY-NC 4.0.
  - **Modified Swiss Dwellings (MSD)**: building-scale residential plans.
- Parsers → canonical intermediate format (polygons per room + wall/door/window geometry)
  → rasterizer at fixed scale (D2) → 256×256 PNG + JSON metadata.
- Derive constraint labels: area from polygons, room counts per type, building type, style.
- Deterministic train/val/test splits in `data/splits/`, stored as file lists with a seed.
- Augmentation: 90° rotations and flips only. These keep the plan geometry valid; other augmentations may not.

**Deliverables:** `src/data/` (parsers, rasterizer, `Dataset`), dataset statistics notebook.
**Exit criteria:** round-trip test (polygons → raster → decoded classes) at ≥99% pixel
agreement; label distributions documented; dataloader throughput measured.

**Risk R1:** the public datasets are almost entirely *residential apartments* and carry
no `style` label. `building_type` and `style` need a defined source. Options: derive
them from typology heuristics (open-plan vs. corridor, compact vs. linear), restrict
building type to residential sub-types, or hand-label a subset. This must be decided
before Phase 3. Otherwise those two tokens are conditioned on noise.

## Phase 2 — Baseline Model

**Objective:** an unconditional DDPM that produces plausible plans.

- `diffusers.UNet2DModel` + `DDPMScheduler`, trained with `accelerate`.
- Progressive resolution: get a working pipeline at 64×64, then 128, then 256.
- EMA weights, cosine noise schedule, checkpointing to `outputs/checkpoints/`.

**Deliverables:** `src/models/`, `scripts/train.py`, `scripts/sample.py`, `configs/baseline.yaml`.
**Exit criteria:** samples decode to valid palette classes; FID/KID measured on the val
split as the reference number for all later phases.

## Phase 3 — Constraint Conditioning + CFG

**Objective:** generation that follows the requested constraints.

- Switch to `UNet2DConditionModel`; constraint encoder (D4) supplies `encoder_hidden_states`.
- CFG via per-token condition dropout; sweep the guidance scale.
- Constraint-satisfaction metrics computed on decoded samples:
  - room-count accuracy per room type
  - relative area error (enabled by D2)
  - building-type / style agreement (needs an auxiliary classifier; see R1)

**Exit criteria:** constraint metrics clearly beat an unconditional / shuffled-condition
control, with only a bounded FID cost relative to Phase 2. Set the thresholds before the run.

## Phase 4 — Topology Extraction + 3D

**Objective:** generated raster → clean vector plan → 3D mesh.

- Per-class masks → morphological cleanup → `cv2.findContours` + `approxPolyDP` → room polygons.
- Wall extraction → wall graph; door positions → room adjacency / access graph.
- Extrude walls (configurable height and thickness), add floor slab; export `.glb`/`.obj` via trimesh.

**Deliverables:** `src/geometry/`. **Exit criteria:** watertight meshes for ≥ a set
percentage of decoded samples; failure cases categorized.

## Phase 5 — Validation (Structural / Code Compliance)

**Objective:** a rule engine that screens each plan and explains every failure.

- Rules live in `configs/rules/*.yaml`, each with a cited source clause. Pick one
  reference code to start with (e.g. Turkish *Planlı Alanlar İmar Yönetmeliği*, or IRC/IBC).
- Check families:
  - **Geometric:** closed rooms, minimum room area and dimensions.
  - **Circulation:** every room reachable through doors; entrance exists.
  - **Habitability:** exterior window for habitable rooms; wet-area adjacency.
  - **Structural heuristics:** maximum clear span without a bearing wall; wall continuity.
- Report = per-rule pass/fail + offending geometry, overlaid on the plan.

**Scope note:** this is rule-based screening of a 2D plan, not structural analysis or
certification. Real structural compliance needs loads, materials, and an engineer.
**Exit criteria:** rule engine unit-tested on hand-made pass/fail fixtures; validity
rate reported for dataset plans (sanity check) vs. generated plans.

## Phase 6 — Optimization + UI

- Faster sampling: DPM-Solver++ / DDIM at 20–50 steps vs. 1000-step DDPM. Measure the quality trade-off.
- Mixed precision, `torch.compile` where supported, batch sampling.
- Optional: validation-guided rejection sampling (generate N, return the best-scoring plan).
- Gradio app in `app/`: constraint inputs → plan image + validation report + `gr.Model3D` viewer.

**Exit criteria:** end-to-end latency per plan measured on the target hardware; app runs locally.

## Phase 7 — Documentation

- README (setup, data acquisition, training, inference), model card (data, limits,
  biases from R1), experiment log with configs and seeds, final report with metric tables
  across phases.

---

## Dependencies to add later (not in `requirements.txt` yet)

| Phase | Package | Purpose |
|-------|---------|---------|
| 2 | `torchmetrics[image]` or `clean-fid` | FID/KID |
| 4 | `shapely`, `mapbox-earcut` | Polygon ops; triangulation for `trimesh.creation.extrude_polygon` |
| 4–5 | `networkx` | Room adjacency / access graphs |
| any | `pyyaml` | Configs and rule files |
| optional | `transformers` | Only if free-text prompts are added on top of the structured constraints |

## Compute note

All of this is free unless you choose otherwise:
- **Local MPS (free):** fine for Phases 1, 4–7 and for the 64/128 px stages of Phase 2. Run long
  local jobs at low priority.
- **Free cloud GPU:** Kaggle notebooks (weekly GPU quota) and Colab free tier (session limits).
  Probably sufficient for 256 px training with checkpoint/resume.
- **Paid (only if the free tiers are too slow):** Colab Pro or hourly GPU rentals.
