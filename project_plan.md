# Project Plan: Constraint-Conditioned Floor Plan Diffusion

**Goal:** A diffusion model that takes architectural constraints (**total area** and
**room count**) through cross-attention and generates 256×256 floor plan layouts.
Ground truth is **CubiCasa5K**. Each generated plan is vectorized, validated, and
extruded into a 3D mesh.

**Stack:** PyTorch, Hugging Face Diffusers, Accelerate, OpenCV, BeautifulSoup + lxml (SVG
parsing), trimesh, Gradio. Python 3.12 in `.venv/`, versions pinned in `requirements.txt`.

```
constraints (area, room count) ──► Constraint Encoder ──► tokens ──┐
                                                                   ▼ (cross-attention)
noise ──► UNet2DConditionModel + scheduler ──► 256×256 semantic plan image
                                                   │
             ┌─────────────────────────────────────┘
             ▼
  decode palette ─► vectorize (rooms, walls, doors) ─► validate ─► extrude ─► .glb
```

*Revision 2026-10-07: switched ground truth from RPLAN to CubiCasa5K and reduced the
constraints to area + room count. The RPLAN version of this plan is archived at
`docs/archive/project_plan_rplan_2026-10-06.md`.*

---

## Dataset facts (checked 2026-10-07)

| Item | Value | Source |
|------|-------|--------|
| Download | `cubicasa5k.zip`, 5.5 GB, MD5 `0ce0b203d1e3c125b51087b219bd23b9` | zenodo.org/record/2613548 |
| License | **CC BY-NC-SA 4.0**: non-commercial; derivatives under the same terms | Zenodo record |
| Size | 5,000 plans, polygon annotations in over 80 object categories | Zenodo / paper (arXiv 1904.01920) |
| Layout | `cubicasa5k/{high_quality_architectural,high_quality,colorful}/<id>/` with `F1_original.png`, `F1_scaled.png`, `model.svg` | archive listing |
| Splits | `train.txt` / `val.txt` / `test.txt`: **4200 / 400 / 400** plans | archive |
| **Units** | **1 SVG unit = 1 cm**, and `F1_scaled.png` is drawn at 1 px/cm. Room polygons match their own dimension labels ("6.02 m x 4.25 m") at 1.000 unit/cm in every sampled plan; door openings measure 67–94 units (p10–p90), walls ~15. No explicit unit attribute exists. | measured on 10 plans, 2026-10-07 |
| **Floors** | Each floor is a `<g class="Floorplan Floor-N">`. 1,021 plans have 2+ floors, drawn side by side in one image (`F2_scaled.png` is byte-identical to `F1_scaled.png`). | archive + SVGs |
| Elements | Rooms `<g class="Space <Type>">` (~65 raw types); walls `<g id="Wall">`; railings `<g id="Railing">`; doors/windows `<g id="Door">` / `<g id="Window">` nested in their wall. Outline = the group's direct `<polygon>` child, absolute coordinates. Room polygons don't overlap. | `house.py` + SVGs |
| Download | Zenodo throttles each connection to ~250 KB/s and sometimes closes responses early; the downloader uses 8 parallel resumable range requests | measured 2026-10-07 |

---

## Cross-cutting design decisions

| ID | Decision | Default proposal | Why it matters |
|----|----------|------------------|----------------|
| D1 | Image representation | **Decided (Phase 1 spec, 2026-10-07):** 3 binary channels: 0 = walls, 1 = rooms, 2 = doors/windows. Channels may overlap (a door is also wall). Room *types* are not in the image. | Simple targets for the diffusion model. Room outlines are cleared in channel 1, so rooms touching without a wall stay separate regions; `room_count` can be read back from the image (Phase 4). |
| D2 | **Metric scale / area unit** | **Resolved:** SVG units are cm (see dataset facts). Area is in m² from the room polygons. Masks use a fixed `CM_PER_PX` (see Phase 1), centred; floors larger than the canvas are skipped and logged, never shrunk. | Fixed scale keeps pixel area proportional to real area, so the model can learn the area constraint and Phase 3 can check it. |
| D3 | Pixel vs. latent diffusion | Pixel-space baseline first. Try latent diffusion with a pretrained VAE only if throughput becomes the bottleneck. | VAEs trained on photos can blur thin walls and doors. |
| D4 | Constraint encoding | Structured tokens, not a text encoder: `area` → Fourier features of log-normalized area → MLP; `room_count` → `nn.Embedding`. Optional extra tokens: per-type counts. | Two structured inputs don't need CLIP, and each one stays independently controllable. |
| D5 | **What counts as a room** | **Decided:** every indoor `Space` polygon of at least 0.25 m², i.e. all space types except `Outdoor` (balconies, terraces) and `CarPort` (open-sided; added in Phase 5). Closets, baths and "Undefined" spaces count. Outdoor spaces and railings are not drawn either, so the label counts exactly what channel 1 shows. `OUTDOOR_TYPES` in `svg_parser.py` is the one place to change this. | This rule *defines* the room-count label; keeping label and image consistent makes it checkable. |
| D6 | Unit of one sample | **Decided:** one floor per sample. Each `Floorplan Floor-N` group is parsed and rasterized separately; floors of one plan stay in that plan's split. | A two-storey drawing in one 256² image would corrupt both area and room count. |
| D7 | Compute | Local M2 (8 GB unified memory) via MPS for development. A free cloud GPU for 256 px training. | See the compute note. |

**Classifier-free guidance:** each constraint token is independently replaced by a learned
null token with p≈0.1 during training. This enables CFG and lets the user leave either
constraint unspecified at inference.

---

## Phase 1: Data Pipeline

**Objective:** a reproducible dataset of `(3-channel plan mask, area, room count)` triples. **Built and verified on
the real data (2026-10-07).**

- `src/data/download_cubicasa.py`: the GitHub repo has code only, so this fetches the data from Zenodo
  over 8 resumable parallel range requests, checks the MD5, extracts, and verifies 5,000 plans plus the 4200/400/400 splits.
- `src/data/svg_parser.py`: BeautifulSoup + lxml parser (floors, rooms, walls, doors/windows) and a rasterizer to
  256×256×3 binary masks at 10 cm/px, centred. Room outlines are cleared (Phase 4 finding). Outdoor
  spaces, carports (Phase 5 finding) and spaces under 0.25 m² are not drawn or counted.
- `src/data/dataset.py`: `CubiCasaDataset` parses every SVG once into `data/processed/cubicasa5k/` (mask PNGs +
  `index.csv` + `skipped.csv` + `meta.json`). Items hold the mask, `constraints = [area, room_count]` (area log-normalized
  to [0, 1] with train-split bounds) and the raw values. Train-only augmentation: random h/v flips and 90° rotations
  (all 8 symmetries, uniform).
- `src/data/verify_dataloader.py`: one batch of 16, shapes and invariants checked, optional grid PNG.

**Results:** all 5,000 SVGs parse; **6,089 floors** kept (train 5,092 / val 493 / test 504), 81 skipped (63 larger
than the 25.6 m canvas, 18 with no indoor rooms); build takes ~1 min on one core, cache is 24 MB. Kept floors:
area p5–p95 30–150 m² (median 66 m²), room count p5–p95 4–16 (median 8, max 29). 10 cm/px keeps 99.0% of
floors (8 cm/px: 96.0%; 12 cm/px: 99.5%).

**Exit criteria status:** parse rate and skip reasons reported ✓; D2/D5/D6 settled ✓; label distributions ✓;
round-trip and channel-order tests ✓. Overlays reviewed on 10 plans (not the planned 50), plus a 16-floor real
batch. Dataloader throughput not formally measured (index build ~12 ms per plan).

## Phase 2: Baseline Model

**Objective:** a DDPM that produces plausible plans, conditioned on the constraints from the start
(Phase 2 spec, 2026-10-07: cross-attention moved here from Phase 3).

- **Model** (`src/models/unet.py`): diffusers `UNet2DConditionModel`, 3 → 3 channels, blocks
  64 → 128 → 256 → 512 at 256 → 32 px, 2 ResNet layers per block, 61.6M parameters. The only
  cross-attention is in the 512-channel bottleneck (mid block, 32×32, 8 heads × 64).
- **Constraint encoder:** `[area, room_count]` → two 512-d tokens: area via Fourier features + MLP,
  room count via a learned embedding (clamped at 64). Each token has a learned null token.
- **Training** (`src/models/train.py`): DDPM, 1000 steps, cosine schedule, ε-prediction, MSE; AdamW
  1e-4 with 500 warmup steps, grad clip 1.0; 50,000 steps at batch 16. Also included: EMA weights
  (0.9999 with warmup) and CFG dropout: the whole constraint vector is swapped for the null tokens with
  p=0.1 (Phase 3 spec). Full-state checkpoints every
  1,000 steps (newest 3 kept, ~1 GB each), resumable with `--resume`; loss log in `train_log.csv`;
  `model_config.json` (architecture, train-split area bounds, scale) for `generate.py`.
- **Memory (measured 2026-10-07):** at fp32 this model needs more than the 9 GiB MPS limit even at
  batch 8, so the 8 GB M2 can't train it. Batch 16 needs a 16 GB GPU with `--mixed-precision fp16`,
  plus `--gradient-checkpointing` if that still runs out. See the compute note.

- **Training route (updated 2026-10-21): Google Colab, checkpoints on Google Drive.** Kaggle was tried first
  (`scripts/make_kaggle_bundle.py`, `notebooks/kaggle_train.ipynb`) and abandoned: its dataset mounts delivered
  only a fraction of the 6,114 bundle files, draft sessions dropped runs and their files, and GPU commits sat
  queued. `scripts/make_colab_notebook.py` writes `notebooks/colab_train.ipynb`: it unpacks the single-file
  `floorplan-bundle.tar.gz` (kept at the top of My Drive), removes Colab's incompatible `torchao`, probes the
  largest batch that fits (16, 12, 8, 4), and trains with checkpoints in `My Drive/floorplan-run/baseline`.
  Re-running the notebook resumes from the newest checkpoint and keeps the saved batch size.
- **Stopping safely:** create a file named `STOP` in the run folder (Colab Terminal:
  `touch /content/drive/MyDrive/floorplan-run/baseline/STOP`); `train.py` saves a checkpoint at its next step and
  exits without writing a final model. Interrupting instead loses the steps since the last checkpoint.
- **Measured (T4, batch 16, fp16, gradient checkpointing):** ~2.6 s/step, so 50,000 steps is ~35 GPU hours, over
  several Colab sessions. A resume bug (EMA weights restored on the CPU) was fixed in `train.py`.

**Exit criteria:**
- Samples threshold to clean masks: walls form closed outlines, and rooms sit inside walls.
- **KID** (primary metric: unbiased at the small sample sizes this test split allows) and FID measured
  on the test split. These are the reference numbers for every later phase.

## Phase 3: CFG + Constraint Adherence

**Objective:** generation that follows the requested area and room count, measured.

- **Built** (`src/models/generate.py`, Phase 3 spec 2026-10-07): two U-Net passes per timestep (constraints,
  then null tokens), `eps = uncond + s * (cond - uncond)`, default s = 7.5. DDIM, 50 steps by default
  (`--scheduler ddpm --steps 1000` for the full ancestral sampler). Samples are thresholded at 0. A 2x2
  grid (walls grey, rooms green, doors/windows orange) is captioned with requested vs. measured area and room count.
- Still to do: sweep the guidance scale against the metrics below (7.5 is a default, not a measured choice).
- Metrics on decoded samples:
  - room-count exact-match accuracy and MAE
  - relative area error
  - KID cost relative to Phase 2
  - Room count and area are read back with `topology.find_rooms` (validated on real masks in Phase 4:
    count exact on 91% of floors, area within ±2.5%), so the metrics measure the model rather than the reader.
- Controls: the same model with both tokens nulled (unconditional), and shuffled constraints.
- Also test constraint combinations that are rare in training (e.g. small area with many rooms) to see where the model stops following them.

**Exit criteria:** constraint metrics clearly beat both controls, at a bounded KID cost.
Write the numeric thresholds down **before** the training run.

## Phase 4: Topology Extraction + 3D

**Objective:** generated mask → rooms → room graph → 3D mesh. (Phase 4 spec, 2026-10-07)

- **Rooms** (`src/utils/topology.py`): contour detection on channel 1 minus walls. Each 4-connected
  region is a room, with its contour, centroid and area. Area is pixels + half the boundary pixels.
- **Graph** (`extract_connectivity_graph()`): an adjacency matrix (rooms share a wall in channel 0
  along ≥ 0.5 m, or an open boundary), plus an access matrix (that shared wall has a door/window in
  channel 2, or the boundary is open). Corner-only touches don't count.
- **Mesh** (`src/utils/mesh_generator.py`): channel 0 minus channel 2 is covered by disjoint rectangles,
  each extruded to a trimesh box 2.8 m tall; `.obj` export. Openings are gaps up to 2.1 m, with a
  lintel box above (`--opening-height 2.8` gives full-height gaps). Optional floor slab.
- **Room outlines (rasterizer change found here):** in a plain room channel, open-plan spaces (kitchen /
  living / entry with no wall between) merge, so on real plans only 21% of floors showed their
  labelled room count. `rasterize()` now clears every room outline (a 1 px gap between touching
  rooms), and spaces under 0.25 m² (annotation slivers) are dropped.
- **Measured on 122 real floors (2026-10-07):** detected room count equals the label on 91% of floors and
  is within ±1 on 100%. Measured / labelled area has median 0.994 (p5–p95 0.976–1.008). All meshes are
  watertight. ~5 ms per floor each for graph and mesh.
- Not done: comparing generated vs. real graph statistics (degree, connectivity), which belongs in Phase 5.
  Windows get no sill, because channel 2 can't tell doors from windows.

## Phase 5: Validation

**Objective:** an evidence-based answer to "are the generated plans good, and do they follow the constraints?"

**Built (Phase 5 spec, 2026-10-07):** `src/utils/validator.py`, `DesignValidator(mask)`:
- `check_topology()`: every room reachable from the largest room through the adjacency matrix (BFS).
  `require_door_access=True` uses the access matrix (doors / open boundaries) instead.
- `check_code_compliance()`: the plan needs at least `min_habitable_rooms` (1) rooms of `min_room_area_m2` (8 m²);
  see the decision below.
- `check_structural_feasibility()`: for each room pixel, the clear distance between the walls on either
  side along its row and its column (parallel walls). The floor spans the shorter one, so a pixel is
  unsupported if both exceed 10 m. Walls with openings still support (lintel).
- `validate_all()`: `'VALID'` or the list of violation strings. CLI with a highlighted preview.

**Measured on 997 real val+test floors (built plans, so every flag is a false alarm or a strict rule):**

| Check | Real floors flagged | What triggers it |
|---|---|---|
| topology (adjacency) | 6.7% | detached outbuildings (sheds, garages) drawn on the same floor, slivers |
| topology (door access, optional) | ~23% | closets/wardrobes with no door annotated |
| 8 m² minimum, every room (as first specified) | 98.2% | 55% of real rooms are under 8 m² (median 3.4 m²): baths, WCs, closets, entries |
| **≥ 1 room of 8 m² (adopted)** | **0.6%** | plans with no habitable-size room |
| span > 10 m | 6.1% | 4.6% "not enclosed by walls in either direction" (annotation gaps, open spaces); 1.5% true > 10 m spans |
| **all checks pass (`VALID`)** | **87.2%** with the adopted rule | 1.7% with the per-room rule |

**Decided (2026-10-08): the 8 m² rule is checked per plan, not per room.** The mask has no room types. The CubiCasa
labels show that size can't tell them apart: entries, utility rooms and storage span 5–15 m² like bedrooms, so
exempting rooms below some size would still flag ~20% of genuine service rooms. The rule's intent (habitable rooms
≥ 8 m²: 0% of real living rooms and 8% of real bedrooms are smaller) is kept at plan level: at least one room must
reach 8 m². Real train/val+test floors pass 99.7% / 99.4% (requiring 2 rooms: ~89%; 20% of rooms: ~96%). Plans
broken into small fragments still fail. `min_habitable_rooms` makes it stricter. Per-room checks need room types
in the representation (a dataset and model change).

**Still to build:** KID/FID against the test split; constraint-adherence metrics on a held-out constraint grid
(Phase 3); memorization check (nearest training neighbour by mask IoU); report every rate on real test plans
(the ceiling) next to generated plans. The real-data rates above are that ceiling for the rule checks.

**Scope note:** rule screening of a 2D plan is not structural analysis or code certification: bearing walls, beams,
columns and materials are unknown.

## Phase 6: Optimization + UI

**Built (Phase 6 spec, 2026-10-08).**

- `src/models/export_onnx.py`: EMA weights → ONNX (opset 17, TorchScript exporter) with a fixed batch of 2 = one CFG
  step (constraints + null tokens; Core ML needs static shapes) → FP16 via onnxconverter-common with float32 I/O.
  Fixes the converter's Cast bug (casts retyped to fp16 but still targeting fp32, which onnxruntime rejects). Checks
  against PyTorch (fails above 2% of the output range; measured 0.24%). `--benchmark` times a 50-step sample.
  `--untrained` exports random weights for pipeline tests and records `trained_steps: 0`.
- `src/models/onnx_inference.py`: DDIM + CFG loop over the ONNX session; provider auto-selection (CUDA → Core ML → CPU).
- `app.py` (Gradio): area and room-count sliders, sampling options, Generate. Shows the 2D plan, the validator verdict
  per check plus violations, the `.obj` in `gr.Model3D`, and asked vs. measured values with timing. Warns when the
  export is untrained. Keeps the newest 20 runs in `outputs/app/`.

**Speed (M2, 61.6M-param U-Net, 256 px, 50 DDIM steps with CFG, measured 2026-10-08):**

| Runtime | per step | 50 steps |
|---|---|---|
| ONNX FP16, **Core ML ML Program, CPU+GPU** | 0.27 s | **13.7 s** (15.1 s end-to-end in the app); ~5 s compile at load |
| ONNX FP16, CPU | 4.35 s | ~218 s |
| ONNX FP32, CPU | 4.59 s | ~230 s |
| ONNX FP16, Core ML incl. Neural Engine ("ALL") | 18.6 s | — |
| ONNX FP32, Core ML default (NeuralNetwork format) | 66.9 s | — (graph split into 63 partitions) |

FP16 alone barely helps on the CPU; the speedup comes from running the FP16 graph on the GPU via Core ML. On a CUDA
machine, `onnxruntime-gpu` would use the CUDA provider instead (not tested here).

**Not done:** quality/speed trade-off of fewer steps or DPM-Solver++ (no trained model yet); validity-guided rejection
sampling.

## Phase 7: Documentation

- README covering setup, data download, training, and inference.
- Data card covering the CubiCasa5K license and D2/D5/D6 choices.
- Model card covering limitations and the single-market bias (R4).
- Experiment log with configs and seeds.
- Final report with metric tables across phases.

---

## Risks

| ID | Risk | Mitigation |
|----|------|-----------|
| R1 | No scale in the annotations, so "area" may not mean m² | D2 gate in Phase 1, with a documented fallback |
| R2 | Small dataset (~4k train vs. RPLAN's ~80k), so overfitting and memorization are likely | Dihedral augmentation, modest UNet, memorization check (Phase 5) |
| R3 | CC BY-NC-SA 4.0 | Fine for academic work. Trained weights and processed data are treated as non-commercial, share-alike. |
| R4 | Single real-estate market: the dataset paper describes Finnish listings (to be confirmed) | State it in the model card; don't claim the model generalizes beyond it |
| R5 | Annotation noise and multi-floor drawings | Parse-failure categories plus visual overlay review (Phase 1), D6 |

## Current workspace state (2026-10-07)

- `.venv/` (Python 3.12.1) has every package in `requirements.txt` installed; `pip check` is clean.
- Folders: `data/{raw,processed,splits}`, `src/{data,models,utils,geometry,validation}`,
  `notebooks/`, `tests/`, `scripts/`, `configs/`, `app/`, `outputs/`, `docs/`.
- RPLAN code removed (2026-10-07). Phase 1 (`src/data/`) and Phase 2 (`src/models/unet.py`, `train.py`)
  Phase 3 (`generate.py`), Phase 4 (`src/utils/topology.py`, `mesh_generator.py`) and Phase 5
  (`src/utils/validator.py`) and Phase 6 (`export_onnx.py`, `onnx_inference.py`, `app.py`) code is in place:
  90 tests (`python -m unittest`). CubiCasa5K downloaded and indexed. **Training in progress on Colab** (no final model yet).

## Dependencies to add later (not in `requirements.txt` yet)

| Phase | Package | Purpose |
|-------|---------|---------|
| 2 | `torchmetrics[image]` or `clean-fid` | KID/FID |
| 4 | `shapely`, `mapbox-earcut` | Polygon ops; triangulation for `trimesh.creation.extrude_polygon` |
| 4–5 | `networkx`, `pyyaml` | Room graphs; configs and rule files. Both are already installed as transitive dependencies; pin them explicitly once used. |

## Compute note

Everything here is free unless you choose otherwise:
- **Local M2 / MPS (free):** fine for Phase 1, for tests and short smoke runs, and for Phases 4–7.
  **Not for Phase 2 training:** the 61.6M-parameter U-Net at 256 px needs more than the 9 GiB MPS limit at
  batch 8 (fp32), and Docker's VM keeps several GB wired, so batch 4 already swaps heavily (measured
  2026-10-07). Run long local jobs on one core at low priority.
- **Free cloud GPU (the plan for Phase 2):** Kaggle notebooks (weekly GPU quota, sessions up to ~12 h,
  16 GB P100 or T4) and Colab free tier (T4, shorter sessions). `train.py --resume` continues across sessions
  from the last checkpoint. Use `--mixed-precision fp16` on CUDA.
- **Paid (only if the free tiers are too slow):** Colab Pro or hourly GPU rentals.
