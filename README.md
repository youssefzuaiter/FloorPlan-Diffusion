# FloorPlan-Diffusion

A diffusion model that draws a residential floor plan from two numbers, the total floor area and the number of rooms, then reads the plan, checks it, and turns it into a 3D model on a laptop. Built for the course AIN 4311 at Bahçeşehir University (solo project, autumn 2026).

![Application: request 80 m², 4 rooms](docs/app_screenshot.jpg)

**Live demo:** https://9e82a54ec0fb24a5f4.gradio.live (temporary Gradio link created on 10 Dec 2026; it runs on the author's laptop, so it works only while the app is running and expires within a week. To run your own copy, see [How to Run](#how-to-run).)


## Problem

Early floor-plan design is slow to explore by hand. This project asks whether a generative model can draft plausible layouts that follow simple constraints a user types in, and measures honestly how well it does.

## Approach

- **Data:** [CubiCasa5K](https://zenodo.org/record/2613548) (5,000 plans → 6,089 floors after parsing; 81 floors skipped). Each floor is rasterized from its SVG annotation at 10 cm per pixel into a 256×256×3 mask (walls, rooms, doors/openings). Official plan-level split: **5,092 train / 493 validation / 504 test** floors, split by building so that no building appears in two splits (leakage audit in `docs/leakage_audit_2026-11-29.md`).
- **Conditioning:** area and room count are normalized and embedded as tokens by a constraint encoder; they enter the U-Net through **cross-attention**. Constraints are dropped 10 % of the time in training, which enables **classifier-free guidance**.
- **Model:** Hugging Face Diffusers U-Net, **61.6 M parameters**, DDPM noise objective.
- **Training:** 50,000 steps, batch 16, AdamW, FP16 mixed precision, gradient checkpointing, EMA weights, seed 0, on a free Google Colab T4 (about 36–39 GPU-hours). Resumable from checkpoints every 1,000 steps.
- **Sampling (selected):** DDPM, 100 steps, guidance 1, trailing timestep spacing.
- **Post-processing:** a reader finds rooms and doors in the mask, a validator applies three checks (VALID / not), and trimesh extrudes the walls into a watertight 3D mesh.
- **Deployment:** weights exported to **ONNX FP16** and run with ONNX Runtime (Core ML on Mac) inside a **Gradio** app; no network connection needed.

### Key decision: the "speckle" bug was the sampler, not the model

The first samples were full of speckle noise. The diagnosis (`docs/sampler_diagnosis_2026-10-29.md`) showed the weights were fine: the DDIM sampler started from a timestep the network had not learned to handle. Switching to a 100-step DDPM sampler with trailing spacing removed the speckle **without retraining**.

## Results

Validation split, all **493 floors**, one draw per request, selected sampler. Targets were fixed in October 2026, before any results were seen. Intervals are 95 % Wilson intervals.

| Measure | Model | Random real floor | Real floor itself | Target |
|---|---|---|---|---|
| Area within 10 % of request | **18.3 %** | 11.4 % | 99.0 % | — |
| Median area error | **36.1 %** | — | — | ≤ 10 % |
| Room count exact | **3.9 %** [2.5–5.9] | 9.4 % | — | ≥ 40 % |
| Room count within ±1 | **10.8 %** [8.3–13.8] | 26.3 % | — | ≥ 80 % |
| VALID (all three checks) | **33.5 %** [29.4–37.7] | 88.9 % | 86.4 % | ≥ 70 % |

- **Area** is followed better than chance, so the conditioning works for area.
- **Room count** is not: the model splits rooms into small fragments that the reader counts separately (91 of 493 plans collapsed).
- **Best of 8:** drawing 8 candidates and keeping a valid one gave a valid plan for **16 of 16** requests in the diagnosis set.
- **No memorization:** median nearest-training-floor IoU is 0.371 for generated plans vs 0.634 for real validation floors; none ≥ 0.90.

| Infrastructure | Result | Target |
|---|---|---|
| One plan on the laptop (ONNX FP16, 50 steps, app end to end) | 19.7 s | ≤ 30 s |
| Watertight meshes on 122 real floors | 100 % | 100 % |
| Training budget | 50,000 steps done | 50,000 steps |

### Fine-tune experiment (not adopted)

A fine-tune added a second conditioning route (constraints added to the time embedding, +330,240 parameters) and trained for 10,000 steps. Its **step-2,000 checkpoint** was compared with the baseline on the same 493 floors and seeds, using a decision rule written in advance:

| Measure | Baseline | Fine-tune @2,000 | McNemar p |
|---|---|---|---|
| Rooms exact | 3.9 % | 2.2 % | 0.134 |
| Rooms ±1 | 10.8 % | 8.3 % | 0.134 |
| Area within 10 % | 18.3 % | 17.2 % | 0.63 |
| VALID | 33.5 % | 28.0 % | 0.0013 |

**Verdict: not adopted.** The final 10,000-step weights have **not** been evaluated.

> The **test split (504 floors) has not been used**. All quality numbers above are validation estimates.

## How to Run

Requires Python 3.12. Versions are pinned in `requirements.txt`.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
python -m src.data.download_cubicasa      # downloads CubiCasa5K from Zenodo, checks MD5
python -m pytest tests/                   # 101 tests
```

Training (Colab T4 recommended; `--resume` continues from the newest checkpoint):

```bash
python -m src.models.train --output-dir outputs/baseline --max-steps 50000 \
    --batch-size 16 --mixed-precision fp16 --gradient-checkpointing --resume
```

Evaluation on all validation floors, and a paired comparison of two runs:

```bash
python scripts/eval_checkpoint.py RUN_DIR WEIGHTS OUT_DIR
python scripts/compare_paired.py OUT_A/eval_arrays.npz OUT_B/eval_arrays.npz
# FT_EVAL_SPLIT=test FT_EVAL_N=504 selects the test split
```

Application on the laptop:

```bash
python -m src.models.export_onnx          # FP16 ONNX in outputs/baseline/onnx
python app.py                             # Gradio at http://127.0.0.1:7860
python app.py --share                     # also prints a temporary public link
```

Step-by-step Colab runbooks are in `docs/colab_*.md`; the training notebook is `colab_train.ipynb`.

## Project Structure

```
app.py                  Gradio application
colab_train.ipynb       Colab training notebook
requirements.txt        pinned dependencies
project_plan.md         decisions and measured results of each phase
src/data/               download, SVG parser, dataset, constraint normalization
src/models/             U-Net, constraint embeddings, training, sampling, ONNX export/inference
src/utils/              room/door reader (topology), validator, 3D mesh generator
scripts/                evaluation, sampler diagnosis/sweep, best-of-N, leakage audit, real baselines
tests/                  101 pytest tests
docs/                   Colab runbooks, diagnosis notes, leakage audit, report builder
```

## Data and Weights

- **Data:** CubiCasa5K is licensed CC BY-NC-SA 4.0 and is **not redistributed** here. `src/data/download_cubicasa.py` fetches it; the processed masks are rebuilt on first use.
- **Weights:** about 250 MB each (baseline EMA, fine-tune checkpoints) and the 124 MB FP16 ONNX export are kept on Google Drive, not in Git.

## Limitations and Next Steps

- Room count is far below target; a single global count token does not control how space is divided into rooms. A room-level signal (e.g. a loss penalizing fragmented regions) is the next thing to try.
- The finished 10,000-step fine-tune and the 504-floor test split are not evaluated yet. A first test run (9 Dec 2026) failed on a code-version mismatch in the Colab bundle.
- The realism measure (KID) and the shuffled/unconditional controls with the model were not run.
- Code was put under version control only at the end of the project, so earlier runs are traced by date and output folder rather than commit.

## Credits

- Dataset: Kalervo et al., *CubiCasa5K: A dataset and an improved multi-task model for floorplan image analysis*, SCIA 2019.
- Methods: DDPM (Ho et al., 2020), U-Net (Ronneberger et al., 2015), classifier-free guidance (Ho & Salimans, 2022), DDIM (Song et al., 2021).
- Libraries: PyTorch, Hugging Face Diffusers and Accelerate, ONNX Runtime, Gradio, trimesh, OpenCV, BeautifulSoup/lxml.
- Course: AIN 4311, Bahçeşehir University. AI assistance (Claude, Anthropic) was used for code, experiments and writing, as disclosed in Section 12.3 of the report.
