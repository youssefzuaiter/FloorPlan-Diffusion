# FloorPlan-Diffusion

A diffusion model that draws a residential floor plan from two numbers, the total floor area and the number of rooms, then reads the plan, checks it, and turns it into a 3D model on a laptop. Built for the course AIN 4311 at Bahçeşehir University (solo project, autumn 2026).

There are two versions: **[version 2](#version-2-finished-floor-plans-that-pass-every-check)** (December 2026, `app_v2.py`) and **[version 1](#version-1-the-course-submission)** (the course submission, `app.py`).

## Version 2: finished floor plans that pass every check

Version 1 drew pixels, and its room count was almost never right. Version 2 is a new model that draws **the rooms themselves** as shapes with corners. A builder then adds walls, doors, windows and an entrance, and every plan is checked before it is shown. You choose the area and the rooms, or describe the home in a sentence, press one button and compare up to four plans. Each plan can be saved for later and downloaded as a picture, a sheet to print, a 3D model, a CAD drawing or a Blender file.

![Version 2 app: 80 m² with 2 bedrooms, four furnished plans to choose from](docs/app_v2_screenshot.jpg)

### Try it

With Python 3.12 or newer, on a Mac, Linux or Windows computer (the first start is tested on all three):

```bash
git clone https://github.com/youssefzuaiter/FloorPlan-Diffusion && cd FloorPlan-Diffusion && python3 start.py
```

The first start installs the packages into a folder inside the project (1.2 GB) and downloads the trained weights (120 MB). Then open http://127.0.0.1:7861, type "3+1, 110 m²" or "2 bedrooms, 75 m²", and press Enter. No graphics card is needed: on a Mac laptop, an easy request took 6.4 seconds with only the processor and 5.5 with its graphics. Most requests take longer, about 20 seconds in the middle.

### Furniture that has to fit

Every plan is furnished with pieces in real sizes: beds, wardrobes, sofas, tables, kitchen units, toilets, showers and more. Rules place them, not the model: doors must still open, tall pieces stay away from windows, and there must be room to walk to everything. The list beside the plan says what fits in each room, and in red what does not ("No space for a shower"). One switch shows the plan with or without furniture, and the picture, the 3D model, the CAD drawing and the Blender file follow it.

The model learned room sizes from drawings, not from what has to go into the rooms, so not every plan that passes the checks is a good one. The app looks for that. Where a room is too small for what it needs, it moves a door, or a wall by 10 to 60 cm, and checks the whole home again. It shows the best plans first and says what is still wrong:

| 60 new made-up requests (29 December 2026), the same drawings | A day earlier | Now | Target | |
|---|---|---|---|---|
| Plans shown with nothing wrong | 86 of 162 (53 %) | **154 of 194 (79 %)** | 70 % | met |
| First plans with nothing wrong | 38 of 57 (67 %) | **55 of 60 (92 %)** | 85 % | met |
| Requests that get four valid plans | 24 of 60 (40 %) | **36 of 60 (60 %)** | 65 % | **missed** |
| Seconds to draw, finish and repair, in the middle | 10.2 | **17.3** (since then 14.8, with the same plans) | 15 | **missed** |

"Nothing wrong" means that every room has space for what it can't do without, no doors hit each other, no bedroom is larger than the living room, the kitchen has daylight, and in a home with several bedrooms a shower can be reached without walking through one of them. It doesn't mean that an architect would like the plan. The targets were written down before the requests were drawn. The first round, a day earlier, had missed both of its main targets by less than three points (59 % of plans and 72 % of first plans, on other requests and by looser rules); before that round it was 18 % and 19 %. None of this needed training: the improvement came from the code around the model. Details: [docs/v2_better_plans.md](docs/v2_better_plans.md).

What is still wrong most often: a bedroom larger than the living room (18 of 194 plans), and a bathroom without space for a shower (7 of 314) or a toilet (5).

**Garages** now have a garage door on an outside wall, and the car stands where it can drive in. In 20 other requests with a garage, that worked in 49 of 65 valid plans (75 %). When none of up to 64 drawings passes every check, the app shows the closest ones, marked "Not a valid plan", with the rules they break. With those, it was 50 of 69 garages (72 %), so the target of 75 % does not count as met.

### Describe it, save it, print it

- **Describe the home in words.** "Three bedrooms, two bathrooms, storage, about 95 m²" fills in the form and draws the plans. If something was misunderstood, you correct the form and draw again. Short descriptions in English and Turkish, such as "3+1, 110 m²", are read by simple rules, and words the rules don't know are named on the page. For longer ones, a small language model on your own computer helps if it is installed ([Ollama](https://ollama.com) with `qwen2.5:3b` or `llama3.2:3b`). Nothing is sent anywhere. Small language models guess, so the page compares the answer with your words: it names what had no effect ("I did not understand: “facing south”"), and when a number is doubtful it fills in the form and asks you to check it before anything is drawn. On 20 short descriptions, with the target written down before the code (17), the rules alone got **20 completely right**. On 20 harder sentences in five languages, rules and language model together got **17**. On 20 new longer ones it was only **12**, but all 8 mistakes were held back for a check and none was drawn (target: at most 1); 5 correct ones were held back too, and 12 of 14 wishes that can't be drawn were named. All three are small tests, written by the author of the rules, so expect less from real visitors.
- **Save a plan** and find it again under "Saved plans", with all its files. The app only keeps the files of the last 20 requests otherwise.
- **A sheet to print**, true to scale: 1:100 on A4 when the home fits, otherwise A3, otherwise 1:200. With outside measurements, the size of every room, and a 50 mm line to check that the printer did not shrink it.

![The sheet to print: a plan at 1:100 with measurements and a room list](docs/v2_print_sheet.png)

### Fill a building outline

Draw the outside of a building in the app: click its corners on a grid, drag a wall to move it, or click a length and type it. Walls always stay at right angles.

![Drawing an L-shaped building on the grid](docs/v2_draw_building.jpg)

Or upload it as a CAD drawing (.dxf, one closed line with right angles). Choose the rooms, and every plan fills **exactly that shape**. One uploaded L-shaped building with 2 bedrooms, 1 bathroom and 1 closet gave these four plans in 8 seconds:

![Four different plans for the same L-shaped building](docs/v2_outline_plans.png)

This needed training: 40,000 more steps on a free Colab GPU (71 minutes), with the outline as an extra input. The targets were written down before measuring. The outlines come from validation homes with up to 18 rooms:

| | First drawing | Within 8 | Within 32 | Target |
|---|---|---|---|---|
| **Outline and number of rooms** (388 homes) | 33.5 % | 84.0 % | **97.4 %** [95.3–98.6] | 80 % |
| **Outline and chosen rooms** (309 homes) | 33.3 % | 78.0 % | **92.9 %** [89.5–95.3] | 80 % |

- **The building is exact:** the largest difference between a finished building and its outline was 0.005 m². All 287 delivered plans with chosen rooms have exactly the rooms asked for.
- **The model really uses the outline:** with the outline hidden from it, only 16.2 % of the homes got a plan within 8 drawings (86.6 % with it, both measured on Colab before the hall and bathroom rules changed).
- **Not copies:** validation loss rose during this training, so the plans were compared with the training homes. The typical plan is 49 % similar to its closest training home; real validation homes are 54 %. The closest one is 92 %.
- **What fails:** many rooms in a small building (3 bedrooms and 2 bathrooms in 47 m²), and buildings with a deep notch. Of twelve simple shapes tried by hand, a U-shaped 14 × 10 m building was the only one without a plan (later tries found one now and then). By a rough count, only 7 of the 4,019 training homes with an outline have such a notch.
- Requests without an outline still use the earlier weights and the numbers below. These are validation homes, not a final test.

### Keep the rooms you like (latest version)

In a building you drew or uploaded, click the rooms you like and press "Redraw the other rooms". They stay exactly where they are, the building stays too, and everything else is drawn again. The old plan stays beside the new ones to compare.

![Kitchen and living room are kept, three new plans are drawn around them](docs/v2_keep_rooms.jpg)

This needed another training on a free Colab GPU (71 minutes). The model sees the kept rooms finished and only learns to draw the others. The check homes are validation homes and made-up wishes the model had not redrawn before, with 1 to half of the rooms kept, picked at random. Targets were written down before the training:

| | First drawing | Within 8 | Within 32 | Target | |
|---|---|---|---|---|---|
| **In a building that was given** (93 homes) | 41.9 % | 77.4 % | **91.4 %** [83.9–95.6] | 80 % | met |
| **In a plan by area**, its building stays (188 homes) | 14.4 % | 54.8 % | **76.1 %** [69.5–81.6] | 80 % | **missed** |

- **Because of the miss, the app offers this only for a drawn or uploaded building,** as decided before the training.
- **This was the second attempt.** The first training stopped itself after 5,000 steps, because only 2.2 % of its drawings could be used (6 % needed). It had started from a version that was too weak, and the building could still change its shape.
- **The more rooms stay, the harder it gets:** in a given building 77 of 82 homes with one to three rooms kept got a new plan, and 8 of 11 with four or more.
- **Sometimes little changes:** in 5 of the 85 new plans the other rooms were almost where they had been.
- All measurements: [docs/v2_keep_rooms.md](docs/v2_keep_rooms.md). Not a final test.

### Choose the rooms, compare plans, open them in AutoCAD and Blender

- **Choose the rooms:** 0–5 bedrooms, 1–3 bathrooms, closets, storage, a dining room, a utility room, a garage. A living room, a kitchen and a hall are always included. Asking for just a number of rooms still works.
- **Up to four different plans** per request, side by side, furnished, usually in about 20 seconds on a laptop (20 timed requests: 5 to 42 seconds, 19 in the middle). A day earlier it was 10: the app now draws up to 64 plans and repairs them.
- **CAD drawing (.dxf)** in real millimetres, with separate layers for walls, doors, windows, furniture, rooms, names and dimensions, and doors, windows and furniture as blocks. AutoCAD 2026 opens it without errors.
- **Blender file (.blend)** in real size, with named walls, floors, doors, windows and furniture.
- When AutoCAD (or another CAD program) and Blender are installed, buttons in the app open the plan there directly.

The model needed no new training for this. Targets were written down before measuring, on new seeds:

| | First drawing | Within 8 | Within 32 | Target |
|---|---|---|---|---|
| **Number of rooms**, up to 18 rooms (425 validation homes) | 39.5 % | 87.3 % | **98.1 %** [96.3–99.0] | 95 % |
| **Chosen rooms** (200 made-up wishes) | 13.0 % | 61.5 % | **97.0 %** [93.6–98.6] | 90 % |

- All 194 delivered wishes have exactly the rooms asked for. Wishes with 12 or more rooms are the hard ones: 49 of 55 succeeded.
- **Smaller halls:** all halls together take at most 16 % of the home (typical plan 13 %, real homes 12 %). When 32 drawings give no such plan, the app shows one with a larger hall and says so: 12 of the 194 wishes and 1 of the 417 others.
- **No bathroom behind a bathroom:** in 24 of 62 earlier trial plans with several bathrooms, one could only be reached through another. Now it is none of 196.
- **Storage rooms drawn apart from the house** used to cost good plans. They are now moved against it, and everything is checked again.
- This was the second attempt. The first version of these rules reached only 84.0 % for chosen rooms, because the rules rejected too many plans.
- The first drawing depends a lot on the random seeds: 33 % and 41 % in two runs of earlier versions on the same homes.
- **A mistake this fixes:** in the hall version below, 18 of 426 delivered plans (4.2 %) had an oversized bathroom, closet or utility room, the worst a 52 m² bathroom. These rooms now have a largest size too.
- These are validation homes and made-up wishes, not a final test.

### Homes built around a hall

The plans in the final test below passed every check, but looking at them showed layouts nobody would want: in 48.8 % of the homes with 5 or more rooms, a bedroom could only be reached through a living room, kitchen or similar (real homes: 11.9 %). Now the front door leads into a hall, and the living room, every bedroom and a bathroom open from it. The trained model is the same; the room lists, the naming, the builder and the checks changed.

![The same three requests before and after](docs/v2_hall_before_after.png)

| Validation requests | First drawing | Within 8 | Within 32 |
|---|---|---|---|
| **Up to 18 rooms (425)**, before the largest sizes above | 33.2 % [28.9–37.8] | 88.9 % [85.6–91.6] | **99.1 %** [97.6–99.6] |

- **This is not a final test result.** The version was developed on these validation homes; the test homes were already used for the version below.
- It was the second attempt at a 95 % target. The first reached 90.8 % within 16 drawings, because its minimum room sizes did not suit very small homes.
- An independent check found one delivered plan with a sealed-off corner. A new rule now rejects this; counting it and two similar plans as failures gives 98.4 %.
- The stricter checks need more redraws, but 8 plans are drawn at once, so a drawing that passes took about 2 seconds on a laptop (6 at most in 21 timed requests; one plan, without furniture and files).

![12 random plans of the hall version, before the smaller halls](docs/v2_hall_plans.png)

*12 random validation requests. "Try" is the drawing that passed.*

### Final test on homes it had never seen (version before the hall change)

The numbers in this section belong to commit `8ebc02b`.

Final test on **410 test homes**, run once, with the rules and the 95 % target written down before the test homes were opened. (The test split has 504 floors; the other 94 did not meet version 2's data rules, most often because the rooms in the original drawing leave large gaps or overlap.)

| | First drawing | After automatic redraws (up to 8) |
|---|---|---|
| **All 410 requests** | 51.5 % [46.6–56.3] | **97.1 %** [95.0–98.3] |
| Up to 18 rooms, the app's limit (404) | 52.2 % [47.4–57.1] | **98.0 %** [96.1–99.0] |

*Share of requests that get a plan passing every check, with 95 % Wilson intervals.*

**How to read the two numbers:** the app checks each drawing and redraws by itself if one fails, 2.1 drawings per request on average. 97.1 % is how often the whole app delivers a good plan. It is not the accuracy of one drawing, which is 51.5 %. Real test homes put through the same builder and checks pass 79.0 % of the time.

**The model alone**, in one drawing before any repair: exact number of rooms 95.4 %, median area error 1.7 %.

**Against version 1**, one drawing for each of the same 432 validation homes, measured with version 1's own reader:

| | Median area error | Exact room count |
|---|---|---|
| Version 1 | 37.6 % | 3.2 % |
| Version 2, model output only | 3.4 % | 38.2 % |
| Version 2, repaired plan | 0.6 % | 98.4 % |

The reader merges rooms that touch, so it undercounts the raw output; counted from the shapes, 92.8 % were exact. This comparison was made before the later sampling changes.

![12 random plans from the final test](docs/v2_final_test_plans.png)

*12 random plans delivered in the final test, entrance doors in red. "Try" is the drawing that passed.*

### How it works

1. **Room list.** The app takes the room types and relative sizes from a training home of similar size with the same number of rooms. For 5 or more rooms, only training homes built around a hall are used, and every room gets a name.
2. **Model.** A diffusion transformer (8.7 M parameters) places the corners of every room. It was trained for 80,000 steps, about 2 hours on a Colab T4.
3. **Repair.** Small overlaps and gaps are closed, and the plan is scaled to the requested area.
4. **Builder (ordinary code, no neural network).** It adds walls of fixed thickness, doors, an entrance and windows, using measurements from real training homes. It may swap the names of rooms, extend the hall so that the rooms open from it, and move a detached storage room against the home.
5. **Checks.** If one fails, the app goes back to step 1.

A plan must pass all of these:

- it has the requested number of rooms, and an inside area within 2 % of the request
- the rooms fit together about as tightly as in real homes, and needed only small repairs
- every room can be reached through doors (a garage, storage room or utility room may have its own outside door)
- no living room, kitchen, dining room, hall or bedroom is reached only through a private room such as a bathroom or another bedroom
- with 5 or more rooms, the front door leads into a hall, and the living room, every bedroom and a bathroom open from a hall; in smaller homes, bedrooms and a bathroom open from the living room or a hall
- no bathroom is reached only through another bathroom, and all halls together take at most 16 % of the home (up to 25 % only when there is no other plan)
- a garage has space for a car (at least 11.5 m² and 2.4 m wide)
- no room is unusually small, no bathroom, closet, utility or storage room is unusually large, no room is pinched into two parts, and the building is in one piece
- every living room and bedroom has a window
- a clear path 70 cm wide leads to every main room, bedroom and bathroom

### Limits

- **It learned from Finnish homes.** All training plans come from CubiCasa5K, which is mostly Finnish, with saunas and small bathrooms. Homes elsewhere look different, and the Turkish "3+1" only sets the number of rooms, not a Turkish way of building.
- **Large homes are hard:** in the final test, 19 of 24 requests with 15–18 rooms succeeded, and 2 of 6 with 19 or more. With the hall version it is 21 of 23 validation requests with 15–18 rooms, but they need the most redraws.
- **"Good" means the plan passes the checks above.** No architect has judged the plans, and building regulations are not checked.
- **Similarity to training homes** (5 or more rooms): the typical plan is 50 % similar to its closest training home, and the closest is 81 % (87 % in the final test).
- **The test homes are now used up:** version 2 should not be tuned or tested on them again.

### Run version 2

`python3 start.py` is all you need to use the app ([Try it](#try-it)). It passes options on, such as `--port 7870`. The weights are files of a [release](https://github.com/youssefzuaiter/FloorPlan-Diffusion/releases/tag/weights-v2); each one is checked against its SHA-256 before it is used.

To train or measure it yourself, do the installation and dataset download from [How to Run](#how-to-run) first, then:

```bash
python -m src.v2.data        # builds data/processed/v2/floors.jsonl
```

Train the weights with `notebooks/colab_v2_long.ipynb`, or directly:

```bash
python -m src.v2.train --run outputs/v2/long80k --steps 80000 --batch 64 --ckpt_every 5000 --eval_every 1000
```

```bash
python app_v2.py --ckpt outputs/v2/long80k/step_080000.pt        # http://127.0.0.1:7861
```

To fill building outlines, train further from those weights with `--outline`, and give the app the result:

```bash
python -m src.v2.train --run outputs/v2/outline40k --init outputs/v2/long80k/step_080000.pt --outline --steps 40000 --batch 64 --ckpt_every 5000 --eval_every 1000
python app_v2.py --ckpt outputs/v2/long80k/step_080000.pt --outline_ckpt outputs/v2/outline40k/step_040000.pt
```

To keep rooms, train further from the outline weights with `--keep` (or use `notebooks/colab_v2_keep.ipynb`), and add the result with `--keep_ckpt`:

```bash
python -m src.v2.train --run outputs/v2/keep40k --init outputs/v2/outline40k/step_040000.pt --outline --outline_drop 0.2 --keep 0.9 --stretch 0.12 --steps 40000 --batch 64 --ckpt_every 5000 --eval_every 1000
python app_v2.py --ckpt outputs/v2/long80k/step_080000.pt --outline_ckpt outputs/v2/outline40k/step_040000.pt --keep_ckpt outputs/v2/keep40k/step_040000.pt
```

To score a checkpoint on the validation homes:

```bash
PYTHONPATH=. python scripts/v2_retry_eval.py --ckpt outputs/v2/long80k/step_080000.pt --out outputs/v2/my_eval --seed 1 --tries 32
PYTHONPATH=. python scripts/v2_retry_report.py outputs/v2/my_eval 32
PYTHONPATH=. python scripts/v2_outline_eval.py --ckpt outputs/v2/outline40k/step_040000.pt --out outputs/v2/my_outlines.jsonl --seed 1 --tries 32 --choose
```

Every measurement, target and correction is in [docs/v2_long80k_results.md](docs/v2_long80k_results.md); the plan behind version 2 is in [docs/v1_review_and_v2_plan.md](docs/v1_review_and_v2_plan.md).

---

# Version 1 (the course submission)

Everything below describes version 1, which is unchanged.

![Application: request 80 m², 4 rooms](docs/app_screenshot.jpg)

**Demo:** the temporary online demo from 10 December 2026 has expired. To run the app on your own computer, see [How to Run](#how-to-run).


## Problem

Early floor-plan design is slow to explore by hand. This project asks whether a generative model can draft plausible layouts that follow simple constraints a user types in, and measures honestly how well it does.

## Approach

- **Data:** [CubiCasa5K](https://zenodo.org/record/2613548) (5,000 plans → 6,089 floors after parsing; 81 floors skipped). Each floor is rasterized from its SVG annotation at 10 cm per pixel into a 256×256×3 mask (walls, rooms, doors/openings). Official plan-level split: **5,092 train / 493 validation / 504 test** floors, split by plan number. Seven held-out floors (4 validation, 3 test) still have an identical copy in the training split under another plan number; they were kept and are reported in `docs/leakage_audit_2026-11-29.md`.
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

> Version 1 has **not been scored on the test split (504 floors)**. All quality numbers above are validation estimates. (Version 2 used 410 of these floors for its final test.)

## How to Run

Requires Python 3.12. Versions are pinned in `requirements.txt`.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
python -m src.data.download_cubicasa      # downloads CubiCasa5K from Zenodo, checks MD5
python -m pytest tests/                   # 303 tests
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
app.py                  Gradio application, version 1
app_v2.py               Gradio application, version 2
start.py                installs and starts version 2 with one command
colab_train.ipynb       Colab training notebook
requirements.txt        pinned dependencies
requirements-app.txt    only those that version 2 of the app needs
project_plan.md         decisions and measured results of each phase
src/data/               download, SVG parser, dataset, constraint normalization
src/models/             U-Net, constraint embeddings, training, sampling, ONNX export/inference
src/utils/              room/door reader (topology), validator, 3D mesh generator
src/v2/                 version 2: data, model, training, sampling, builder, checks, furniture, drawing, 3D model, CAD and Blender files, page design
notebooks/              version 2 Colab notebooks
scripts/                evaluation, sampler diagnosis/sweep, best-of-N, leakage audit, real baselines
tests/                  303 pytest tests
docs/                   Colab runbooks, diagnosis notes, leakage audit, report builder
```

## Data and Weights

- **Code:** MIT licence ([LICENSE](LICENSE)). It covers the code only, not the weights and not the data.
- **Data:** CubiCasa5K is licensed CC BY-NC-SA 4.0 and is **not redistributed** here. `src/data/download_cubicasa.py` fetches it; the processed masks are rebuilt on first use.
- **Weights of version 2** (120 MB together) are published as files of a release under **CC BY-NC-SA 4.0**, the licence of the data they were trained on: not for commercial use. With them come the room lists: how many rooms the training homes have, of which kind and size, without their drawings.
- **Weights of version 1:** about 250 MB each (baseline EMA, fine-tune checkpoints) and the 124 MB FP16 ONNX export are kept on Google Drive, not in Git.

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
