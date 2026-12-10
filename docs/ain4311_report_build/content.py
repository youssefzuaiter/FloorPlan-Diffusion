"""Text, tables and figures for sections 1-4 of the report, written as a small block DSL.

Inline markup: **bold**, __italic__, [#Key1,Key2] citation, {ref:label} cross-reference to a table or figure.
Block types: ("p", text), ("p0", text) paragraph without first-line indent, ("bullets", [text, ...]),
("numbered", [text, ...]), ("table", dict), ("figure", dict).
"""

import csv
from collections import Counter
from pathlib import Path

import plan_data as P
import search_data as S

DATA = Path.home() / "floorplan-diffusion" / "data" / "processed" / "cubicasa5k"
_rows = list(csv.DictReader(open(DATA / "index.csv")))
_train = [r for r in _rows if r["split"] == "train"]
_n_train = len(_train)
_rooms = [int(r["room_count"]) for r in _train]
_areas = sorted(float(r["area_m2"]) for r in _train)
_mode, _mode_n = Counter(_rooms).most_common(1)[0]
MODE_SHARE = 100 * _mode_n / _n_train
N_UNRESTRICTED = sum(1 for q in S.QUERIES if q[2] == "none")
SHARE_OVER_15 = 100 * sum(1 for n in _rooms if n > 15) / _n_train
assert len(_rows) == 6089 and _n_train == 5092, "dataset index changed; update the report numbers"


def pct(xs, p):
    k = (len(xs) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


AREA_P5, AREA_MED, AREA_P95 = pct(_areas, 5), pct(_areas, 50), pct(_areas, 95)
ROOM_P5, ROOM_MED, ROOM_P95 = pct(sorted(_rooms), 5), pct(sorted(_rooms), 50), pct(sorted(_rooms), 95)
FLOORS_BY_SUBSET = Counter(r["plan"].split("/")[0] for r in _rows)

SUM = S.SUMMARY
RC = SUM["reason_counts"]

# ----------------------------------------------------------------------------------------------- references
REFS = {
    "RPLAN": "W. Wu, X.-M. Fu, R. Tang, Y. Wang, Y.-H. Qi, and L. Liu, “Data-driven interior plan generation for residential buildings,” __ACM Trans. Graph.__, vol. 38, no. 6, pp. 1–12, 2019, doi: 10.1145/3355089.3356556.",
    "HouseGAN": "N. Nauata, K.-H. Chang, C.-Y. Cheng, G. Mori, and Y. Furukawa, “House-GAN: Relational generative adversarial networks for graph-constrained house layout generation,” in __Computer Vision – ECCV 2020__, ser. Lecture Notes in Computer Science. Cham, Switzerland: Springer, 2020, pp. 162–177, doi: 10.1007/978-3-030-58452-8_10.",
    "HouseGANpp": "N. Nauata, S. Hosseini, K.-H. Chang, H. Chu, C.-Y. Cheng, and Y. Furukawa, “House-GAN++: Generative adversarial layout refinement network towards intelligent computational agent for professional architects,” in __Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)__, 2021, pp. 13627–13636, doi: 10.1109/CVPR46437.2021.01342.",
    "Graph2Plan": "R. Hu, Z. Huang, Y. Tang, O. van Kaick, H. Zhang, and H. Huang, “Graph2Plan: Learning floorplan generation from layout graphs,” __ACM Trans. Graph.__, vol. 39, no. 4, 2020, doi: 10.1145/3386569.3392391.",
    "Liu2022": "J. Liu, Y. Xue, J. Duarte, K. Shekhawat, Z. Zhou, and X. Huang, “End-to-end graph-constrained vectorized floorplan generation with panoptic refinement,” in __Proc. Eur. Conf. Comput. Vis. (ECCV)__, 2022, arXiv:2207.13268.",
    "HouseDiff": "M. A. Shabani, S. Hosseini, and Y. Furukawa, “HouseDiffusion: Vector floorplan generation via a diffusion model with discrete and continuous denoising,” in __Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)__, 2023, pp. 5466–5475, doi: 10.1109/CVPR52729.2023.00529.",
    "Qiu2025": "Z. Qiu, J. Liu, Y. Xia, H. Qi, and P. Liu, “Text semantics to flexible design: A residential layout generation method based on Stable Diffusion model,” arXiv:2501.09279, Jan. 2025.",
    "ChatHD": "S. Qin, C. He, Q. Chen, S. Yang, W. Liao, Y. Gu, and X. Lu, “ChatHouseDiffusion: Prompt-guided generation and editing of floor plans,” arXiv:2410.11908, Oct. 2024.",
    "Stoppani": "L. Stoppani, D. Bacciu, and S. Mokarizadeh, “Boundary-constrained diffusion models for floorplan generation: Balancing realism and diversity,” in __Proc. Eur. Symp. Artif. Neural Netw. (ESANN)__, 2026, arXiv:2602.01949.",
    "GREDiff": "J. Wang, H. Xiong, Z. Yan, M. Gong, and H. Huang, “GRE-Diff: Gaussian room embeddings for structured layout diffusion,” arXiv:2607.08086, Jul. 2026.",
    "Review": "J. Liu, Y. Xue, H. Ni, R. Yu, Z. Zhou, and S. X. Huang, “Computer-aided layout generation for building design: A review,” arXiv:2504.09694, Apr. 2025 (listed as CVMJ 2025).",
    "CubiCasa": "A. Kalervo, J. Ylioinas, M. Häikiö, A. Karhu, and J. Kannala, “CubiCasa5K: A dataset and an improved multi-task model for floorplan image analysis,” in __Image Analysis (SCIA 2019)__, ser. Lecture Notes in Computer Science. Cham, Switzerland: Springer, 2019, doi: 10.1007/978-3-030-20205-7_3, arXiv:1904.01920.",
    "ResPlan": "M. Abouagour and E. Garyfallidis, “ResPlan: A large-scale vector-graph dataset of 17,000 residential floor plans,” arXiv:2508.14006, Aug. 2025.",
    "MSD": "C. van Engelenburg, F. Mostafavi, E. Kuhn, Y. Jeon, M. Franzen, M. Standfest, J. van Gemert, and S. Khademi, “MSD: A benchmark dataset for floor plan generation of building complexes,” in __Proc. Eur. Conf. Comput. Vis. (ECCV)__, 2024, arXiv:2407.10121.",
    "DStruct": "Z. H. Luo, L. Lara, G. Y. Luo, F. Golemo, C. Beckham, and C. Pal, “DStruct2Design: Data and benchmarks for data structure driven generative floor plan design,” arXiv:2407.15723, Jul. 2024.",
    "RLVR": "L. Lara, A. Milios, Z. H. Luo, A. Sharma, G. Y. Luo, C. Beckham, F. Golemo, and C. Pal, “Generative floor plan design with LLMs via reinforcement learning with verifiable rewards,” in __Findings of the Association for Computational Linguistics: ACL 2026__, arXiv:2605.14117, May 2026.",
    "DDPM": "J. Ho, A. Jain, and P. Abbeel, “Denoising diffusion probabilistic models,” in __Advances in Neural Information Processing Systems__, vol. 33, 2020, pp. 6840–6851.",
    "IDDPM": "A. Q. Nichol and P. Dhariwal, “Improved denoising diffusion probabilistic models,” in __Proc. 38th Int. Conf. Mach. Learn. (ICML)__, ser. PMLR, vol. 139, 2021, arXiv:2102.09672.",
    "DDIM": "J. Song, C. Meng, and S. Ermon, “Denoising diffusion implicit models,” in __Int. Conf. Learn. Represent. (ICLR)__, 2021, arXiv:2010.02502.",
    "CFG": "J. Ho and T. Salimans, “Classifier-free diffusion guidance,” arXiv:2207.12598, 2022 (short version at the NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications).",
    "LDM": "R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, “High-resolution image synthesis with latent diffusion models,” in __Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)__, 2022, arXiv:2112.10752.",
    "UNet": "O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional networks for biomedical image segmentation,” in __Medical Image Computing and Computer-Assisted Intervention (MICCAI)__, 2015, arXiv:1505.04597.",
    "KID": "M. Bińkowski, D. J. Sutherland, M. Arbel, and A. Gretton, “Demystifying MMD GANs,” in __Int. Conf. Learn. Represent. (ICLR)__, 2018, arXiv:1801.01401.",
    "CMMD": "S. Jayasumana, S. Ramalingam, A. Veit, D. Glasner, A. Chakrabarti, and S. Kumar, “Rethinking FID: Towards a better evaluation metric for image generation,” arXiv:2401.09603, 2024.",
    "GreenPlanner": "P. Zeng __et al.__, “GreenPlanner: Practical floorplan layout generation via an energy-aware and function-feasible generative framework,” arXiv:2512.00406, Nov. 2025.",
    "R2V": "C. Liu, J. Wu, P. Kohli, and Y. Furukawa, “Raster-to-Vector: Revisiting floorplan transformation,” in __Proc. IEEE Int. Conf. Comput. Vis. (ICCV)__, 2017, pp. 2214–2222, doi: 10.1109/ICCV.2017.241.",
    "Lv": "X. Lv, S. Zhao, X. Yu, and B. Zhao, “Residential floor plan recognition and reconstruction,” in __Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)__, 2021, pp. 16712–16721, doi: 10.1109/CVPR46437.2021.01644.",
    "Zenodo": "“CubiCasa5K dataset,” Zenodo, record 2613548. [Online]. Available: https://zenodo.org/record/2613548 (accessed Oct. 7, 2026).",
}
assert all(k in REFS for k in S.KEEP_KEYS.values())

# ----------------------------------------------------------------------------------------------- helpers
def table(label, caption, widths, header, rows, fs=9, aligns=None, header_fill="E7E6E6", first_col_bold=False, repeat_header=True, note=None, keep=None):
    return ("table", dict(label=label, caption=caption, widths=widths, header=header, rows=rows, fs=fs, aligns=aligns,
                          header_fill=header_fill, first_col_bold=first_col_bold, repeat_header=repeat_header, note=note, keep=keep))


def figure(label, filename, width_in, caption):
    return ("figure", dict(label=label, filename=filename, width_in=width_in, caption=caption))


def fmt_date(w):
    d = P.week_start(w)
    return f"{d.day:02d}.{d.month:02d}"


# ----------------------------------------------------------------------------------------------- tables: requirements
FR_ROWS = [
    ["FR1", "The user can enter the total floor area (m²) and the number of rooms.", "D, T"],
    ["FR2", "The system generates a plan from the two constraints; different random seeds give different alternatives.", "D"],
    ["FR3", "The plan is a 256 × 256 image with three binary channels (walls, rooms, doors and windows) at 10 cm per pixel.", "T"],
    ["FR4", "The system detects each room, reports its area, and builds an adjacency graph and a door-access graph.", "T, M"],
    ["FR5", "The system validates each plan with three checks (connectivity, habitable room size, structural span) and returns VALID or a list of violations.", "T, M"],
    ["FR6", "The system exports a 3D mesh (.obj) with walls 2.8 m high and openings with a lintel above 2.1 m.", "T, D"],
    ["FR7", "A browser interface shows the 2D plan, the validator verdict, the 3D model, and the requested versus the measured area and room count.", "D"],
    ["FR8", "After the model is exported, generation runs on a laptop without internet access.", "D"],
    ["FR9", "Training can be paused and resumed losing at most 1,000 steps, and each run records its seed and configuration.", "T, D"],
]

PR_ROWS = [
    ["PR1", "Room count: share of generated plans whose measured count equals the requested N, and share that differs by at most 1",
     "≥ 40 % and ≥ 80 % (reader ceiling on real floors: 91 % and 100 %)", "To be measured (weeks 6–7)"],
    ["PR2", "Area: median relative error between requested and measured area",
     "≤ 10 % (reader on real floors: median ratio 0.994, 5th–95th percentile 0.976–1.008)", "To be measured (weeks 6–7)"],
    ["PR3", "Constraint metrics compared with two controls: unconditional sampling and shuffled constraints",
     "Clearly better than both controls", "To be measured (weeks 6–7)"],
    ["PR4", "Realism: kernel inception distance (KID) of generated plans against the 504 test floors",
     "Reported for every guidance scale; the scale is chosen at the knee of the adherence–KID trade-off", "To be measured (weeks 6–7)"],
    ["PR5", "Validity: share of generated plans with verdict VALID",
     "≥ 70 % (real validation and test floors: 87.2 %)", "To be measured (weeks 6–7)"],
    ["PR6", "Latency for one plan on the target laptop (50 DDIM steps with guidance)", "≤ 30 s",
     "Met: 13.7 s sampling, 15.1 s end to end (untrained export; weights do not change speed)"],
    ["PR7", "Mesh quality: share of watertight meshes", "100 %", "Met on 122 real floors; about 5 ms per floor for graph and for mesh"],
    ["PR8", "Training budget", "50,000 steps in about 35 GPU-hours on a free-tier T4 GPU", "In progress: step 10,009 of 50,000 on 22 Oct 2026"],
]

CONSTRAINT_ROWS = [
    ["Compute", "The laptop (Apple M2, 8 GB) cannot train the 61.6 M-parameter U-Net: at batch size 8 it needs more than the 9 GiB GPU memory limit (measured 7 Oct 2026). Training uses a free Colab T4 GPU with fp16; sessions are time-limited.",
     "Checkpoints every 1,000 steps on Google Drive, a safe stop and resume mechanism, gradient checkpointing, batch size chosen by a probe (16 on the T4)."],
    ["Data", "5,092 training floors from one data source, annotation noise, and no room types in the image.",
     "Pixel-space model at 256 × 256, flips and rotations as augmentation, no claim beyond this data distribution."],
    ["Resolution", "10 cm per pixel and a 25.6 m canvas; walls are about 15 cm thick, so 1–2 pixels.",
     "63 floors larger than the canvas are skipped, not shrunk; thin walls and doors are the hardest features to generate."],
    ["License", "CC BY-NC-SA 4.0: non-commercial use, derivatives under the same terms.",
     "Academic use only; trained weights and processed data carry the share-alike notice."],
    ["Schedule and team", "One student and a 15-week plan.", "Scope limited to two constraints; one spare week in the plan."],
    ["Scope of validation", "The image does not contain bearing walls, beams, columns or materials.",
     "The validator is a screening tool and is described as such; it does not certify a design."],
]

SEARCH_ROWS = [[str(n), q, restr, str(raw), str(new)] for n, q, restr, raw, new in S.QUERY_ROWS]
SEARCH_ROWS.append(["", "**Total**", "", f"**{SUM['identified']}**", f"**{SUM['screened']}**"])

COMPARE_ROWS = [
    ["Wu et al. [#RPLAN]", "2019, ACM TOG", "Rooms placed first, then walls", "Building boundary", "Boundary needed as input"],
    ["House-GAN [#HouseGAN]", "2020, ECCV", "Relational GAN, room boxes", "Adjacency graph", "Graph input; room boxes only"],
    ["House-GAN++ [#HouseGANpp]", "2021, CVPR", "Iterative GAN refinement", "Graph and previous layout", "Graph input"],
    ["Graph2Plan [#Graph2Plan]", "2020, ACM TOG", "Retrieval of layout graphs, then GNN and CNN", "Boundary, room counts, layout graph", "Depends on retrieval from existing plans"],
    ["Liu et al. [#Liu2022]", "2022, ECCV", "Autoregressive transformer, panoptic refinement", "Room connectivity graph", "Graph input"],
    ["HouseDiffusion [#HouseDiff]", "2023, CVPR", "Transformer diffusion on corner coordinates", "Adjacency graph", "Graph input; vector output, not an image"],
    ["ChatHouseDiffusion [#ChatHD]", "2024, preprint", "LLM, graphormer and diffusion", "Natural-language prompt", "Needs an LLM; reported with IoU"],
    ["Qiu et al. [#Qiu2025]", "2025, preprint", "Stable Diffusion with ControlNet", "Boundary, layout, text", "Not reduced to two numeric constraints"],
    ["Stoppani et al. [#Stoppani]", "2026, ESANN", "Diffusion with boundary cross-attention", "Building boundary", "Boundary input; reports diversity collapse with long training"],
    ["GRE-Diff [#GREDiff]", "2026, preprint", "Diffusion on room Gaussians", "Room types, counts, boundary", "Needs room types"],
    ["DStruct2Design [#DStruct]", "2024, preprint", "Benchmark; fine-tuned language model", "Partial or complete numerical properties", "Text output, not an image generator"],
    ["Lara et al. [#RLVR]", "2026, Findings of ACL", "Language model with verifiable-reward RL", "Numerical requirements", "Language model, not an image generator"],
    ["GreenPlanner [#GreenPlanner]", "2025, preprint", "Generator plus learned evaluator", "Energy and function targets", "Learned, not rule-based, evaluation"],
    ["**This project**", "2026", "Pixel-space diffusion, cross-attention, guidance", "Total area and room count", "Results pending; see Sections 3 and 9"],
]

CONCEPT_ROWS = [
    ["Training compute", "High (about 35 GPU-hours, measured)", "Medium (estimate)", "Low to medium (estimate)"],
    ["Implementation effort", "Low to medium", "Medium to high (autoencoder, conditioning adapters)", "High (graph input, polygon decoding)"],
    ["Fit with the two inputs", "High: the two scalars are the native condition", "Medium", "Low: needs an adjacency graph"],
    ["Fidelity of thin walls and doors", "High: pixel level", "Uncertain: autoencoder blur", "High: exact polygons"],
    ["Data requirement", "CubiCasa5K masks (available)", "Same, plus a pretrained autoencoder", "Graph-annotated vector plans (not used here)"],
]

ENV_ROWS = [
    ["Training", "Google Colab, NVIDIA T4 GPU (16 GB class); PyTorch, Hugging Face Diffusers and Accelerate; fp16 mixed precision", "50,000 training steps; checkpoints on Google Drive"],
    ["Data preparation and tests", "Apple M2 laptop (8 GB unified memory); Python 3.12", "SVG parsing, rasterization, 90 automated tests"],
    ["Inference", "Apple M2 laptop; ONNX Runtime with the Core ML provider (CPU and GPU)", "50 DDIM steps with guidance in about 14 s"],
    ["Interface", "Gradio in a local web browser", "Sliders, 2D plan, validator verdict, 3D viewer"],
]

WP_ROWS = [
    ["WP1", "Project definition and planning", "Requirements, literature review, work plan, risk assessment", "Report sections 1–4 in progress"],
    ["WP2", "Data pipeline", "Processed dataset of 6,089 floors, dataset class with augmentation", "Done"],
    ["WP3", "Generative model", "Constraint encoder, U-Net, training loop, trained EMA weights, sampler", "Code done; training in progress (10,009 of 50,000 steps)"],
    ["WP4", "Analysis, validation and 3D", "Room and graph extraction, validator, mesh generator", "Done"],
    ["WP5", "Deployment and interface", "ONNX FP16 model file, inference loop, Gradio application", "Done with untrained weights; final export after training"],
    ["WP6", "Evaluation and reporting", "Evaluation results, robustness tests, final report and presentation", "Planned for weeks 6–14"],
]

RM_ROWS = [
    ["WP1", "Project definition and planning", "R, A", "C"],
    ["WP2", "Data pipeline", "R, A", "I"],
    ["WP3", "Generative model", "R, A", "I"],
    ["WP4", "Analysis, validation and 3D", "R, A", "I"],
    ["WP5", "Deployment and interface", "R, A", "I"],
    ["WP6", "Evaluation and reporting", "R, A", "C"],
]


def pn_rows():
    c = P.CPM
    rows = []
    for aid, name, _, dur, preds, _ in P.ACTIVITIES:
        rows.append([aid, name, str(dur), ", ".join(preds) if preds else "—", str(c["es"][aid]), str(c["ef"][aid]),
                     str(c["ls"][aid]), str(c["lf"][aid]), str(c["slack"][aid])])
    return rows


def gantt_rows():
    c = P.CPM
    hdr1 = ["Activity"] + [f"W{w}" for w in range(1, P.TOTAL_WEEKS + 1)]
    hdr2 = [""] + [fmt_date(w) for w in range(1, P.TOTAL_WEEKS + 1)]
    rows = []
    fills = {"done": "70AD47", "doing": "5B9BD5", "planned": "BFBFBF"}
    for aid, _, short, dur, preds, status in P.ACTIVITIES:
        crit = aid in c["critical"]
        label = (f"**{aid}**  {short}" + (" *" if crit else ""), {"align": "l"})
        cells = [label]
        for w in range(1, P.TOTAL_WEEKS + 1):
            if c["es"][aid] <= w <= c["ef"][aid]:
                st = status
                if status == "doing" and w > P.NOW_WEEK:
                    st = "planned"
                cells.append(("", {"fill": fills[st]}))
            else:
                cells.append(("", {}))
        rows.append(cells)
    ms = [("**Milestones**", {"align": "l"})]
    mw = {w: m.split(" ")[0] for w, m in P.MILESTONES}
    for w in range(1, P.TOTAL_WEEKS + 1):
        ms.append((f"◆{mw[w]}" if w in mw else "", {"align": "c", "fill": "FFF2CC"} if w in mw else {}))
    rows.append(ms)
    return hdr1, hdr2, rows


def risk_matrix_rows():
    grid = {}
    for rid, _, l, i, _, _ in P.RISKS:
        grid.setdefault((l, i), []).append(rid)
    rows = []
    for imp in range(5, 0, -1):
        row = [(f"**{imp}**", {"align": "c", "fill": "E7E6E6"})]
        for lik in range(1, 6):
            score = lik * imp
            fill = "F4B6B6" if score >= 15 else ("FFE699" if score >= 8 else "C6E0B4")
            row.append((", ".join(grid.get((lik, imp), [])), {"align": "c", "fill": fill}))
        rows.append(row)
    return rows


def risk_rows():
    rows = []
    for rid, risk, l, i, mit, status in P.RISKS:
        status = status.replace("[Boundary-Constrained]", "[#Stoppani]")
        rows.append([rid, risk, str(l), str(i), str(l * i), mit, status])
    return rows


# ----------------------------------------------------------------------------------------------- Section 1
SEC = {}

SEC["1"] = [
    ("p0", "This project develops a constraint-conditioned generative assistant for early-stage residential floor-plan design (project 3 on the AIN 4311 project list, “Generative AI for Architectural Design Assistance”). The user states two numerical constraints, the total floor area in square meters and the number of rooms. A diffusion model then generates a 256 × 256 plan image with three channels (walls, rooms, doors and windows), software extracts the rooms and their connectivity, validates the plan against three spatial rules, and extrudes it into a three-dimensional mesh that a designer can inspect, keep or discard."),
    ("p", "The project slide describes the workflow prompt and constraints, diffusion or layout model, design alternatives, structural validation, designer review. This project keeps that workflow and interprets the prompt as structured numerical constraints (Section 1.2). Section 1 states the need, the problem and the chosen concept; Section 2 gives the work plan; Section 3 describes the two sub-systems; Section 4 describes the dataset. At the time of writing (22 October 2026) the complete pipeline is implemented and covered by 90 automated tests, and the model is in training (step 10,009 of 50,000), so measured results of the trained model appear in later sections. Wherever this report quotes a measurement, it comes either from the real CubiCasa5K data or from the untrained pipeline, and it is labeled as such."),
]

SEC["1.1"] = [
    ("p0", "Early in a residential design, an architect and a client usually fix a few brief-level numbers, such as the total floor area and the number of rooms, and then explore many alternative layouts that satisfy them. Each alternative is drawn by hand or in CAD, so the exploration is slow and iterative. The project brief for this topic describes the same situation: designers need tools that propose concept-level alternatives quickly while keeping spatial and ergonomic principles in view."),
    ("p", "Research on automatic floor-plan generation shows that learned models can produce plausible layouts [#RPLAN,HouseGAN,HouseDiff], but three needs remain open for a tool that a designer could use directly. First, most generators are driven by inputs that already require design work, such as a building boundary or an adjacency (bubble) graph [#HouseGAN,Graph2Plan,HouseDiff]; a designer who only knows the area and the number of rooms has no direct way to use them. Second, numerical requirements are still described as a weak point: the DStruct2Design benchmark [#DStruct] and a 2026 reinforcement-learning approach [#RLVR] both target numerical requirements such as room dimensions and areas, which the latter says existing methods handle poorly. Third, generated plans are often judged with image-similarity measures; only a few works put an automatic feasibility check in the loop, for example the learned evaluator of GreenPlanner [#GreenPlanner]."),
    ("p", "The need addressed by this project is therefore the following: a designer needs to obtain, within seconds and on an ordinary laptop, several plausible floor plans that respect a given total area and number of rooms, together with an automatic indication of whether each plan is spatially consistent and a three-dimensional view that can be shown to a client. The primary users are architecture and design students and small design offices who explore options at the concept stage. The output is a starting point for a designer, not a construction document."),
]

SEC["1.2"] = [
    ("p0", "Formally, let c = (A, N) be a constraint pair, where A is the total floor area in m² and N is the number of rooms. The task is to build a generator G that, given c and a random seed, returns a binary image x ∈ {0, 1}^{3 × 256 × 256} at a fixed scale of 10 cm per pixel, with channel 0 for walls, channel 1 for rooms and channel 2 for doors and windows, such that (i) the area read back from x is close to A, (ii) the number of rooms read back from x is equal or close to N, (iii) x passes the validation rules of Section 3.2, and (iv) x can be converted to a watertight 3D mesh in interactive time. Different seeds must give different plans for the same c, so that the designer receives alternatives."),
    ("p", "Two decisions shape the problem. First, the prompt of the project brief is reduced to the pair (A, N). Both numbers can be measured on the generated image, so adherence can be tested objectively, and no text encoder is needed; a natural-language front end could later translate sentences into the same pair, as LLM-based systems do [#ChatHD]. Second, room types are not part of the image representation, so the model is not asked to decide which room is a kitchen or a bedroom. This keeps the targets simple, and its consequence for the validation rules is discussed in Section 3.2."),
]

FR_DEFS = [
    ("FR1:", "Input:", "the user enters the total floor area (m²) and the number of rooms."),
    ("FR2:", "Generation:", "the system generates a plan from the two constraints, and different random seeds give different alternatives."),
    ("FR3:", "Representation:", "the plan is a 256 × 256 image with three binary channels (walls, rooms, doors and windows) at 10 cm per pixel."),
    ("FR4:", "Analysis:", "the system detects each room, reports its area, and builds an adjacency graph and a door-access graph."),
    ("FR5:", "Validation:", "the system checks each plan with three rules (connectivity, habitable room size, structural span) and returns VALID or a list of violations."),
    ("FR6:", "3D export:", "the system exports a 3D mesh (.obj) with walls 2.8 m high and openings with a lintel above 2.1 m."),
    ("FR7:", "Display:", "a browser interface shows the 2D plan, the validator verdict, the 3D model, and the requested versus the measured area and room count."),
    ("FR8:", "Offline operation:", "after export, generation runs on a laptop without internet access."),
    ("FR9:", "Training:", "training can be paused and resumed, losing at most 1,000 steps, and each run records its seed and configuration."),
]
SEC["1.2.1"] = [
    ("p0", "FR1 to FR9 list the functional requirements of the system."),
    ("defs", FR_DEFS),
]

SEC["1.2.2"] = [
    ("p0", f"The targets in {{ref:tab_pr}} were fixed on 22 October 2026, after training had started but before any checkpoint was evaluated. The reference ceilings come from applying the same measurement code to real floors, because a generator cannot be expected to beat the reader that measures it."),
    table("tab_pr", "Performance requirements and their status on 22 October 2026.", [600, 3000, 3000, 3038], ["ID", "Metric", "Target", "Status"], PR_ROWS, fs=8.5, aligns=["c", "l", "l", "l"]),
    ("p", f"The thresholds of PR1, PR2 and PR5 are the author’s own acceptance levels. They are meant to be demanding enough to show that the conditioning works: a model that ignored its constraints would match the requested room count exactly only about as often as that count is common in the data, and the most frequent count ({_mode} rooms) covers {MODE_SHARE:.0f} % of the training floors. They stay below the ceilings of the reader and of the validator on real floors. If a target is missed, it will be revised only with a written justification in Section 9."),
]

SEC["1.2.3"] = [
    ("p0", "{ref:tab_constraints} summarizes the technical, data and project constraints that bound the design and what each one implies."),
    table("tab_constraints", "Constraints and their consequences for the design.", [1300, 4300, 4038], ["Category", "Constraint", "Consequence for the design"], CONSTRAINT_ROWS, fs=8.5, aligns=["l", "l", "l"], first_col_bold=True),
    ("p", "**Economic impact.** The tool is built with free and open-source software (PyTorch, Hugging Face Diffusers, ONNX Runtime, Gradio, trimesh) and a free cloud GPU, so the direct cost is the student’s time. For a user, the potential benefit is a shorter concept-exploration stage: alternatives that take a designer minutes or hours to sketch appear in about 15 seconds. No saving has been measured in this project and none is claimed. The CC BY-NC-SA 4.0 license of the training data limits the trained model to non-commercial use, so a commercial product would need different data or a license from the data owner."),
    ("p", "**Environmental impact.** Training takes about 35 GPU-hours on a T4, whose board power is 70 W; this is about 2.5 kWh of GPU electricity before data-center overhead. Later use costs about 15 seconds of laptop computation per plan. The project does not evaluate the energy performance of the generated buildings, so a possible environmental benefit from better layouts (for example more compact plans) is not demonstrated. Adding an energy-aware evaluator, as in [#GreenPlanner], is a possible extension."),
    ("p", "**Social impact.** A fast layout assistant lowers the barrier for students and non-experts to explore floor plans and keeps the designer in the loop: the system proposes and a person decides. The main social risk is the use of a concept sketch as a construction drawing. The validator is a screening tool: it knows nothing about bearing walls, beams, columns, materials, fire safety or local regulations, and the project documentation will say so. A second risk is bias: the training plans come from a single data source, so the generated layouts reflect its conventions and should not be assumed to suit other regions or household types. The project uses only the geometry and the space-type class of each drawing element; it does not use personal data."),
]

SEC["1.3"] = [
    ("p0", "This section records how the solution space was explored. Section 1.3.1 describes the literature search, Section 1.3.2 reviews the related work and identifies the research gap, and Section 1.3.3 compares three concepts and selects one."),
]

SEC["1.3.1"] = [
    ("p0", "The search was run on 22 October 2026. It is described in enough detail to be repeated, and every number below is taken from the screening log of the search."),
    ("p0", f"**Search strategy:** {SUM['queries']} searches were run with the help of an AI assistant (see Section 12.3), using a general web search engine, restricted by domain where useful to arXiv, the ACM Digital Library, IEEE Xplore, SpringerLink, the CVF Open Access repository, NeurIPS and PMLR proceedings and OpenReview; {N_UNRESTRICTED} searches were left unrestricted to reach dataset and project pages. Scopus, Web of Science, ScienceDirect and Google Scholar were not searched. The bibliographic record (authors, year, venue) of every retained work was checked against its arXiv page or the Crossref registry."),
    ("p0", f"**Search keywords:** the search strings are listed in {{ref:tab_search}}. Queries 1–10 are topic searches on floor-plan generation, diffusion, constraints, validation and datasets. Queries 11–18 are follow-up searches for foundational works, evaluation metrics, pixel-space and three-dimensional approaches and numerical constraints that the first results pointed to."),
    table("tab_search", "Search strings, domain restrictions and results (22 October 2026).", [450, 5000, 2300, 944, 944], ["No.", "Search string", "Restriction", "Results", "New records"], SEARCH_ROWS, fs=8, aligns=["c", "l", "l", "c", "c"]),
    ("p0", f"**Search period and selection criteria:** publications from 2015 to 2026 were considered, and 2020–2026 was prioritized because diffusion-based floor-plan generation appeared after 2020. Earlier foundational works were kept where the project depends on them. __Inclusion criteria:__ IC1, the work addresses floor-plan or layout generation, the diffusion and conditioning methods used in this project, floor-plan datasets, generation metrics, or floor-plan validation and 3D reconstruction; IC2, the work is published at a peer-reviewed venue, or is a preprint with named authors that provides a dataset, benchmark or method directly relevant to constrained generation or validation; IC3, the work gives enough technical detail to be compared. __Exclusion criteria:__ patents, code repositories and vendor, newsletter, glossary, directory or listing pages; works in other application domains; floor-plan recognition from images, which is a different task; diffusion variants beyond this project’s design choices; and floor-plan generators that are redundant with a retained work of the same method family."),
    ("p0", f"The {SUM['queries']} searches returned {SUM['identified']} results ({{ref:fig_prisma}}). After removing {SUM['duplicates']} duplicates (the same work found through several queries or repositories), {SUM['screened']} distinct records were screened by title and abstract. {SUM['excluded']} were excluded and {SUM['retained']} were retained for detailed analysis. The complete log of the {SUM['screened']} records, with the decision and the reason for each, is delivered with this report as a separate file (AIN_4311_literature_screening_log.csv)."),
    figure("fig_prisma", "fig_prisma.png", 5.9, "PRISMA-style flow of the literature search and screening."),
    ("p0", "**Sample selection statement:** publications from 2020–2026 were prioritized (22 of the 27 retained works), while important earlier foundational studies (5 works, from 2015 to 2019) were also considered. Peer-reviewed studies directly relevant to the research problem and containing sufficient methodological or experimental detail were included; duplicates and non-technical sources were excluded. Seven of the 27 retained works were preprints without a confirmed venue when checked [#Qiu2025,ChatHD,GREDiff,ResPlan,DStruct,GreenPlanner,CMMD]; they are used for context and for dataset or method comparison."),
    ("p0", "**Limitations of the search:** one reviewer screened the records; the search engine is not a bibliographic database, so recall is limited; screening used titles and abstracts; and recent preprints have not been peer-reviewed. The result is a structured survey of the most relevant works, not a systematic review."),
]

SEC["1.3.2"] = [
    ("p0", "The retained works are organized by theme: datasets, generators conditioned on graphs and boundaries, diffusion-based generators, numerical constraints, evaluation and validation, and the generative foundations used in this project. {ref:tab_compare} compares the representative floor-plan studies. A 2025 review of computer-aided layout generation organizes the field by method and by input condition and summarizes the common datasets and metrics [#Review]; the themes below follow a similar division."),
    ("p", "**Datasets.** RPLAN contains more than 80,000 residential plans and was introduced together with a two-stage method that places rooms first and walls second [#RPLAN]; several later generators train on it [#Graph2Plan,HouseDiff,DStruct]. CubiCasa5K contains 5,000 plans annotated with polygons in more than 80 object categories [#CubiCasa]. More recent collections include ResPlan, with 17,000 plans stored as vector geometry and graphs at metric scale [#ResPlan], and Modified Swiss Dwellings, with more than 5,300 plans of building complexes, on which existing generators were found to cope with simple layouts but not with complexes [#MSD]."),
    ("p", "**Generators conditioned on graphs and boundaries.** House-GAN generates rooms as bounding boxes with a relational GAN whose generator and discriminator follow an input graph of room types and adjacencies, and was evaluated on 117,000 floor-plan images [#HouseGAN]. House-GAN++ feeds each generated layout back as the constraint of the next refinement step [#HouseGANpp]. Graph2Plan lets the user give a boundary, room counts and other layout constraints, retrieves matching layout graphs from a database, and converts them to a floor plan with a graph neural network combined with image convolutions [#Graph2Plan]. Liu et al. encode the room graph with a graph convolutional network, produce a rough plan with an autoregressive transformer and polish it with a panoptic refinement network [#Liu2022]."),
    ("p", "**Diffusion-based generators.** HouseDiffusion applies a transformer-based diffusion model to the coordinates of room and door corners, with discrete and continuous denoising and attention masks that follow the input graph, and reports gains over earlier methods on RPLAN [#HouseDiff]. Later systems add a language interface or change the representation. ChatHouseDiffusion combines a large language model, a graphormer and diffusion to generate and edit plans from prompts [#ChatHD]. Qiu et al. build on Stable Diffusion with ControlNet so that users can specify boundaries, layouts and natural-language constraints [#Qiu2025]. GRE-Diff models each room as a spatial Gaussian and supports constraints on room types, room counts and boundary shape [#GREDiff]. Stoppani et al. add a boundary cross-attention module and report that longer training makes the diversity of layouts collapse in a way that FID does not reveal [#Stoppani], which is a direct warning for a small training set."),
    ("p", "**Numerical constraints.** DStruct2Design frames generation as filling in an intermediate data structure of numerical properties, such as room sizes, that may be partial or complete, and provides metrics for how well samples meet them [#DStruct]. Lara et al. fine-tune a language model on real plans and then apply reinforcement learning with verifiable rewards to improve adherence to numerical requirements such as room dimensions and areas, which they describe as poorly handled by existing methods [#RLVR]. The systems reported in both works are based on language models; neither conditions an image diffusion model on global numerical scalars."),
    ("p", "**Evaluation and validation.** Generated plans are commonly scored with the Fréchet inception distance (FID). Jayasumana et al. argue that FID is unreliable because of its Gaussian assumption on Inception features and its sample complexity [#CMMD], and the kernel inception distance (KID) is an unbiased alternative that needs no parametric assumption [#KID]. This project therefore uses KID as its primary realism metric, which also suits the small test split of 504 floors. GreenPlanner pairs a generator with a fast evaluator that predicts energy performance and spatial-functional validity [#GreenPlanner]. For three-dimensional output, Raster-to-Vector and later work recover wall and opening primitives from floor-plan images and extrude them to 3D [#R2V,Lv]; this project works in the opposite direction and extrudes generated masks."),
    ("p", "**Generative foundations.** The model builds on denoising diffusion probabilistic models [#DDPM], on the cosine noise schedule that Nichol and Dhariwal found better than the linear schedule at low resolution [#IDDPM], and on DDIM sampling for generation with fewer steps [#DDIM]. The constraints are injected by cross-attention in the U-Net [#UNet], as in latent diffusion models [#LDM], and sampling uses classifier-free guidance, in which one network is trained with and without the condition and the two predictions are blended at sampling time [#CFG]."),
    table("tab_compare", "Comparison of representative related work.", [1900, 1250, 2300, 1900, 2288],
          ["Work", "Year, venue", "Method", "Conditioning input", "Gap relative to this project"], COMPARE_ROWS, fs=8, aligns=["l", "l", "l", "l", "l"]),
    ("p", "**State of the art, gap and positioning.** The state of the art is dominated by graph- and boundary-conditioned generators and by recent diffusion and language-model systems. Among the 27 retained works, screened at abstract level, none combines the four properties targeted here: conditioning on two global numerical constraints alone; a pixel-space diffusion model that runs offline on a laptop after export; a measured read-back of the requested constraints on the generated image; and automatic topology, code and span checks followed by a 3D mesh. The gap is therefore not a new generator architecture but a measured, constraint-driven and validated pipeline. The project positions itself as a baseline for that pipeline, built on established components [#DDPM,IDDPM,LDM,CFG,UNet], and it does not claim better image quality than the specialised generators above."),
]

SEC["1.3.3"] = [
    ("p0", "Three concepts were considered for the generator. All three share the same analysis, validation and 3D stages (Section 3.2)."),
    ("p", "**Concept 1, pixel-space conditional diffusion.** A U-Net denoiser works directly on the 3 × 256 × 256 mask. The two constraints are encoded as two tokens and enter the U-Net through cross-attention in its bottleneck [#LDM]; classifier-free guidance strengthens the conditioning [#CFG]."),
    ("p", "**Concept 2, latent diffusion.** The mask is compressed by a pretrained autoencoder and a conditional denoiser, for example a Stable Diffusion model with ControlNet-style conditioning as in [#Qiu2025], works in latent space. This lowers the cost per step, but autoencoders pretrained on photographs may blur walls and doors that are one or two pixels wide. This is a hypothesis; it was not tested in this project."),
    ("p", "**Concept 3, vector and graph-conditioned generator.** A HouseDiffusion- or House-GAN++-style model [#HouseDiff,HouseGANpp] outputs room polygons from an adjacency graph and a boundary. The output geometry is exact, but the user must supply a graph, the two constraints are only implicit in it, and training needs vector annotations of the RPLAN type, which this project does not use."),
    ("p", "{ref:tab_concepts} compares the three concepts. The ratings are qualitative judgments by the author; only the compute figure of Concept 1 has been measured. Concept 1 is chosen because it fits the two required inputs directly, keeps wall and door detail at pixel level, and has the lowest implementation risk for one student. Its main cost is training time, which is handled by checkpointed Colab runs (risk R1 in Section 2.6)."),
    table("tab_concepts", "Comparison of the three conceptual solutions.", [2200, 2480, 2480, 2478], ["Criterion", "Concept 1: pixel-space diffusion (chosen)", "Concept 2: latent diffusion", "Concept 3: vector, graph-conditioned"],
          CONCEPT_ROWS, fs=8.5, aligns=["l", "l", "l", "l"], first_col_bold=True),
]

SEC["1.4"] = [
    ("p0", "The system has an offline part, in which the model is prepared and trained, and an online part, which runs on the designer’s laptop ({ref:fig_arch}). The blocks exchange plain data structures: the constraint pair (A, N), a 3 × 256 × 256 binary mask, a list of rooms with two adjacency matrices, a verdict, and a mesh file. {ref:tab_env} lists the execution environments."),
    figure("fig_arch", "fig_architecture.png", 6.1, "Interface diagram of the system: offline preparation and training (top) and online generation, validation and 3D export (bottom)."),
    table("tab_env", "Execution environments of the system.", [1700, 4538, 3400], ["Part", "Environment", "Role"], ENV_ROWS, fs=8.5, aligns=["l", "l", "l"], first_col_bold=True),
    ("p", "{ref:fig_process} shows the process chart of one use of the system. The designer enters the two constraints, and the sampler draws random noise from a seed and runs 50 DDIM steps with classifier-free guidance (scale 7.5, a default that is swept in the evaluation). The result is thresholded at zero into three binary channels, the rooms and the two graphs are extracted, and the validator returns a verdict. The plan is then extruded to a 3D mesh, and the designer reviews the 2D plan, the verdict and the 3D view. If the plan is not satisfactory or not valid, the designer generates again with another seed or other constraints."),
    figure("fig_process", "fig_process.png", 6.1, "Process chart of one generation, validation and review cycle."),
]

# ----------------------------------------------------------------------------------------------- Section 2
SEC["2"] = [
    ("p0", "The project is carried out by one student over a 15-week plan. Week 1 starts on Monday 5 October 2026 and week 15 ends on 17 January 2027. The work is organized in six work packages (Section 2.1) and scheduled as 14 activities whose dependencies give a critical path of 14 weeks, which leaves one spare week (Sections 2.3 and 2.4). On 22 October 2026, in week 3, the core implementation is complete, the model is training and this report is in progress."),
    ("p", "Progress is tracked in a written project plan that records the decisions, the measured results and the open items of every phase, and in an automated test suite that had 90 tests at the time of writing."),
]

SEC["2.1"] = [
    ("p0", "{ref:fig_wbs} shows the work breakdown structure. Its 23 tasks are grouped into six work packages: (1) project definition and planning, (2) data pipeline, (3) generative model, (4) analysis, validation and 3D, (5) deployment and interface, and (6) evaluation and reporting. Work packages 2 to 5 correspond to the software that already exists; work package 6 holds the remaining evaluation work and the report. {ref:tab_wp} gives the deliverable and the status of each package."),
    figure("fig_wbs", "fig_wbs.png", 5.6, "Work breakdown structure of the project."),
    table("tab_wp", "Work packages, deliverables and status on 22 October 2026.", [650, 2300, 3700, 2988], ["WP", "Name", "Deliverable", "Status"], WP_ROWS, fs=8.5, aligns=["c", "l", "l", "l"]),
]

SEC["2.2"] = [
    ("p0", "This is an individual project, so all the tasks in the work breakdown structure are carried out by one student, Youssef Zuaiter. Therefore, a responsibility matrix is not applicable."),
]

SEC["2.3"] = [
    ("p0", "{ref:tab_pn} lists the 14 activities with their durations in weeks and their predecessors, and {ref:fig_pn} shows the resulting activity-on-node network with the earliest and latest start and finish weeks. The forward and backward pass give a project duration of 14 weeks. The critical path, where the slack is zero, is B → C → D → G → J and K (in parallel) → L → M → N. Activities A, E, F, H and I have between one and three weeks of slack, and week 15 is an additional buffer beyond the network."),
    table("tab_pn", "Activities of the project network (durations and times in weeks; ES/EF = earliest start/finish, LS/LF = latest start/finish).", [450, 3938, 650, 1100, 500, 500, 500, 500, 700],
          ["ID", "Activity", "Dur.", "Pred.", "ES", "EF", "LS", "LF", "Slack"], pn_rows(), fs=8, aligns=["c", "l", "c", "c", "c", "c", "c", "c", "c"]),
    figure("fig_pn", "fig_network.png", 6.1, "The project network (activity on node) with the critical path in red."),
    ("p", "The longest activity on the critical path is the 50,000-step training (D, three weeks), because it depends on free-tier GPU sessions. Any delay there moves the end date directly, which is why risk R6 is monitored (Section 2.6). The durations of completed activities are actual; those of future activities are estimates."),
]

SEC["2.4"] = [
    ("p0", "{ref:tab_gantt} shows the Gantt chart of the project. Week 1 starts on Monday 5 October 2026, and the header gives the first day of each week (day.month). Completed work is green, work in progress is blue and planned work is grey. A red vertical line marks the current week (week 3, 22 October 2026), a diamond marks a milestone, and an asterisk after an activity marks the critical path. The milestones are: M1, core code complete (8 October); M2, report sections 1–4 due (23 October); M3, training complete (end of week 5); M4, evaluation complete (end of week 7); M5, integration complete (end of week 11); M6, final report and demonstration (week 14)."),
    ("gantt_image", dict(label="tab_gantt", caption="Gantt chart of the project (15 weeks, from 5 October 2026).", filename="gantt.png", width_in=6.3)),
    ("p", "Two aspects of the plan are worth noting. The three activities that need the trained model (G, H and J/K) cannot start before week 6, so the early weeks are used for the report and for the first part of the training. The plan also keeps one full week after the last activity (week 15) as a buffer for the risks R1 and R6."),
]

LVL = {"Very low": "92D050", "Low": "FFFF66", "Medium": "FFC000", "High": "FF5050", "Very high": "C00000"}


def lvl(name, bold=False):
    return (name, {"fill": LVL[name], "align": "c", "bold": bold or name == "Very high", "color": "FFFFFF" if name == "Very high" else None})


RISK_MATRIX_ROWS = [
    [("Likely", {"bold": True}), lvl("Medium"), lvl("High"), lvl("Very high")],
    [("Possible", {"bold": True}), lvl("Low"), lvl("Medium"), lvl("High")],
    [("Unlikely", {"bold": True}), lvl("Very low"), lvl("Low"), lvl("Medium")],
]
_LEVEL = {("Likely", "Moderate"): "High", ("Possible", "Major"): "High", ("Likely", "Minor"): "Medium", ("Possible", "Moderate"): "Medium",
          ("Unlikely", "Major"): "Medium", ("Unlikely", "Moderate"): "Low"}
_PROB = {1: "Unlikely", 2: "Unlikely", 3: "Possible", 4: "Likely", 5: "Likely"}


def risk_table_rows():
    """Columns: ID, failure event, probability, severity, risk level, plan of action (with the status on 22 October)."""
    spec = {  # id: (probability, severity, level) exactly as in the submitted report
        "R1": ("Likely", "Moderate", "High"), "R2": ("Possible", "Major", "High"), "R3": ("Possible", "Major", "High"),
        "R4": ("Likely", "Minor", "Medium"), "R5": ("Possible", "Moderate", "Medium"), "R6": ("Possible", "Major", "High"),
        "R7": ("Unlikely", "Moderate", "Low"), "R8": ("Unlikely", "Major", "Medium"), "R9": ("Unlikely", "Moderate", "Low")}
    rows = []
    for rid, risk, l, i, mit, status in P.RISKS:
        prob, sev, level = spec[rid]
        status = status.replace("[Boundary-Constrained]", "[#Stoppani]")
        status = status if status.endswith(".") else status + "."
        rows.append([(rid, {"align": "c"}), risk, (prob, {"align": "c"}), (sev, {"align": "c"}), lvl(level), f"{mit} Status on 22 Oct 2026: {status}"])
    return rows


SEC["2.6"] = [
    ("p0", "Each risk is rated by its probability (unlikely, possible or likely) and its severity (minor, moderate or major). The risk level is read from the risk matrix in {ref:tab_riskmatrix}, and {ref:tab_risks} lists the nine risks with their plan of action. 4 risks are rated high or very high: R1 (training interrupted), R2 (constraints not followed), R3 (memorization) and R6 (compute shortage). The most serious is R2, because a model that ignores its constraints would weaken the main claim of the project."),
    table("tab_riskmatrix", "Risk matrix (probability against severity; the colour shows the risk level).", [2300, 2446, 2446, 2446], ["Probability \\ Severity", "Minor", "Moderate", "Major"],
          RISK_MATRIX_ROWS, fs=9.5, aligns=["l", "c", "c", "c"], header_fill="E7E6E6"),
    table("tab_risks", "Risk assessment: probability, severity, risk level and plan of action.", [450, 2000, 1050, 850, 850, 4438],
          ["ID", "Failure event", "Probability", "Severity", "Risk level", "Plan of action"], risk_table_rows(), fs=8, aligns=["c", "l", "c", "c", "c", "l"]),
]

# ----------------------------------------------------------------------------------------------- Section 3
SEC["3"] = [
    ("p0", "The template asks for at least two sub-systems that correspond to work groups. Because this is an individual project, the two sub-systems are two technical work groups with distinct tools. Sub-system 1 creates plan images from constraints; sub-system 2 turns an image into validated, inspectable and deployable output. Their only interface is the three-channel mask together with the constraint pair, which is why they could be developed and tested independently; the 90 automated tests cover both."),
]

SEC["3.1"] = [
    ("p0", "Sub-system 1 turns the constraint pair into a plan image. It contains the data interface (Section 4), the constraint encoder, the U-Net denoiser, the training procedure and the guided sampler."),
]

SEC["3.1.1"] = [
    ("p0", "{ref:tab_sr1} lists the requirements of this sub-system, derived from the system requirements in Section 1.2."),
    table("tab_sr1", "Requirements of Sub-system 1.", [800, 6800, 2038], ["ID", "Requirement", "Linked to"], [
        ["SR1-1", "Accept the area and the room count and return a 256 × 256 three-channel mask; different seeds give different plans.", "FR1, FR2, FR3"],
        ["SR1-2", "Run offline after export; training is pausable and resumable with at most 1,000 steps lost.", "FR8, FR9"],
        ["SR1-3", "Follow the constraints, beat the two controls, and keep realism measurable with KID.", "PR1–PR4"],
        ["SR1-4", "Complete 50,000 training steps on one free-tier T4 GPU in about 35 GPU-hours.", "PR8"],
        ["SR1-5", "Make training reproducible: fixed random seed, saved configuration and logs.", "—"],
    ], fs=9, aligns=["c", "l", "c"]),
]

SEC["3.1.2"] = [
    ("p0", "The generator is a denoising diffusion probabilistic model [#DDPM]. In the forward process a clean mask x₀ with values in {−1, 1} is corrupted to x_{t} = √ᾱ_{t} · x_{0} + √(1 − ᾱ_{t}) · ε, with ε ~ N(0, I) and t ∈ {0, …, 999}, where the cumulative signal level ᾱ_{t} follows a cosine schedule [#IDDPM]. The network ε_{θ}(x_{t}, t, c) predicts the noise ε from the noisy mask, the time step and the constraints c, and is trained by minimizing the mean squared error L = E ‖ε − ε_{θ}(x_{t}, t, c)‖² [#DDPM]."),
    ("p", "To enable classifier-free guidance [#CFG], the whole constraint vector is replaced by learned null tokens ∅ with probability 0.1 during training. At sampling time the noise estimate is ε̂ = ε_{θ}(x_{t}, t, ∅) + s · (ε_{θ}(x_{t}, t, c) − ε_{θ}(x_{t}, t, ∅)), with a default guidance scale s = 7.5, and DDIM sampling [#DDIM] with 50 steps replaces the 1,000-step ancestral sampler. The guidance scale is a default, not a measured choice; it is swept in the evaluation (Section 3.1.6). Model weights are tracked with an exponential moving average (decay 0.9999 with warm-up), and the averaged weights are used for generation."),
    ("p", "The implementation uses PyTorch, the Hugging Face Diffusers library (a conditional 2D U-Net and the DDPM scheduler) and Accelerate for mixed precision and checkpointing. Training uses fp16 mixed precision and gradient checkpointing so that the model fits in the memory of one T4 GPU."),
]

SEC["3.1.3"] = [
    ("p0", "**Where the constraints enter.** Area and room count are global properties of the whole plan, not spatially aligned features. They are therefore not concatenated to the image as extra channels but encoded as two tokens and attended to in the lowest-resolution block of the U-Net (32 × 32), where a single attention layer is cheap and every spatial position can read both tokens. Alternatives, such as attention at several resolutions or feature-wise modulation, were not tested; comparing them is possible future work."),
    ("p", "**Encoding.** The area enters as its logarithm, normalized to [0, 1] with bounds taken from the training split only, then expanded with Fourier features and an MLP so that nearby areas have similar embeddings. The room count is an integer embedded by a learned table. Each of the two tokens has a learned null counterpart, and the whole pair is replaced by the nulls with probability 0.1 during training, which makes the unconditional prediction available to guidance."),
    ("p", "**Representation.** The output is a three-channel pixel mask. Walls are drawn at pixel level and doors and windows have their own channel, so thin structures are modeled directly; the price is a larger network than a latent model would need (Concept 1 of Section 1.3.3)."),
]

SEC["3.1.4"] = [
    ("p0", "{ref:fig_model} shows the architecture and {ref:tab_model} lists its main parameters. The U-Net has four levels of 64, 128, 256 and 512 channels, with two ResNet layers per level, and the cross-attention layer sits only in the middle block, which works at 32 × 32 pixels."),
    figure("fig_model", "fig_model.png", 6.1, "Architecture of the constraint encoder and of the U-Net denoiser."),
    table("tab_model", "Main parameters of the generative model.", [2600, 7038], ["Component", "Specification"], [
        ["Input and output", "3 × 256 × 256 (noisy mask in, noise estimate out)"],
        ["Backbone", "Diffusers 2D conditional U-Net; block widths 64, 128, 256, 512; resolutions 256 to 32 pixels; 2 ResNet layers per block"],
        ["Cross-attention", "Only in the middle block (512 channels, 32 × 32), 8 heads of 64 dimensions"],
        ["Constraint encoder", "Two tokens of 512 dimensions: area through Fourier features and an MLP, room count through a learned embedding (clamped at 64); learned null tokens"],
        ["Size", "61.6 million parameters"],
        ["Diffusion process", "1,000 steps, cosine noise schedule, noise (ε) prediction"],
        ["Sampler", "DDIM, 50 steps; classifier-free guidance with a default scale of 7.5"],
    ], fs=8.5, aligns=["l", "l"], first_col_bold=True),
]

SEC["3.1.5"] = [
    ("p0", "The sub-system is implemented in three Python modules: the model and the constraint encoder, the training loop, and the sampler. {ref:tab_train} gives the training configuration. Training runs on a Google Colab T4 GPU; the notebook unpacks the code and the processed data from one archive, probes the largest batch size that fits (16, 12, 8 or 4), trains, and writes a full-state checkpoint to Google Drive every 1,000 steps (the newest three are kept, about 1 GB each). Running the notebook again resumes from the newest checkpoint, and a STOP file in the run folder makes the trainer save a checkpoint and exit cleanly."),
    table("tab_train", "Training configuration of the baseline run.", [3200, 6438], ["Parameter", "Value"], [
        ["Optimizer", "AdamW, learning rate 1e-4, weight decay 0.01, 500 warm-up steps then constant, gradient clipping at 1.0"],
        ["Batch size and steps", "16 (chosen by the probe on the T4); 50,000 steps"],
        ["Precision and memory", "fp16 mixed precision with gradient checkpointing"],
        ["Exponential moving average", "Decay 0.9999 with warm-up (power 0.75)"],
        ["Guidance dropout", "Whole constraint vector replaced by null tokens with probability 0.1"],
        ["Augmentation", "Random flips and 90° rotations (all 8 symmetries, uniformly), training split only"],
        ["Random seed", "0"],
        ["Speed", "About 2.8 s per step in the current run (2.6 s measured earlier), so about 35 GPU-hours in total"],
    ], fs=8.5, aligns=["l", "l"], first_col_bold=True),
    ("p", "On 22 October 2026 the run reached step 10,009 and was paused with a checkpoint saved. The mean training loss (mean squared error of the noise estimate) lay between 0.0015 and 0.0026 over steps 9,300 to 10,000 and was 0.0017 at step 10,000. A low training loss does not by itself show that plans follow their constraints; that is evaluated in Section 9. The problems met while setting up the training (Kaggle datasets that mounted only part of the files, lost sessions, an incompatible preinstalled library on Colab and an EMA device error when resuming) are recorded in Section 7."),
]

SEC["3.1.6"] = [
    ("p0", "**What can be stated now.** The automated tests of this sub-system pass: tensor shapes, the null-token behavior of the encoder, the guided sampler, checkpoint saving, resuming and the STOP file, and a test that runs the Colab notebook cells on fixture data, first from scratch and then as a resumed session. The run has not stopped on a non-finite loss (the trainer is written to stop if one occurs), and it resumed correctly from a checkpoint at step 2,000. Nothing can yet be said about sample quality or constraint adherence."),
    ("p", "**Planned evaluation** ({ref:tab_eval1}). It is done on the final EMA weights, on the 504 test floors and on a grid of constraint pairs that the model did not see. The guidance scale and the checkpoint are chosen on the validation split, and the test split is used once."),
    table("tab_eval1", "Planned evaluation of sub-system 1.", [2200, 3700, 2038, 1700], ["Test", "Metric", "Pass criterion", "Weeks"], [
        ["Constraint adherence", "Exact and ±1 match of room count, median relative area error, against the two controls", "PR1, PR2, PR3", "6–7"],
        ["Realism", "KID against the test floors, for each guidance scale", "PR4 (reported)", "6–7"],
        ["Guidance sweep", "Adherence and KID for a range of guidance scales", "Choose the knee", "6–7"],
        ["Memorization", "Highest mask IoU between a generated plan and any training plan", "Distribution reported", "7"],
        ["Rare constraints", "Adherence for combinations rare in training, such as small area with many rooms", "Report where it breaks", "8–9"],
    ], fs=8.5, aligns=["l", "l", "l", "c"], first_col_bold=True),
]

SEC["3.2"] = [
    ("p0", "Sub-system 2 turns a generated mask into a result that a designer can use. It extracts the rooms and the room graphs, validates the plan, builds the 3D mesh, and packages the model for offline use in a browser application."),
]

SEC["3.2.1"] = [
    ("p0", "{ref:tab_sr2} lists the requirements of this sub-system, derived from the system requirements in Section 1.2."),
    table("tab_sr2", "Requirements of Sub-system 2.", [800, 6800, 2038], ["ID", "Requirement", "Linked to"], [
        ["SR2-1", "Extract each room with its area and build the adjacency and the door-access graphs.", "FR4"],
        ["SR2-2", "Validate each plan with three checks and return VALID or a list of violations; calibrate the checks on real plans.", "FR5, PR5"],
        ["SR2-3", "Export a watertight 3D mesh with walls 2.8 m high and openings.", "FR6, PR7"],
        ["SR2-4", "Provide a browser interface and run offline on a laptop after export.", "FR7, FR8"],
        ["SR2-5", "Produce one plan in at most 30 s on the target laptop.", "PR6"],
    ], fs=9, aligns=["c", "l", "c"]),
]

SEC["3.2.2"] = [
    ("p0", "Rooms are found with OpenCV contour and connected-component analysis and NumPy array operations. The 3D mesh is built with the trimesh library. For deployment, the trained PyTorch model is exported to ONNX (opset 17), converted to 16-bit floating point with the onnxconverter-common package, and run with ONNX Runtime, which uses the Core ML provider on Apple silicon and the CUDA provider where available. The interface is a Gradio application. These choices follow the project preference for free, locally run tools."),
]

SEC["3.2.3"] = [
    ("p0", "**Rooms and graphs.** A room is a 4-connected region of the room channel after the wall channel is removed. The rasterizer clears a one-pixel outline around every room so that open-plan spaces that touch without a wall stay separate regions; without this, only 21 % of real floors showed their labeled room count. Two rooms are adjacent if they share a wall of at least 0.5 m or an open boundary. The access graph also requires a door or window on the shared wall, or an open boundary. Contacts at a corner do not count."),
    ("p", "**Validation rules.** (1) Topology: every room must be reachable from the largest room through the adjacency graph (breadth-first search). (2) Code compliance: at least one room of at least 8 m². This rule was first specified per room. On 997 real validation and test floors it flagged 98.2 %, because 55 % of real rooms are smaller than 8 m² (median 3.4 m²: bathrooms, toilets, closets, entries) and the mask carries no room types that would allow exempting them. The rule is therefore applied per plan, and then flags 0.6 % of real floors. (3) Structural span: for every room pixel, the clear distance between parallel walls along its row and its column is measured, and a pixel is unsupported if both distances exceed 10 m. This is a screening heuristic, not a structural analysis."),
    ("p", "**3D mesh.** The wall channel minus the door and window channel is covered by disjoint rectangles, and each rectangle is extruded to a box 2.8 m high. Openings are gaps up to 2.1 m high with a lintel box above, and an optional floor slab can be added. Windows get no sill because the mask cannot tell doors from windows."),
]

SEC["3.2.4"] = [
    ("p0", "{ref:fig_analysis} shows the analysis and validation pipeline. For deployment, the averaged weights are exported to ONNX with a fixed batch of 2, so that one network call contains the conditional and the null-conditioned pass of classifier-free guidance. The model is converted to FP16 with 32-bit inputs and outputs and run through ONNX Runtime, whose execution provider is chosen automatically (CUDA, then Core ML, then CPU)."),
    figure("fig_analysis", "fig_analysis.png", 6.1, "Analysis, validation and 3D pipeline of sub-system 2."),
]

SEC["3.2.5"] = [
    ("p0", "The sub-system is implemented in modules for room and graph extraction, mesh generation, the validator, the ONNX export, the ONNX sampling loop and the Gradio application, and is covered by automated tests. The export is checked against the PyTorch model and fails if the outputs differ by more than 2 % of the output range; the measured difference is 0.24 %. A bug of the FP16 converter, which retyped cast nodes to 16 bits while they still targeted 32 bits and made the model fail to load, was fixed in the export code. {ref:tab_speed} gives the measured speed."),
    table("tab_speed", "Sampling speed on the Apple M2 laptop (61.6 M-parameter U-Net, 256 px, guidance on, measured 8 October 2026).", [4400, 2200, 3038], ["Runtime", "Per DDIM step", "50 steps"], [
        ["ONNX FP16, Core ML (CPU and GPU)", "0.27 s", "13.7 s (15.1 s end to end in the app)"],
        ["ONNX FP16, CPU", "4.35 s", "about 218 s"],
        ["ONNX FP32, CPU", "4.59 s", "about 230 s"],
        ["ONNX FP16, Core ML including the Neural Engine", "18.6 s", "not measured"],
        ["ONNX FP32, Core ML default format", "66.9 s", "not measured"],
    ], fs=8.5, aligns=["l", "c", "l"]),
    ("p", "Half precision alone barely helps on the CPU; the speed-up comes from running the FP16 graph on the GPU through Core ML. The Neural Engine setting is much slower for this model, so it is not used."),
]

SEC["3.2.6"] = [
    ("p0", "The analysis and validation code was evaluated on real CubiCasa5K floors, which gives the ceiling that generated plans can be compared with later ({ref:tab_eval2}). Room count and area read back from the masks, and the meshes, were measured on 122 real floors; the validator was run on 997 real validation and test floors. Every flag on a real plan is either a false alarm or a deliberately strict rule."),
    table("tab_eval2", "Measurements of sub-system 2 on real floors (no generated plans yet).", [4000, 1700, 3938], ["Measurement", "Result", "Comment"], [
        ["Room count read back equals the label (122 floors)", "91 %", "Within ±1 room on 100 % of floors"],
        ["Measured area divided by labeled area (122 floors)", "median 0.994", "5th–95th percentile 0.976–1.008"],
        ["Meshes watertight (122 floors)", "all", "About 5 ms per floor for the graph and for the mesh"],
        ["Topology check flags (997 floors)", "6.7 %", "Detached outbuildings drawn on the same floor, slivers"],
        ["Door-access check flags (optional, 997 floors)", "about 23 %", "Closets and wardrobes with no annotated door"],
        ["8 m² per room, as first specified (997 floors)", "98.2 %", "Rejected: 55 % of real rooms are smaller"],
        ["At least one room of 8 m², adopted (997 floors)", "0.6 %", "Real plans with no habitable-size room"],
        ["Span above 10 m (997 floors)", "6.1 %", "4.6 % not enclosed by walls in either direction, 1.5 % true spans"],
        ["All checks pass, VALID (997 floors)", "87.2 %", "1.7 % under the per-room rule"],
    ], fs=8.5, aligns=["l", "c", "l"]),
    ("p", "The 87.2 % pass rate on real plans is the ceiling for PR5. The same measurements on generated plans are planned for weeks 6–7, together with the evaluation of sub-system 1. The code is covered by the 90 automated tests."),
]

# ----------------------------------------------------------------------------------------------- Section 4
SEC["4"] = [
    ("p0", "The project uses one public dataset, CubiCasa5K [#CubiCasa], and no data collected by the project itself. This section describes the source, the content and the quality of the data, how it was prepared and how leakage between training and evaluation is prevented. Every number was computed from the processed files of the project on 22 October 2026."),
]

SEC["4.1"] = [
    ("p0", "CubiCasa5K is a floor-plan image dataset with polygon annotations in more than 80 object categories, created by CubiCasa and described by Kalervo et al. [#CubiCasa]. The archive was obtained from the Zenodo record 2613548 [#Zenodo] (file cubicasa5k.zip, 5.5 GB, MD5 0ce0b203d1e3c125b51087b219bd23b9, checked after the download) on 7 October 2026. The data are public and distributed under the license CC BY-NC-SA 4.0, which allows non-commercial use and requires derivatives to carry the same license. The project therefore uses the data for academic work only, and the processed masks and the index, which are derived data, keep the same license. The dataset is third-party public data; the project collected no data of its own, and no synthetic or proprietary data are used."),
]

_fs = FLOORS_BY_SUBSET
SEC["4.2"] = [
    ("p0", f"{{ref:tab_data}} summarizes the data after processing, and {{ref:fig_samples}} shows examples. A sample is one floor: a drawing with several floors is split into one sample per floor, because two floors in one 256 × 256 image would corrupt both the area and the room count. Of the 5,000 plans, 4,952 contribute at least one floor and 994 contribute two or more."),
    table("tab_data", "Summary of the CubiCasa5K data used in this project.", [3000, 6638], ["Property", "Value"], [
        ["Original plans", "5,000, with the official split of 4,200 training, 400 validation and 400 test plans"],
        ["Original subsets (plans)", "high_quality_architectural 3,732; high_quality 992; colorful 276"],
        ["Annotation", "Polygons for rooms, walls, doors, windows, railings and other objects, in more than 80 object categories"],
        ["Samples (floors) kept", f"6,089: training 5,092, validation 493, test 504 (by subset, in the order above: {_fs['high_quality_architectural']:,} / {_fs['high_quality']:,} / {_fs['colorful']:,})"],
        ["Floors skipped", "81: 63 larger than the 25.6 m canvas and 18 with no indoor room"],
        ["Sample format", "Three binary channels, 256 × 256 pixels, 10 cm per pixel, centered; cache of 6,089 PNG files, 24 MB"],
        ["Labels", "Total indoor floor area (m²) and room count"],
        ["Area, training floors", f"Median {AREA_MED:.0f} m², 5th–95th percentile {AREA_P5:.0f}–{AREA_P95:.0f} m², range 6.5–272 m²"],
        ["Room count, training floors", f"Median {ROOM_MED:.0f}, 5th–95th percentile {ROOM_P5:.0f}–{ROOM_P95:.0f}, range 1–29"],
        ["Storage", "Raw archive 5.5 GB; processed masks and index 24 MB"],
    ], fs=8.5, aligns=["l", "l"], first_col_bold=True),
    figure("fig_samples", "fig_samples.png", 6.1, "Four real training floors (top, with their area and room count) and the three channels of the second one (bottom left)."),
    figure("fig_dist", "fig_distributions.png", 6.0, "Distribution of floor area and room count over the 5,092 training floors."),
]

SEC["4.3"] = [
    ("p0", "{ref:tab_feat} describes the variables. The three mask channels are the target of the model; the area and the room count are the conditions."),
    table("tab_feat", "Variables of the processed dataset.", [1900, 3600, 2500, 1638], ["Variable", "Meaning", "Type, unit, range", "Role"], [
        ["Channel 0, walls", "Wall polygons", "Binary, rescaled to {−1, 1}", "Generated"],
        ["Channel 1, rooms", "Interiors of indoor rooms, with a one-pixel outline cleared so that touching rooms stay separate", "Binary, rescaled to {−1, 1}", "Generated"],
        ["Channel 2, doors and windows", "Door and window polygons (they also lie in the wall channel)", "Binary, rescaled to {−1, 1}", "Generated"],
        ["Area A", "Sum of the areas of the indoor room polygons", "m², 6.5–272; log-normalized to [0, 1] with training-split bounds", "Condition"],
        ["Room count N", "Number of indoor space polygons of at least 0.25 m² (outdoor spaces and carports excluded)", "Integer, 1–29; embedded with clamping at 64", "Condition"],
        ["Split", "Official plan-level split", "train, val, test", "Evaluation only"],
    ], fs=8.5, aligns=["l", "l", "l", "l"], first_col_bold=True),
]

SEC["4.4"] = [
    ("p0", "The data were checked for the problems below. The results come from the parser log and from checks on the processed files."),
    ("bullets", [
        "**Missing values.** The labels are computed from the geometry, so none are missing. 18 floors have no indoor room and were skipped.",
        "**Duplicate records.** In the 1,020 plans with two or more floors drawn (994 of them keep at least two floors after skipped floors are removed), the floors are drawn side by side in one image and the image file of the second floor is byte-identical to that of the first (as seen in the plans inspected). Each floor is parsed from its own drawing group, so no floor is counted twice. A search for duplicate and near-duplicate floors across the splits was made on 29 November 2026; its result is in Section 4.6.",
        "**Outliers.** 63 floors are larger than the 25.6 m canvas and were skipped instead of shrunk, because shrinking would break the link between pixel area and real area. The largest kept floor has 272 m² and the largest room count is 29. Spaces below 0.25 m² (annotation slivers) are dropped.",
        "**Incorrect or ambiguous labels.** The room-count label follows one rule (indoor spaces of at least 0.25 m², all space types including closets, bathrooms and undefined spaces). On 122 real floors the room count read back from the mask equals the label for 91 % of the floors (within ±1 for all) and the area ratio has median 0.994. The span check found that 4.6 % of the floors are not enclosed by walls in either direction, which points to annotation gaps.",
        f"**Class imbalance.** There are no class labels; the conditioning variables are skewed instead. The most common room count ({_mode}) covers {MODE_SHARE:.0f} % of the training floors, and counts above 15 cover {SHARE_OVER_15:.0f} %; areas above {AREA_P95:.0f} m² are the top 5 %. Combinations in the tails, such as a small area with many rooms, are rare and are tested separately.",
        "**Corrupted files or invalid records.** All 5,000 SVG files parse and no corrupted file was found. 81 floors were skipped for the reasons above.",
        "**Inconsistent units or schemas.** The SVG files carry no unit attribute. In each of 10 sampled plans, room polygons match their own dimension labels (for example “6.02 m × 4.25 m”) at exactly 1.000 unit per centimeter, so one SVG unit is one centimeter; door openings measure 67–94 units (10th–90th percentile) and walls about 15 units. This was checked on 10 plans, not on all.",
        "**Origin of the plans.** The dataset paper is listed on the Aalto University research portal (Finland), and the plans are believed to come from one regional market; this is still to be confirmed and is stated as a limitation (risk R4).",
    ]),
]

SEC["4.5"] = [
    ("p0", "The data are prepared once and cached. The steps are:"),
    ("numbered", [
        "**Parse.** Each drawing is parsed with BeautifulSoup and lxml. Each floor group is one sample; rooms, walls, doors and windows are read from their groups. Outdoor spaces and carports are not drawn or counted, railings are not drawn, and indoor spaces below 0.25 m² are dropped.",
        "**Rasterize.** The floor is drawn on a 256 × 256 canvas at 10 cm per pixel (25.6 m), centered on its bounding box. A floor larger than the canvas is skipped. {ref:tab_res} shows the trade-off behind 10 cm: coverage of the floors against the width of the walls.",
        "**Channels.** Walls, rooms and doors/windows are three binary channels. Every room outline is cleared in the room channel so that rooms that touch stay separate regions.",
        "**Labels.** The area in m² and the room count are computed from the polygons.",
        "**Normalize.** Masks are rescaled from {0, 1} to {−1, 1}. The area is converted to its logarithm and normalized to [0, 1] with the minimum and maximum of the training split. The room count is embedded as an integer.",
        "**Augment.** In training only, each sample gets a random flip and a random 90° rotation (all 8 symmetries with equal probability). Both constraints are unchanged by these operations.",
        "**Split and cache.** The official plan-level split is kept. Masks are stored as PNG files with an index (split, plan, floor, mask path, area, room count, width, height).",
    ]),
    table("tab_res", "Share of floors that fit the canvas at three resolutions.", [3000, 3319, 3319], ["Resolution", "Floors that fit", "Comment"], [
        ["8 cm per pixel", "96.0 %", "Canvas of 20.5 m; walls about 2 pixels wide"],
        ["10 cm per pixel (chosen)", "99.0 %", "Canvas of 25.6 m; walls 1–2 pixels wide"],
        ["12 cm per pixel", "99.5 %", "Canvas of 30.7 m; walls about 1 pixel wide"],
    ], fs=8.5, aligns=["l", "c", "l"]),
]

SEC["4.6"] = [
    ("p0", "Leakage between the data used for training and the data used for evaluation is prevented as follows:"),
    ("bullets", [
        "The official plan-level split is used, and all floors of one plan stay in the same split, so two floors of one building never appear in training and in testing.",
        "The only statistics used for preprocessing, the minimum and maximum area for normalization, are computed from the training split.",
        "Augmentation is applied to the training split only; validation and test floors are not modified.",
        "The condition (area and room count) is computed from the same geometry as the target mask. This is intended, because it is the input a user gives at generation time; the model never receives a target mask at sampling time.",
        "The test split is not used for training or tuning. The guidance scale and the checkpoint are chosen on the validation split and reported once on the test split.",
        "Duplicates across splits were searched for on 29 November 2026. Every validation and test floor was compared with every training floor by the intersection-over-union (IoU) of the three mask channels, over the eight rotations and mirror images that the augmentation uses. No plan appears in two splits, but seven floors are byte-identical to a training floor, with the same area and room count, because the same drawing was submitted under two plan IDs: four validation floors and three test floors (0.7 % of the 997 held-out floors). A nearest-neighbour IoU of at least 0.90 occurs for 1.6 % of the validation floors and 2.8 % of the test floors, against 1.4 % for training floors compared with the other training floors, so close duplicates are a property of the data set and not only of the split. The duplicates are reported and not removed, so the split stays the official one; the eight validation floors at IoU ≥ 0.90 are flagged, and every validation result of Section 9.5 is also given without them.",
    ]),
]

ORDER = ["1", "1.1", "1.2", "1.2.1", "1.2.2", "1.2.3", "1.3", "1.3.1", "1.3.2", "1.3.3", "1.4",
         "2", "2.1", "2.2", "2.3", "2.4", "2.6",
         "3", "3.1", "3.1.1", "3.1.2", "3.1.3", "3.1.4", "3.1.5", "3.1.6", "3.2", "3.2.1", "3.2.2", "3.2.3", "3.2.4", "3.2.5", "3.2.6",
         "4", "4.1", "4.2", "4.3", "4.4", "4.5", "4.6"]
assert set(SEC) == set(ORDER)

HEADING_RENAMES = {"3.1": "Constraint-Conditioned Diffusion Model", "3.2": "Plan Analysis, Validation and Deployment"}
