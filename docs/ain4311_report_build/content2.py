"""Sections 5, 6 and 7 of the report (proposed methodology, implementation details, issues and resolution).

Same block DSL as content.py. Numbers that come from experiments are imported from results_data.py;
numbers about the code come from the repository (parameter counts, line counts, versions) and are checked in the build notes.
"""

import content as C
import results_data as R
from content import figure, table

# ----------------------------------------------------------------------------------------------- new references
C.REFS.update({
    "AdamW": "I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” in __Int. Conf. Learn. Represent. (ICLR)__, 2019, arXiv:1711.05101.",
    "Attention": "A. Vaswani __et al.__, “Attention is all you need,” in __Advances in Neural Information Processing Systems__, vol. 30, 2017, pp. 5998–6008.",
    "DhariwalNichol": "P. Dhariwal and A. Nichol, “Diffusion models beat GANs on image synthesis,” in __Advances in Neural Information Processing Systems__, vol. 34, 2021, pp. 8780–8794.",
    "PyTorch": "A. Paszke __et al.__, “PyTorch: An imperative style, high-performance deep learning library,” in __Advances in Neural Information Processing Systems__, vol. 32, 2019, pp. 8024–8035.",
    "AMP": "P. Micikevicius __et al.__, “Mixed precision training,” in __Int. Conf. Learn. Represent. (ICLR)__, 2018, arXiv:1710.03740.",
    "GradCkpt": "T. Chen, B. Xu, C. Zhang, and C. Guestrin, “Training deep nets with sublinear memory cost,” arXiv:1604.06174, 2016.",
    "Wilson": "E. B. Wilson, “Probable inference, the law of succession, and statistical inference,” __J. Amer. Statist. Assoc.__, vol. 22, no. 158, pp. 209–212, 1927.",
    "Efron": "B. Efron, “Bootstrap methods: Another look at the jackknife,” __Ann. Statist.__, vol. 7, no. 1, pp. 1–26, 1979.",
    "Fisher": "R. A. Fisher, “On the ‘probable error’ of a coefficient of correlation deduced from a small sample,” __Metron__, vol. 1, pp. 3–32, 1921.",
    "PassK": "M. Chen __et al.__, “Evaluating large language models trained on code,” arXiv:2107.03374, 2021.",
})

_p = R.RECON  # reconstruction probe
_ok = lambda k, n: f"{R.wilson(k, n)[0]:.0f}–{R.wilson(k, n)[1]:.0f} %"

def eq(label, text):
    return ("eq", dict(label=label, text=text))


SEC2 = {}

# ----------------------------------------------------------------------------------------------- Section 5
SEC2["5"] = [
    ("p0", "The method answers five research questions about one design, a pixel-space diffusion model conditioned on the total area A and the room count N. They connect the data of Section 4, the model of Section 3.1, the measurement code of Section 3.2 and the experiments of Sections 8 to 10. The text describes the method as built and as evaluated on 12 November 2026; what was planned and not done is marked as such."),
    ("numbered", [
        "**RQ1, adherence.** Does a diffusion model conditioned only on A and N generate plans whose read-back area and room count follow the request?",
        "**RQ2, sampling.** How much of the adherence and of the visual quality depends on the sampler (DDIM or ancestral DDPM sampling, number of steps, start of the timestep grid) and on the guidance scale?",
        "**RQ3, validity.** Do the generated plans pass the three validation rules as often as real plans do?",
        "**RQ4, selection.** If several candidates are drawn for one request, how often does at least one of them meet the constraints and pass validation?",
        "**RQ5, conditioning route.** Does feeding the constraints into the timestep embedding as well, so that they reach every residual block, improve the adherence?",
    ]),
]

SEC2["5.1"] = [
    ("p0", "The method is a chain of six stages ({ref:tab_stages}). Stage 1 trains the generator. The first samples did not meet the constraints and were speckled, so stages 2 and 3 diagnose and tune the sampling on the validation split without changing the weights. Stage 4 changes the weights, by a fine-tune with a second conditioning route, and stage 5 measures what real floors would score under the same reader and validator, so that the numbers of the model can be placed between a floor and a ceiling. Stage 6 is the final evaluation on the test split."),
    table("tab_stages", "Stages of the method and their status on 12 November 2026.", [550, 2350, 3100, 1000, 2638], ["No.", "Stage", "Code", "Date", "Status"], [
        ["1", "Baseline training: 50,000 steps, batch 16, EMA weights", "src/models/train.py; Colab notebook", "to 28 Oct", "Done"],
        ["2", "Sampler diagnosis and selection: weights check, four-plan variants, 16-floor sweep over 8 settings", "scripts/diagnose_sampling.py, diagnose_sampler_variants.py, sweep_sampler.py", "28–29 Oct", "Done; DDPM, 100 steps, guidance 1 selected"],
        ["3", "Best-of-N probe: 8 candidates for each of 16 requests", "scripts/best_of_n.py", "29 Oct", "Done"],
        ["4", "Fine-tune with the constraints also in the timestep embedding", "train.py with --init-from and --time-conditioning", "29 Oct to 9 Dec", "Done: 10,000 steps; checkpoint 2,000 evaluated on 493 validation floors (Section 9.2); final weights not evaluated"],
        ["5", "Reference conditions on real floors: requested, random and nearest floor", "scripts/real_baselines.py", "12 Nov", "Done"],
        ["6", "Final evaluation on the 504 test floors: KID, controls with the model, memorization check", "scripts/eval_checkpoint.py with the test split", "—", "Not done: a first run on 9 Dec stopped at once on a code-version mismatch and was not repeated before the deadline"],
    ], fs=8, aligns=["c", "l", "l", "l", "l"], keep=False),
    ("p", "Two rules from the plan of 22 October 2026 govern the whole method. The acceptance targets of Section 1.2.2 are not changed after seeing results; a miss is reported as a miss. And the validation split is the only split used for choices (sampler, steps, guidance); the test split has not been used by any stage so far. Hypotheses H1 to H4 (Section 5.7) were fixed before the first evaluation. The diagnosis of stages 2 and 3 started from an observation, the speckled first samples, and its hypotheses were formed afterwards; they are labeled exploratory."),
]

SEC2["5.2"] = [
    ("p0", "{ref:fig_method} shows the data flow of the method from the point of view of the evaluation. The online system of Section 1.4 ({ref:fig_arch}, {ref:fig_process}) and the network of Section 3.1.4 ({ref:fig_model}) are unchanged; what is new here is the measurement lane and the marking of each block by the stage that built or tested it."),
    figure("fig_method", "fig_method.png", 6.2, "Data flow of the method and status of each block on 12 November 2026."),
    ("p", "**Lane A, training.** The 5,092 training floors are read as masks with their labels (A, N). In 10 % of the training steps both constraint tokens are replaced by learned null tokens, so the same network can also predict the noise without a condition. The U-Net predicts the noise added to the mask and is trained for 50,000 steps with the cosine schedule, and the exponentially averaged weights are saved."),
    ("p", "**Lane B, sampling.** A request is the pair (A, N) and a seed. The seed fixes the starting noise. The selected sampler is ancestral DDPM sampling with 100 steps that start at t = 999 and a guidance scale of 1, which means that only the conditional network pass is used. The sampled image is thresholded at zero to give the three binary channels. Stage 4 would replace the weights by those of the fine-tune; it is drawn dashed because those weights were not adopted (Section 9.2)."),
    ("p", "**Lane C, measurement.** The reader of Section 3.2 finds the rooms in the mask and gives the read-back area A′ and room count N′. The metrics compare them with the request, and the validator applies its three rules. Best-of-k selection keeps, among k candidates for one request, one that meets the criteria; it uses the same reader that scores it, so its results are reported separately from single-draw results. The three-dimensional mesh and the application work, but have been run only with untrained weights, because the trained weights are on Google Drive and not on the laptop (Section 7.3)."),
    ("p", "**Bottom row.** The reference conditions on real floors (stage 5) give the numbers that a generator that is realistic but ignores the request, or one that only copies a training floor, would obtain. The final evaluation on the test split (stage 6) is the work that remains."),
]

SEC2["5.3"] = [
    ("p0", "{ref:tab_choices} lists the design decisions, the alternative that was considered and the reason. Most reasons come from the requirements of Section 1.2 and the literature of Section 1.3.2; where a choice was tested in this project, the evidence is given, and where it was not, the table says so."),
    table("tab_choices", "Method decisions, alternatives and reasons.", [1500, 2100, 1900, 4138], ["Decision", "Choice", "Alternative", "Reason and evidence"], [
        ["Generative family", "Denoising diffusion [#DDPM]", "GAN (House-GAN [#HouseGAN])", "Diffusion models were reported to beat GANs on image synthesis [#DhariwalNichol], and the strongest recent floor-plan generators are diffusion-based [#HouseDiff,Stoppani]. A GAN was not trained here."],
        ["Space", "Pixel space, 3 × 256 × 256", "Latent diffusion [#LDM]", "Walls and doors are one or two pixels wide; the blur of a pretrained autoencoder is a hypothesis that was not tested (Section 1.3.3)."],
        ["Where the constraints enter", "Two tokens, cross-attention at 32 × 32 [#Attention]", "Extra input channels; feature-wise modulation", "A and N are global scalars with no spatial layout; one attention layer at the lowest resolution is cheap. Not compared with the alternatives. Stage 4 adds a second route."],
        ["Noise schedule and target", "Cosine schedule [#IDDPM]; noise (ε) prediction", "Linear schedule; x_{0} or velocity prediction", "Recommended for low-resolution images [#IDDPM]. Not compared."],
        ["Guidance", "Classifier-free, 10 % dropout [#CFG]", "Classifier guidance", "One network and no separate classifier. The sweep chose a scale of 1, so the guided pass is trained but unused at the chosen setting (Section 9.2)."],
        ["Sampler", "Ancestral DDPM, 100 steps, grid from t = 999", "DDIM 50 or 250 steps [#DDIM]", "Chosen on validation: DDIM kept isolated pixels at every step count, ancestral sampling removed them ({ref:tab_variants} and {ref:tab_sweep})."],
        ["Optimization", "AdamW [#AdamW], learning rate 1e-4, EMA 0.9999", "Other optimizers", "Conventional settings; not tuned."],
        ["Use of the output", "One draw, or best of k reported separately", "Best of k as the only mode", "A selection that uses the scoring reader says little about the model alone; see Section 9.2."],
    ], fs=8, aligns=["l", "l", "l", "l"], first_col_bold=True, keep=False),
]

SEC2["5.4"] = [
    ("p0", "A trained generator has to be placed against something. The baselines of {ref:tab_baselines} are real floors read with the same reader and validator, so that no learned model is involved. They are cheap to compute and they bracket what is possible: a generator that has learned the realism of real plans but ignores its request cannot do better than B1, and one that follows the request by copying a training floor reaches B2. A useful conditioned model should lie between the two on adherence and close to B1 on realism."),
    table("tab_baselines", "Reference conditions and controls.", [650, 2500, 3600, 2888], ["Code", "Condition", "What it represents", "Status"], [
        ["B0", "The requested floor itself, read back", "Ceiling of the reader: any generated plan is measured with the same error", "Measured (16 floors)"],
        ["B1", "A random real training floor, ignoring the request", "Realism without constraint following; the shuffled-constraints control (PR3) for an ideal generator", "Measured (25 floors per request)"],
        ["B2", "The real training floor with the requested room count and the closest area", "Constraint following by copying, as a retrieval method does [#Graph2Plan]; no new plan", "Measured (16 floors)"],
        ["B3", "The model with its first sampler: DDIM, 50 steps, start at t = 980, guidance 7.5", "The configuration before the diagnosis", "Measured on 4 plans only"],
        ["C1", "The trained model with shuffled constraints and without constraints (PR3)", "Controls registered on 22 October 2026", "Not run, except guidance 0 on 4 plans"],
    ], fs=8, aligns=["c", "l", "l", "l"], keep=False),
    ("p", "B1 and B2 use only the training floors and the validation requests, so they leak nothing. B0, B1 and B2 are computed by one script, scripts/real_baselines.py, on the same 16 validation floors as the sweep of stage 2. The registered controls with the trained model (C1) need the weights, which are on Google Drive; they belong to the final evaluation."),
]

SEC2["5.5"] = [
    ("p0", "**Inputs and outputs.** The input is the constraint pair (A, N) and a seed. The area is converted to its logarithm and normalized to [0, 1] with the bounds 6.51 and 271.99 m² of the training split; the room count is an integer clamped to 1–64. The output is a 3 × 256 × 256 image with values in [−1, 1] that is thresholded at 0 into walls, rooms and doors-and-windows channels at 10 cm per pixel."),
    ("p", "**Internal stages.** The constraint encoder turns the pair into two tokens of 512 dimensions. The U-Net predicts the noise in four down-sampling levels (64, 128, 256 and 512 channels, 256 to 32 pixels), a bottleneck at 32 × 32 and four up-sampling levels with skip connections. The sampler repeats the denoising step 100 times from pure noise. The reader, the validator and the optional selection follow ({ref:fig_method})."),
    ("p", "**Representation and fusion.** The plan is a stack of binary masks, not a graph or a list of polygons. The constraints are fused by cross-attention in the bottleneck block, whose transformer block applies self-attention over the 1,024 positions of the 32 × 32 map, then cross-attention in which every position attends to the two constraint tokens, then a feed-forward layer [#Attention]. In the fine-tune of stage 4 the two tokens are also normalized, projected and added to the timestep embedding, which every residual block of the network adds to its features; the projection starts at zero, so the fine-tune begins from exactly the output of the baseline model."),
    ("p", "**Architecture and trainable components.** All parameters are trained. {ref:tab_params} gives the budget. The constraint encoder is small (0.5 %); the bottleneck holds a quarter of the parameters and is the only place where the constraints act in the baseline model. The sampler, the reader and the validator have no trainable parameters."),
    table("tab_params", "Parameter budget of the generative model.", [4100, 2500, 3038], ["Component", "Parameters", "Share of the baseline model"], [
        ["Constraint encoder (area MLP, room-count table, null tokens)", "305,664", "0.5 %"],
        ["Bottleneck block (2 residual blocks and 1 transformer block)", "15,484,416", "25.1 %"],
        ["   of which the transformer block (self-attention, cross-attention, feed-forward)", "5,777,920", "9.4 %"],
        ["Down and up levels, timestep embedding, input and output layers", "45,816,451", "74.4 %"],
        ["**Baseline model, total (stage 1)**", "**61,606,531**", "**100 %**"],
        ["Timestep-embedding route for the constraints (stage 4 only)", "330,240", "+0.5 %"],
        ["**Fine-tuned model, total (stage 4)**", "**61,936,771**", "—"],
    ], fs=8.5, aligns=["l", "r", "r"]),
]

SEC2["5.6"] = [
    ("p0", "**Forward process.** A clean mask x_{0} ∈ {−1, 1}^{3×256×256} is corrupted to x_{t} at step t ∈ {0, …, T − 1}, T = 1,000:"),
    eq("eq_fwd", "x_{t} = √ᾱ_{t} · x_{0} + √(1 − ᾱ_{t}) · ε,  ε ~ N(0, I)"),
    ("p0", "The cumulative signal level follows the cosine schedule [#IDDPM], where s = 0.008 and the per-step noise β_{t} = 1 − ᾱ_{t} / ᾱ_{t−1} is capped at 0.999:"),
    eq("eq_sched", "ᾱ_{t} = f(t) / f(0),  f(t) = cos²( ((t / T + s) / (1 + s)) · π / 2 )"),
    ("p0", "**Training objective.** With the constraint vector c = (A, N) replaced by the null tokens ∅ with probability 0.1, the network ε_{θ} is trained to predict the noise:"),
    eq("eq_loss", "L(θ) = E_{(x₀, c, t, ε)} ‖ ε − ε_{θ}(x_{t}, t, c̃) ‖²,  c̃ = ∅ with probability 0.1, otherwise c"),
    ("p0", "**Guided prediction.** At sampling time the conditional and the null-conditioned predictions are blended with the guidance scale s_{g} [#CFG]; s_{g} = 1 returns the conditional prediction and makes the second network pass unnecessary:"),
    eq("eq_cfg", "ε̂ = ε_{θ}(x_{t}, t, ∅) + s_{g} · ( ε_{θ}(x_{t}, t, c) − ε_{θ}(x_{t}, t, ∅) )"),
    ("p0", "**Sampling.** With a grid of S steps t_{S} > … > t_{1}, the estimate of the clean mask is x̂_{0} = (x_{t} − √(1 − ᾱ_{t}) ε̂) / √ᾱ_{t}. The deterministic DDIM update [#DDIM] and the ancestral DDPM update [#DDPM] to the previous grid point t′ are given below; Diffusers clips the clean-mask estimate x̂_{0} to [−1, 1] in both schedulers, which is its default."),
    eq("eq_ddim", "DDIM:  x_{t′} = √ᾱ_{t′} · x̂_{0} + √(1 − ᾱ_{t′}) · ε̂"),
    eq("eq_ddpm", "DDPM:  x_{t′} = (1 / √a) · ( x_{t} − ((1 − a) / √(1 − ᾱ_{t})) · ε̂ ) + σ z"),
    ("p0", "In the DDPM update, a = ᾱ_{t} / ᾱ_{t′}, σ² = ((1 − ᾱ_{t′}) / (1 − ᾱ_{t})) (1 − a) and z ~ N(0, I); σ is zero at the last step. The grid decides where sampling starts. With the grid called “leading”, t_{k} = (T / S) · k, the first step of a 50-step sampler is t = 980, where ᾱ = 8.8 · 10^{−4}: the image still carries √ᾱ ≈ 3 % of a clean plan. With the grid called “trailing”, the first step is t = 999, where ᾱ = 2.4 · 10^{−9}, which is pure noise. At t = 980 every training input carries that trace of signal, but the sampler starts from pure noise, which has none, so the first and most influential step is taken on an input the network never saw at that timestep. Section 9.2 shows that this mismatch produced the speckle of the first samples."),
    ("p0", "**Measurement.** Let m = 1[x_{0} > 0] be the thresholded mask and let the reader return the set of rooms ℛ(m), the 4-connected regions of the room channel separated by walls or by the one-pixel outline. The read-back values and the relative area error are"),
    eq("eq_read", "A′ = Σ_{r ∈ ℛ(m)} area(r),  N′ = |ℛ(m)|,  e_{A} = |A′ − A| / A"),
    ("p0", "A plan meets the area criterion if e_{A} ≤ 0.10, the room criterion if N′ = N (or |N′ − N| ≤ 1 for the relaxed form), and is VALID if it passes the three rules of Section 3.2.3. A plan is “collapsed” if A′ < 0.2 A. For a request q with candidates 1, …, n and a criterion C, the best-of-k score is"),
    eq("eq_passk", "pass@k = (1 / |Q|) · Σ_{q ∈ Q} max_{j ≤ k} 1[ candidate j of q meets C ]"),
    ("p0", "This is the empirical form on the first k candidates, not the unbiased estimator of [#PassK]; with 8 candidates and 16 requests the two do not differ in what they show. Uncertainty is stated with Wilson score intervals for proportions [#Wilson], percentile bootstrap intervals for the median [#Efron] and Fisher z intervals for correlations [#Fisher] (Section 9.5)."),
]

SEC2["5.7"] = [
    ("p0", "{ref:tab_hyp} states the hypotheses. H1 to H4 are the registered targets of {ref:tab_pr}; their thresholds were fixed on 22 October 2026, before any sample was evaluated. H5 to H7 were formed on 28 and 29 October 2026, after the first samples had been seen, and are exploratory. The last column gives the outcome on 12 November 2026; the evidence is in Section 9 and the verdicts are collected in Section 10.3."),
    table("tab_hyp", "Hypotheses and outcomes (single draw unless stated).", [550, 3700, 1500, 3888], ["ID", "Hypothesis", "Origin", "Outcome"], [
        ["H1", "The median relative area error of a single draw is at most 10 % (PR2).", "Registered, 22 Oct", f"Not supported: median {R.SWEEP['DDPM 100, g 1'][0]:.1f} % at the best setting; 95 % interval {R.MEDIAN_ERR_G1_CI[0]:.1f}–{R.MEDIAN_ERR_G1_CI[1]:.1f} %."],
        ["H2", "The read-back room count equals the request in at least 40 % of plans and is within one room in at least 80 % (PR1).", "Registered, 22 Oct", "Not supported: 0 % and 6.2 %; below a random real floor (B1: 7.2 % and 25.2 %)."],
        ["H3", "Constraint adherence is clearly better than that of the controls (PR3).", "Registered, 22 Oct", "Partly assessed with real-floor controls only: better than B1 for area (median error 22.8 % against 46.0 %), not for room count. Controls with the model not run."],
        ["H4", "At least 70 % of single draws are VALID (PR5).", "Registered, 22 Oct", f"Not supported at the point estimate: 50.0 % (8 of 16; 95 % interval {_ok(8, 16)}, which includes 70 %)."],
        ["H5", "Drawing several candidates per request raises the hit rates (best of k).", "Exploratory, 29 Oct", "Supported: with 8 candidates, 94 % of requests have an area match, 100 % a VALID plan and 25 % a plan that meets all three criteria, against 31 %, 50 % and 0 % with one."],
        ["H6", "The speckle of the first samples comes from the start of the sampler grid, not from the weights.", "Exploratory, 28 Oct", "Supported: noise-prediction error is equal on train and validation floors, and a start at t = 999 removes most of the speckle."],
        ["H7", "Adding the constraints to the timestep embedding improves room-count adherence.", "Exploratory, 29 Oct", "Not supported at step 2,000: no registered improvement on 493 validation floors and fewer valid plans (Section 9.2); the 10,000-step weights were not evaluated."],
    ], fs=8, aligns=["c", "l", "l", "l"], keep=False),
]

# ----------------------------------------------------------------------------------------------- Section 6
SEC2["6"] = [
    ("p0", "This section records the implementation in enough detail to repeat it. Versions are those pinned in requirements.txt on 6 October 2026, and facts about the code were read from the repository on 12 November 2026. Where something was not recorded, it says so."),
]

SEC2["6.1"] = [
    ("bullets", [
        "**Operating system.** macOS on an Apple M2 laptop with 8 GB of unified memory for development, data preparation, tests and inference; the Linux runtime of Google Colab for training and for the evaluation of the trained model.",
        "**Programming language.** Python 3.12 on the laptop. The Python version of the Colab runtime was not recorded.",
        "**Development and notebook environment.** The code was written and tested with the Claude Code assistant in a terminal-based workflow (Section 12.3). Training and evaluation run in Google Colab notebooks that are generated from the repository by scripts/make_colab_notebook.py, so that the notebook and the code cannot drift apart.",
        "**Package manager.** pip in a virtual environment (.venv) with a pinned requirements.txt. The Colab notebook installs diffusers 0.41.0 and accelerate 1.15.0 and removes a preinstalled package (torchao) that does not match that diffusers version; PyTorch is the version preinstalled in Colab.",
    ]),
]

SEC2["6.2"] = [
    ("p0", "{ref:tab_libs} lists the main libraries. The versions are from requirements.txt (resolved 6 October 2026); the Colab training run used the preinstalled PyTorch of the Colab image, whose version was not recorded, together with the diffusers and accelerate versions in the table."),
    table("tab_libs", "Main libraries and versions.", [2200, 1400, 6038], ["Library", "Version", "Used for"], [
        ["PyTorch [#PyTorch]", "2.14.1", "Model, training loop, sampling (torchvision 0.29.1 for the augmentations)"],
        ["Hugging Face Diffusers", "0.41.0", "Conditional 2D U-Net, DDPM and DDIM schedulers, EMA helper"],
        ["Accelerate", "1.15.0", "Mixed precision, gradient checkpointing, full-state checkpoints"],
        ["NumPy, pandas", "2.5.3, 3.0.6", "Arrays, the index table of the dataset, evaluation statistics"],
        ["OpenCV", "5.0.0.93", "Contours and connected components for the reader"],
        ["Beautiful Soup, lxml", "4.15.0, 6.1.3", "Parsing the SVG floor plans"],
        ["trimesh", "5.1.1", "3D mesh and OBJ export"],
        ["ONNX, ONNX Runtime, onnxconverter-common", "1.23.2, 1.30.0, 1.16.0", "Export, FP16 conversion and inference with Core ML or CPU"],
        ["Gradio", "6.29.1", "Browser interface"],
    ], fs=8.5, aligns=["l", "l", "l"], keep=False),
]

SEC2["6.3"] = [
    ("p0", "{ref:tab_hw} lists the hardware. The laptop cannot train the model: at batch size 8 the 61.6 M-parameter U-Net needs more than the 9 GiB GPU memory limit of the Apple M2 (measured on 7 October 2026), and the laptop is therefore used for everything that does not need a GPU of the T4 class."),
    table("tab_hw", "Hardware and storage.", [2000, 4200, 3438], ["Resource", "Specification", "Use"], [
        ["CPU and GPU, laptop", "Apple M2, 8 GB unified memory; 9 GiB limit on GPU memory", "Data pipeline, 96 tests, ONNX export and inference (Core ML provider)"],
        ["GPU, cloud", "NVIDIA Tesla T4 in a Google Colab runtime (16 GB class), fp16 mixed precision [#AMP] and gradient checkpointing [#GradCkpt]", "Training (about 2.6–2.8 s per step at batch 16), all evaluations of the trained model"],
        ["Host memory, cloud", "Not recorded", "—"],
        ["Storage", "Raw archive 5.5 GB; processed masks and index 24 MB; one full checkpoint about 1 GB (the newest three are kept); FP16 ONNX model 123.5 MB", "Google Drive for checkpoints; laptop for data and exports"],
        ["Edge device, sensors", "Not applicable", "—"],
    ], fs=8.5, aligns=["l", "l", "l"], first_col_bold=True, keep=False),
]

SEC2["6.4"] = [
    ("p0", "The data pipeline is the one of Section 4.5: raw SVG → parse (src/data/svg_parser.py) → rasterize to 256 × 256 at 10 cm per pixel → three-channel PNG cache with an index of labels (src/data/dataset.py) → dataset class with area normalization (src/data/constraints.py) and training-only augmentation → batches of 16 masks and constraint vectors. The archive download and its MD5 check are in src/data/download_cubicasa.py, and src/data/verify_dataloader.py is a sanity script that draws a batch and prints its shape, range and labels. The processed cache is built once and is checked against the rasterization settings it was built with (cm per pixel and image size), so a changed setting forces a rebuild instead of silently mixing two scales."),
    ("p", "At evaluation time the pipeline is extended by the measurement chain: sampled mask → threshold → reader (src/utils/topology.py) → validator (src/utils/validator.py) → metrics. The scripts of Section 8 call these same functions, so a floor and a generated plan are measured by identical code."),
]

SEC2["6.5"] = [
    ("p0", "The network is a Diffusers UNet2DConditionModel with four levels of 64, 128, 256 and 512 channels, two residual layers per level, SiLU activations and group normalization with 32 groups (src/models/unet.py). Only the bottleneck block has attention: one transformer block with 8 heads of 64 dimensions, in which self-attention is followed by cross-attention to the two constraint tokens and a feed-forward layer. The model takes the noisy mask (3 × 256 × 256), the timestep and the constraint vector, and returns the predicted noise with the same shape. It has 61,606,531 parameters ({ref:tab_params})."),
    ("p", "The custom components are small. The constraint encoder expands the normalized area with eight sine and cosine frequencies (17 features) and an MLP with a SiLU between two linear layers, embeds the room count with a learned table that has a row for the null token, and has a learned null token for the area. For stage 4, the model can also project the two tokens, normalized by a LayerNorm, into the timestep embedding; a function sets the output layer of that path to zero, which the tests use to check that the fine-tune starts from the output of the baseline model."),
]

SEC2["6.6"] = [
    ("p0", "{ref:tab_trainconf} gives the configuration of the baseline run, which is complete, and of the fine-tune, which was completed on 9 December 2026. The baseline configuration is the one of {ref:tab_train}. The training loss averaged over all timesteps was about 0.0005 at the end of the run, and the run was stopped and resumed through checkpoints several times (Section 7)."),
    table("tab_trainconf", "Training configuration of the two runs.", [2200, 3700, 3738], ["Parameter", "Stage 1: baseline (complete)", "Stage 4: fine-tune (complete)"], [
        ["Initialization", "Random", "EMA weights of stage 1; the new constraint route starts at zero output"],
        ["Conditioning", "Cross-attention in the bottleneck", "Cross-attention and the constraint tokens in the timestep embedding (+0.33 M parameters)"],
        ["Steps", "50,000, finished on 28 Oct 2026", "10,000, finished on 9 Dec 2026 after resuming from checkpoint 2,000"],
        ["Optimizer [#AdamW]", "Learning rate 1e-4 after 500 warm-up steps, weight decay 0.01, gradient clipping 1.0", "Learning rate 5e-5 with cosine decay to 0, 200 warm-up steps, twenty times that rate on the new layers"],
        ["Batch, precision", "16, fp16 with gradient checkpointing", "16, fp16 with gradient checkpointing"],
        ["Averaging", "EMA, decay 0.9999 with warm-up", "Same"],
        ["Guidance dropout", "0.1", "Same"],
        ["Checkpoints", "Every 1,000 steps, newest 3 kept, on Google Drive", "Same; checkpoints 8,000 to 10,000 and the final weights kept; checkpoint 2,000 copied aside before resuming"],
        ["Speed", "About 2.6–2.8 s per step on the T4", "About 2.5 s per step on the T4 (training log)"],
    ], fs=8, aligns=["l", "l", "l"], first_col_bold=True, keep=False),
    ("p", "The fine-tune arguments are those of the Colab cell used to start it on 29 October 2026. The baseline run was started with the notebook cells described in Section 3.1.5."),
]

SEC2["6.7"] = [
    ("p0", "The software is a set of command-line programs on top of one library of functions; there is no server, database or user account. The only interactive part is the Gradio application (app.py), which runs on the laptop and calls the ONNX sampler and the analysis code. {ref:tab_modules} lists the modules."),
    table("tab_modules", "Software modules and their responsibilities.", [3000, 6638], ["Module", "Responsibility"], [
        ["src/data/", "Download and checksum, SVG parsing and rasterization, dataset class and area normalization"],
        ["src/models/unet.py, constraint_embeddings.py", "Constraint encoder and conditional U-Net"],
        ["src/models/train.py", "Training loop: checkpoints, resume, STOP file, EMA, fine-tune from earlier weights"],
        ["src/models/generate.py", "Sampler with classifier-free guidance (DDIM or DDPM, grid choice), thresholding, read-back, grid image"],
        ["src/models/export_onnx.py, onnx_inference.py", "ONNX export with a parity check, FP16 conversion, sampling loop for ONNX Runtime"],
        ["src/utils/topology.py, validator.py, mesh_generator.py", "Reader (rooms, graphs), three validation rules, 3D mesh"],
        ["scripts/", "Experiments of Section 8 (diagnosis, variants, sweep, best of N, real-floor references); builders of the Colab and Kaggle bundles"],
        ["app.py", "Browser interface: constraints in; plan, verdict, 3D view and requested against measured values out"],
    ], fs=8.5, aligns=["l", "l"], first_col_bold=True, keep=False),
    ("p", "Each module reads and writes plain files or arrays: the masks as PNG, the run configuration as JSON, the training log as CSV. Logging is the training log (step, mean loss, learning rate, seconds per step) and the printed output of the scripts; there is no authentication, and nothing leaves the laptop at inference time."),
]

SEC2["6.8"] = [
    ("code", [
        "floorplan-diffusion/",
        "├── app.py                 Gradio application",
        "├── requirements.txt       pinned dependencies",
        "├── project_plan.md        decisions and measured results of each phase",
        "├── src/",
        "│   ├── data/              download, SVG parser, dataset, area normalization",
        "│   ├── models/            U-Net, encoder, trainer, sampler, ONNX export",
        "│   └── utils/             reader, validator, 3D mesh",
        "├── scripts/               experiments, Colab and Kaggle bundle builders",
        "├── notebooks/             colab_train.ipynb, kaggle_train.ipynb",
        "├── tests/                 96 unit tests in seven files",
        "├── docs/                  sampler diagnosis, report builder, archive",
        "├── data/                  raw archive and processed masks (not shared)",
        "└── outputs/               runs, diagnostics, ONNX exports",
    ]),
]

SEC2["6.9"] = [
    ("bullets", [
        "**Random seeds.** Training seed 0 (set with Accelerate; on a resume the data generator is re-seeded with the seed plus the resume step). Sampling seeds are fixed in the scripts: seed 0 for the four-plan comparison, the batch index for the sweep (so all configurations start from the same noise), and 1,000 · k + i for candidate k of request i in the best-of-N probe.",
        "**Dependencies.** Versions pinned in requirements.txt; the Colab runtime adds its own PyTorch (not recorded) and the two pinned packages of Section 6.1.",
        "**Configuration.** Each run writes config.json (all arguments) and model_config.json (architecture, area bounds, scale) next to its weights, and the evaluation scripts read the second file, so a sample cannot be generated with the wrong normalization.",
        "**Dataset version.** CubiCasa5K archive from Zenodo record 2613548 with the MD5 sum of Section 4.1, official plan-level split, processed cache described by meta.json.",
        "**Model version.** The baseline EMA weights at step 50,000 (checkpoint-50000 on Google Drive). They were rebuilt once from that checkpoint after an accidental overwrite (Section 7.3).",
        "**Logs and scripts.** train_log.csv for the training; the diagnosis numbers are printed by the scripts of Section 8 and collected in docs/sampler_diagnosis_2026-10-29.md; the reference floors are written to a JSON file by scripts/real_baselines.py.",
        "**Not controlled.** The Colab PyTorch and CUDA versions, and bitwise determinism of GPU sampling: the starting noise is drawn on the CPU from the seed, so it is the same on any device, but the network output can differ in the last digits between devices.",
    ]),
]

# ----------------------------------------------------------------------------------------------- Section 7
_ISSUES = [
    ["D1", "Room count read back from the mask equalled the label on only 21 % of real floors (found when testing the reader)", "Rooms that touch without a wall merged into one region", "Rasterizer clears a one-pixel outline around every room", "91 % exact, 100 % within ±1, on 122 real floors", "Closed"],
    ["D2", "Validator rule “8 m² per room” flagged 98.2 % of 997 real floors", "55 % of real rooms are smaller than 8 m²; the mask has no room types to exempt bathrooms and closets", "Rule applied per plan: at least one room of 8 m²", "0.6 % of real floors flagged; 87.2 % pass all rules", "Closed"],
    ["D3", "63 floors do not fit the 25.6 m canvas, 18 have no indoor room", "Resolution and canvas size", "Skipped, not shrunk, so pixel area keeps its meaning", "81 skipped floors listed in skipped.csv", "Closed"],
    ["M1", "First samples at step 50,000 were speckled and missed the constraints (5 and 10 rooms asked, 33 and 60 read back)", "DDIM grid started at t = 980, where training inputs hold 3 % signal but the sampler starts from pure noise", "Grid starts at t = 999 (now the default); ancestral DDPM with 100 steps selected", "Isolated wall pixels 27.6 % → 1.4 % (DDIM, 4 plans); 0.3 % (DDPM, 16 floors)", "Closed"],
    ["M2", "Room count weakly enforced and plans fragmented: correlation 0.31; 13 of 16 plans over-count (median 14 read back for a median request of 8)", "Not established; conditioning enters only in the bottleneck", "Best of N (stage 3); fine-tune with the constraints in the timestep embedding (stage 4)", "Best of 8: ±1 hit in 56 % of requests; fine-tune at step 2,000 not better (Section 9.2)", "Open"],
    ["M3", "Small requests collapse: 3 of 16 plans under 20 % of the requested area (20, 40 and 45 m²), not on every draw", "Not established", "Selection among candidates", "Best area error among 8 candidates for the 20 m² request: 20 %", "Open"],
    ["M4", "Larger guidance made large plans overshoot (102 m² requested, 196 m² at scale 3)", "Guidance pushes the area beyond the request", "Guidance 1 selected on validation", "Median area error 22.8 / 27.3 / 37.2 % at scales 1 / 2 / 3", "Closed"],
    ["I1", "Training out of memory on the laptop at batch 8", "61.6 M-parameter U-Net, 9 GiB GPU limit of the M2", "Training moved to a Colab T4; fp16, gradient checkpointing, batch chosen by a probe", "Probe picked 16; 50,000 steps completed", "Closed"],
    ["I2", "Kaggle mounted only part of the 6,114 files; draft sessions lost about 7,000 steps; GPU commits waited 30 min and more", "Platform behavior", "Training moved to Colab with checkpoints on Google Drive, a STOP file and resume", "Resume tested at step 2,000; clean stop at step 10,009 on 22 Oct", "Closed"],
    ["I3", "Colab setup failed: preinstalled torchao incompatible with diffusers 0.41; EMA device error when resuming", "Library mismatch; EMA buffers on the wrong device", "torchao removed in the setup cell; resume error fixed in the code", "Notebook cells run from scratch and resumed in a test", "Closed"],
    ["I4", "FP16 ONNX model failed to load", "Converter retyped Cast nodes to 16 bits while they still targeted 32 bits", "Fixed in the export code", "Parity with PyTorch 0.24 % of the output range", "Closed"],
    ["I5", "model_ema.pt on Drive was 680 bytes after “Run all” on the finished run (28 Oct)", "The training cell rewrites final/ even when no step is left", "Rebuilt from checkpoint-50000; rule: run only the setup cells on a finished run", "Rebuilt weights gave the error table of Section 9.2; no guard in the code yet", "Mitigated"],
    ["I6", "Trained weights were not on the laptop, so until 6 Dec the application and the 3D export had run only with untrained weights", "Drive files reach the Mac only if copied by hand", "Baseline EMA weights copied to the laptop on 6 Dec and exported to ONNX FP16", "Export within 0.29 % of the output range of PyTorch; one plan generated, checked and meshed in the application (Section 11.1)", "Closed"],
    ["E1", "Reader counts inflated by speckle (60 rooms for a request of 10)", "Isolated pixels become rooms", "Isolated-pixel share reported next to every room count; real floors give the ceiling", "Real floors: 0 % isolated, 91 % exact", "Closed"],
    ["E2", "Only 16 validation floors per configuration, and the sampler was chosen on the same 16", "Cost of GPU sampling on Colab", "Intervals reported; the selected configuration rerun on all 493 validation floors on 30 Nov (Section 9.5); test split reserved", "The 16-floor values were optimistic (median area error 36.1 % instead of 22.8 %)", "Mitigated"],
    ["E3", "Best-of-N scored by the same reader that selects", "Selection and scoring share the reader", "Reported separately from single-draw results", "—", "Closed"],
    ["E4", "Fine-tune stopped at about step 2,000 of 10,000; on the resume of 8 Dec the training log, damaged by a disconnection (447 null bytes), stopped the run", "Colab session ended during a write to Google Drive", "Damaged log rows removed (a copy kept); resumed from checkpoint 2,000; finished on 9 Dec", "Checkpoint 2,000 evaluated (Section 9.2); final weights not evaluated", "Closed"],
    ["E5", "Registered controls with the model and the KID measurement not run", "Weights on Drive; time", "Planned for the final evaluation", "—", "Open"],
    ["R1", "Submitted Sections 1–4 gave 1,021 multi-floor plans and left the citation placeholder “[Boundary-Constrained]”", "Count not re-checked with the parser; unresolved placeholder", "Corrected in this version to 1,020 plans and to reference [#Stoppani]", "Count repeated with the project parser", "Closed"],
]

SEC2["7"] = [
    ("p0", "{ref:tab_issues} is the log of the issues met so far, in the order of the categories below. Each entry records how the issue was found, why it happened, what was done and how the fix was checked. “Closed” means the check was repeated after the fix; “Mitigated” means a workaround is in place; “Open” means that no fix has been verified."),
    table("tab_issues", "Issue and resolution log (to 12 November 2026).", [450, 2350, 1900, 2000, 2000, 938],
          ["ID", "Issue and detection", "Cause", "Corrective action", "Verification", "Status"], _ISSUES, fs=7.5, aligns=["c", "l", "l", "l", "l", "l"], keep=False),
]

SEC2["7.1"] = [
    ("p0", "Three data issues (D1 to D3) were found before training and all came from the gap between an annotated drawing and a mask. The most serious was D1: only 21 % of real floors showed their labeled room count, because rooms that touch without a wall were one connected region. Without the fix, a model that generated perfect plans would still have been scored as wrong, so the reader had to be right before any model was judged. D2 was a rule that did not survive contact with real data: a per-room minimum size of 8 m² flagged 98.2 % of the 997 real validation and test floors. Both fixes were checked on real floors, never on generated plans. The data quality checks of Section 4.4 report the remaining data limits."),
]

SEC2["7.2"] = [
    ("p0", "The model issues are the main findings of the project so far. M1, the speckle, looked like a failure of training and was not: the noise-prediction error is the same on training and validation floors, and a real floor that is noised to t = 600 and denoised again returns with 0.4 % of its floor pixels different (Section 9.2). The cause was the sampler grid. M2 and M3, the weak room-count adherence and the collapse of small requests, are open. The noise-prediction error is low at every timestep, so the weakness is not a training failure in the usual sense; two explanations remain untested, namely that the conditioning acts only in the bottleneck, and that a mask-space model fragments rooms when the two global numbers are not strongly coupled to local structure. Stage 4 is the test of the first explanation and has not run to completion."),
]

SEC2["7.3"] = [
    ("p0", "The implementation issues I1 to I6 are about compute and platforms rather than about the model. The laptop cannot train the model (I1), a first platform lost training progress (I2), and each of the two moves left a defect to fix (I3, I4). I5 was a user-interface hazard of notebooks: “Run all” re-ran the training cell on a finished run and left a 680-byte file where the weights of about 250 MB had been. The weights were rebuilt from the last checkpoint and used for every later measurement, but the root cause, a trainer that writes its final files even when no steps remain, is still in the code. I6 is the most visible limit of this report: because the trained weights live on Google Drive, every measurement of the model was made on Colab, and until 6 December 2026 the application and the 3D export had been verified only with untrained weights. The weights were then copied to the laptop and the application was run with them (Section 11.1)."),
]

SEC2["7.4"] = [
    ("p0", "The experimental issues (E1 to E5, R1) concern what the numbers can bear. The reader counts regions, so a speckled plan produces many “rooms”; the isolated-pixel share was therefore reported with every room count (E1). The sampler and the guidance were chosen on 16 floors and are reported on the same 16, which favors the chosen setting and leaves wide intervals (E2); the test split stays unused so that the final evaluation is independent. A best-of-N probe that selects with the scoring reader measures the cost of selection, not the quality of one draw, and is reported apart (E3). Finally, the registered controls and the KID measurement are not done (E5), and the fine-tune finished late, so only its step-2,000 checkpoint was evaluated (E4). R1 is a documentation issue: the submitted Sections 1–4 contained a wrong count and an unresolved citation, which were corrected here."),
]

SEC2["7.5"] = [
    ("p0", "Every issue is handled in the same four steps, shown here for M1, the speckled samples."),
    ("numbered", [
        "**How it was detected.** The first grid of samples at step 50,000 looked noisy, and the reader returned 33 and 60 rooms for requests of 5 and 10. A visual impression was turned into a number: the share of set pixels that have no set 4-neighbour, which is 0 % on real floors.",
        "**Why it occurred.** Three explanations were tested in turn: the weights (noise-prediction error at fixed timesteps and the reconstruction of real floors), the guidance scale (0 and 1 were as speckled as 7.5) and the sampler. The first two were ruled out. The default DDIM grid starts at t = 980 instead of 999.",
        "**Corrective action.** The grid default was changed to start at t = 999, a switch (--spacing) keeps the old behavior for comparison, the ancestral sampler was given the same grid, and the ONNX sampling loop was updated; two tests were added or changed.",
        "**How the correction was verified.** On the same four plans and seed, the isolated wall pixels fell from 27.6 % to 1.4 % with DDIM and to 0.7 % with 1,000-step DDPM; on 16 validation floors, DDIM kept 8.0 % of isolated wall pixels at 50 steps and 12.7 % at 250 steps, while DDPM with 100 steps gave 0.3 %. The check is the same measurement that found the problem, on the same floors.",
    ]),
    ("p", "Two rules apply to all issues. A fix is checked on the measurement that revealed the problem, and a fix may not change a registered target. The entries are taken from the project plan, the training and script logs and the diagnosis note of 29 October 2026."),
]
