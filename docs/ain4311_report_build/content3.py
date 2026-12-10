"""Sections 8, 9 and 10 (experimental design, results, validation and robustness) and the updated texts of 12.2 and 12.3."""

import json
from pathlib import Path

import numpy as np

import content as C
import results_data as R
from content import figure, table

BASE = json.loads((Path.home() / "floorplan-diffusion" / "outputs" / "diagnose" / "real_baselines.json").read_text())
B0, B1, B2 = BASE["real"], BASE["random"], BASE["nearest"]
SEL = R.SWEEP["DDPM 100, g 1"]  # the selected configuration: area err, rooms ==, +-1, collapsed, isolated, VALID, corr A, corr N, seconds
assert (B0["area_err_median_pct"], B0["rooms_equal_pct"], B0["valid_pct"]) == (0.8, 81.2, 100.0), "reader ceiling changed"

wil = lambda k, n: f"{R.wilson(k, n)[0]:.1f}–{R.wilson(k, n)[1]:.1f}"
VAL_POS = np.linspace(0, 492, 16).astype(int).tolist()
SEC3 = {}

# ----------------------------------------------------------------------------------------------- Section 8
SEC3["8"] = [
    ("p0", "All experiments so far test one trained model, the baseline EMA weights at step 50,000. They ask what the model does, how that depends on the sampler, and where it stands against real floors. This section gives the design before Section 9 gives the numbers. A design that changes only one factor at a time was used wherever the cost allowed it."),
]

SEC3["8.1"] = [
    ("p0", f"**Data.** The official plan-level split is used. All requests come from the validation split (493 floors). The 16 requests are the floors at evenly spaced positions of that split ({', '.join(str(i) for i in VAL_POS[:6])}, …, {VAL_POS[-1]}), so the selection is deterministic and does not depend on the results. The floor’s own area and room count are the request: the areas range from {min(R.ASKED_AREA)} to {max(R.ASKED_AREA)} m² (median {R.median(R.ASKED_AREA):g} m²) and the room counts from {min(R.ASKED_ROOMS)} to {max(R.ASKED_ROOMS)} (median {R.median(R.ASKED_ROOMS):g}). This choice makes the reader’s own error on the real floor the floor of what any sample can score. The 504 test floors have not been used by any experiment."),
    ("p", "**Model and runs.** One model was trained once with seed 0 (Section 6.6), so the experiments contain no training variance: all intervals describe sampling variability over the 16 floors, not variability between trainings. Sampling used one draw per configuration and floor, except for the best-of-N probe (8 draws per floor). The four-plan comparison and the first samples use the default 2 × 2 request grid of the sampling script (50 and 110 m², 5 and 10 rooms), which is a different request set from the 16 floors."),
    ("p", "**Procedure and hardware.** Sampling ran in batches of 8 on a Colab T4 GPU with the EMA weights. The seeds are given in Section 6.9; all configurations of one experiment start from the same noise. The reader and validator are the code of Section 3.2, applied identically to samples and to real floors. The scripts print the tables of Section 9, and the numbers were copied from their output into the diagnosis note of 29 October 2026 and into this report; the reference floors of stage 5 were computed on the laptop on 12 November 2026."),
]

SEC3["8.2"] = [
    ("p0", "{ref:tab_vars} lists what was changed on purpose, what was measured and what was held fixed."),
    table("tab_vars", "Independent, dependent and controlled variables.", [1700, 2600, 5338], ["Kind", "Variable", "Levels or definition"], [
        ["Independent", "Sampler", "DDIM; ancestral DDPM"],
        ["Independent", "Number of steps", "DDIM 50 and 250; DDPM 100 and 1,000"],
        ["Independent", "Start of the timestep grid", "“leading” (first step t = 980) or “trailing” (t = 999), for DDIM at 50 steps"],
        ["Independent", "Guidance scale", "0, 1, 2, 4 (four plans); 1, 2, 3, 5 (sweep); 7.5 (first default)"],
        ["Independent", "Weights", "EMA or raw (noise-prediction error only)"],
        ["Independent", "Noise level of the reconstruction", "t₀ = 100, 300, 600, 999"],
        ["Independent", "Candidates per request", "k = 1 to 8"],
        ["Dependent", "Outcome measures", "Section 8.5: area error, room count, VALID, isolated pixels, collapse, correlations, pass@k, time"],
        ["Controlled", "Weights, floors, requests", "Baseline EMA at step 50,000; the same 16 validation floors and the same request for every configuration"],
        ["Controlled", "Reader and validator", "The code of Section 3.2, unchanged; the same thresholds for every condition"],
        ["Controlled", "Starting noise", "The same seeds for every configuration of an experiment"],
        ["Not controlled", "Training seed and training data order", "One run only"],
    ], fs=8.5, aligns=["l", "l", "l"], first_col_bold=True, keep=False),
]

SEC3["8.3"] = [
    ("p0", "The reference conditions are B0 to B2 of {ref:tab_baselines}: the requested floor read back, a random real training floor, and the nearest real training floor. They use the same 16 requests, the same reader and the same validator as the model, so a difference between a model row and a reference row comes from the plan and not from the measurement. B3, the model with its first sampler, is the control for the sampler change; it was measured on four plans only. The registered controls with the trained model (unconditional sampling and shuffled constraints, PR3) are part of the final evaluation and have not been run, with one exception: guidance 0, which is unconditional sampling, was drawn for the four plans of the first comparison."),
    ("p", "One limit of the comparison must be stated. The sampler and the guidance scale were chosen on the same 16 floors that are reported, so the reported numbers of the selected configuration are optimistic. Only the final evaluation on the test split removes this effect."),
]

SEC3["8.4"] = [
    ("p0", "{ref:tab_scen} lists the experiments. E1 to E3 and E5 are diagnostic or reference experiments; E4 is the best-of-N probe; E6 is the paired check of the fine-tune."),
    table("tab_scen", "Experiments, data and scripts.", [550, 2800, 3500, 2788], ["No.", "Question", "Data and settings", "Script"], [
        ["E1", "Are the weights and the denoising loop sound?", "Noise-prediction error at 7 timesteps on 32 floors per split (EMA and raw); 4 validation floors noised to t₀ and denoised again", "scripts/diagnose_sampling.py"],
        ["E2", "Why were the first samples speckled?", "4 requests (50 and 110 m², 5 and 10 rooms), seed 0, guidance 1: DDIM from t = 980, DDIM from t = 999, DDPM 1,000 steps; guidance 0, 1, 2, 4 at the first setting", "scripts/diagnose_sampler_variants.py"],
        ["E3", "Which sampler and guidance scale are best?", "16 validation floors, 8 settings (DDIM 50 and 250 steps, DDPM 100 steps; guidance 1 to 5)", "scripts/sweep_sampler.py"],
        ["E4", "How much do several candidates help?", "16 requests × 8 candidates, DDPM 100 steps, guidance 1", "scripts/best_of_n.py"],
        ["E5", "What would real floors score?", "B0, B1 (25 draws per request) and B2 on the same 16 requests", "scripts/real_baselines.py"],
        ["E6", "Does the time-embedding route help?", "Checkpoint 2,000 of the fine-tune on all 493 validation floors, same requests and seeds as the baseline; adoption rule fixed before the run", "scripts/eval_checkpoint.py, scripts/compare_paired.py"],
    ], fs=8, aligns=["c", "l", "l", "l"], keep=False),
]

SEC3["8.5"] = [
    ("p0", "{ref:tab_metrics} defines the measures. The first group are the registered measures of {ref:tab_pr}; the rest are diagnostics that explain them. KID, the memorization check and the controls with the model are registered for the final evaluation and have not been measured."),
    table("tab_metrics", "Evaluation metrics.", [2500, 4300, 1500, 1338], ["Metric", "Definition", "Target", "Measured"], [
        ["Median area error (PR2)", "Median of e_{A} = |A′ − A| / A over the plans, {ref:eq_read}", "≤ 10 %", "Yes"],
        ["Room count equal; within ±1 (PR1)", "Share of plans with N′ = N; with |N′ − N| ≤ 1", "≥ 40 %; ≥ 80 %", "Yes"],
        ["VALID share (PR5)", "Share of plans with no violation of the three rules", "≥ 70 %", "Yes"],
        ["Area within 10 %", "Share of plans with e_{A} ≤ 0.10", "Diagnostic", "Yes"],
        ["Collapsed plans", "Plans with A′ < 0.2 A", "Diagnostic", "Yes"],
        ["Isolated pixels", "Set pixels without a set 4-neighbour, per channel, in %; real floors give 0", "Diagnostic", "Yes"],
        ["Correlations", "Pearson r between A and A′, and between N and N′, over the 16 requests", "Diagnostic", "Yes"],
        ["Noise-prediction error", "Mean squared error of ε at a fixed timestep on real floors", "Diagnostic", "Yes"],
        ["Reconstruction error", "Share of pixels that differ after noising a real floor to t₀ and denoising it", "Diagnostic", "Yes"],
        ["pass@k", "Share of requests with at least one match among the first k candidates, {ref:eq_passk}", "Diagnostic", "Yes"],
        ["Sampling time", "Seconds for 16 plans on a T4 (batch 8)", "≤ 30 s per plan (PR6)", "Yes"],
        ["KID (PR4), memorization, controls with the model (PR3)", "Section 3.1.6", "Reported", "No"],
    ], fs=8, aligns=["l", "l", "l", "c"], keep=False),
]

# ----------------------------------------------------------------------------------------------- Section 9
SEC3["9"] = [
    ("p0", "All numbers in this section are measured on the validation split. The test split has not been used. Sections 9.1 to 9.4 use 16 validation floors, on which the sampler was chosen; Section 9.5 ends with the full validation split of 493 floors, which replaces the 16-floor values as the reference. They are reported as found, including the results that do not meet the registered targets; interpretation is kept short and is collected in Section 10. Single-draw results and best-of-N results are never mixed."),
]

_REF_ROWS = [
    ["B0, requested floor read back", "16", f"{B0['area_err_median_pct']:.1f} %", f"{B0['area_within_10_pct']:.0f} %", f"{B0['rooms_equal_pct']:.1f} %", f"{B0['rooms_within_1_pct']:.0f} %", f"{B0['valid_pct']:.0f} %", f"{B0['corr_area']:.2f} / {B0['corr_rooms']:.2f}"],
    ["B1, random real floor", str(B1["n_plans"]), f"{B1['area_err_median_pct']:.1f} %", f"{B1['area_within_10_pct']:.1f} %", f"{B1['rooms_equal_pct']:.1f} %", f"{B1['rooms_within_1_pct']:.1f} %", f"{B1['valid_pct']:.1f} %", f"{B1['corr_area']:.2f} / {B1['corr_rooms']:.2f}".replace("-", "−")],
    ["B2, nearest real floor", "16", f"{B2['area_err_median_pct']:.1f} %", f"{B2['area_within_10_pct']:.0f} %", f"{B2['rooms_equal_pct']:.1f} %", f"{B2['rooms_within_1_pct']:.0f} %", f"{B2['valid_pct']:.0f} %", f"{B2['corr_area']:.2f} / {B2['corr_rooms']:.2f}"],
]

SEC3["9.1"] = [
    ("p0", "{ref:tab_refcond} gives the three reference conditions on the 16 validation requests. They involve no model."),
    table("tab_refcond", "Reference conditions on real floors (16 validation requests).", [2500, 700, 1000, 950, 1050, 800, 800, 1838],
          ["Condition", "Plans", "Median area error", "Area ≤ 10 %", "Rooms equal", "±1", "VALID", "Correlation A / N"], _REF_ROWS, fs=8, aligns=["l", "c", "c", "c", "c", "c", "c", "c"]),
    ("p", f"B0 agrees with the ceiling of Section 3.2.6: the reader’s median area error is {B0['area_err_median_pct']} % and its room count is exact on {B0['rooms_equal_pct']} % of these floors. B1 shows what a generator would score if it drew realistic plans and ignored the request: a median area error of {B1['area_err_median_pct']} %, an exact room count in {B1['rooms_equal_pct']} % of the plans and within one room in {B1['rooms_within_1_pct']} %, with no correlation to the request (r = −0.07 and −0.04). Its VALID share, {B1['valid_pct']} %, is the realism ceiling and agrees with the {87.2} % found earlier on all real validation and test floors. B2, a copy of the nearest training floor, follows the request almost perfectly ({B2['rooms_equal_pct']} % exact room count) and is VALID in every case; this is what retrieval offers, with no new plan. The first sampler of the model (B3) was measured on four plans only: it read back 29, 4, 27 and 26 m² for requests of 50, 50, 110 and 110 m², and 33, 8, 33 and 60 rooms for requests of 5, 10, 5 and 10."),
]

_VAR_ROWS = [["Request (m², rooms)", "—", "50, 50, 110, 110", "5, 10, 5, 10"]]
for name, _set, iso, area, rooms in R.VARIANTS4:
    nm = name if name.startswith("Real") else name
    if name.startswith("Real"):
        _VAR_ROWS.append(["Real validation floors (reference, 4 other floors)", f"{iso[0]:.1f} / {iso[1]:.1f} / {iso[2]:.1f}", ", ".join(map(str, area)), ", ".join(map(str, rooms))])
    else:
        _VAR_ROWS.append([name, f"{iso[0]:.1f} / {iso[1]:.1f} / {iso[2]:.1f}", ", ".join(map(str, area)), ", ".join(map(str, rooms))])

_SWEEP_ROWS = []
for key in ["DDIM 50, g 1", "DDIM 50, g 2", "DDIM 50, g 3", "DDIM 50, g 5", "DDIM 250, g 1", "DDPM 100, g 1", "DDPM 100, g 2", "DDPM 100, g 3"]:
    ae, re_, r1, col, iso, val, ca, cr, sec = R.SWEEP[key]
    name = key.replace(", g ", ", guidance ").replace("DDIM 50", "DDIM, 50 steps").replace("DDIM 250", "DDIM, 250 steps").replace("DDPM 100", "DDPM, 100 steps")
    _SWEEP_ROWS.append([name, f"{ae:.1f} %", f"{re_:.1f} %", f"{r1:.1f} %", f"{col} / 16", f"{iso[0]:.1f} / {iso[1]:.1f} / {iso[2]:.1f}", f"{val:.1f} %",
                        "—" if ca is None else f"{ca:.2f} / {cr:.2f}", "—" if sec is None else f"{sec} s"])
_SWEEP_ROWS.append(["**Registered target**", "**≤ 10 %**", "**≥ 40 %**", "**≥ 80 %**", "—", "real: 0", "**≥ 70 %**", "—", "≤ 30 s per plan"])

_BON_ROWS = [["Per plan (128 candidates)", "23 %", "5 %", "11 %", "40 %", "4 %"]]
for k in (1, 2, 4, 8):
    _BON_ROWS.append([f"pass@{k}"] + [f"{R.BON_PASS[c][k - 1]} %" for c in ("area", "rooms ==", "rooms +-1", "valid", "all")])

SEC3["9.2"] = [
    ("p0", "**(a) The weights and the denoising loop are sound (E1).** The noise-prediction error is low at every timestep and the same on training and validation floors ({ref:fig_eps}a). With the EMA weights it falls from 0.0018 at t = 10 to a minimum of 0.00014 at t = 250 and rises to 0.00048 at t = 750; on validation floors the values are within 12 % of those on training floors at every timestep, so there is no sign of overfitting. The EMA weights are better than the raw weights at low noise (validation error 0.0019 against 0.0046 at t = 10), as expected. In the reconstruction test, a real validation floor that was noised to t₀ = 100 or 300 and denoised again returned with no difference ({ref:fig_eps}b); at t₀ = 600, 0.4 % of the floor pixels differed; at t₀ = 999 the input holds no trace of the floor and the result is a different plan (37.4 % of the floor pixels differ with the EMA weights, 39.6 % with the raw weights). The weights therefore do what a denoiser should do."),
    figure("fig_eps", "fig_eps.png", 6.2, "Check of the weights: noise-prediction error (a) and reconstruction of noised real floors (b)."),
    ("p0", "**(b) The first samples and the cause of the speckle (E2).** At step 50,000 the first sampler (DDIM, 50 steps, guidance 7.5) gave plans with 33, 8, 33 and 60 rooms for requests of 5, 10, 5 and 10 rooms, and the plans were speckled. Guidance was not the cause: guidance 0 gave 18, 12, 43 and 62 rooms, guidance 1 gave 20, 18, 29 and 60, and the speckle was the same. {ref:tab_variants} compares samplers on the four plans with the same seed. Starting the DDIM grid at t = 999 instead of t = 980 removed almost all isolated wall and room pixels (27.6 % to 1.4 % and 14.8 % to 0.2 %), and 1,000-step ancestral sampling reduced them further; isolated door pixels stayed high with DDIM (20.8 %) and fell to 4.7 % with DDPM. The change of sampler removed the speckle but not the misses: 1,000-step DDPM read back 54, 1, 114 and 105 m² for 50, 50, 110 and 110 m², and 7, 6, 11 and 10 rooms for 5, 10, 5 and 10 ({ref:fig_speckle}a)."),
    table("tab_variants", "Four-plan comparison of samplers (guidance 1, same seed).", [3300, 1900, 2438, 2000],
          ["Sampler", "Isolated pixels %", "Read-back area (m²)", "Read-back rooms"], _VAR_ROWS, fs=8, aligns=["l", "c", "c", "c"],
          note="Isolated pixels: share of the set pixels of walls / rooms / doors and windows that have no set 4-neighbour."),
    ("p0", "**(c) Sampler and guidance sweep (E3).** {ref:tab_sweep} gives the sweep on 16 validation floors. DDIM kept its speckle at any step count, and 250 steps were worse than 50 (isolated wall pixels 12.7 % against 8.0 %). Ancestral DDPM with 100 steps removed it (0.3 %, 0.0 % and 2.9 %), gave the lowest median area error (22.8 %) and the highest VALID share among single draws (50.0 %, equal to guidance 2). Higher guidance raised the correlation with the request (0.88, 0.91 and 0.92 for the area and 0.31, 0.43 and 0.48 for the room count at scales 1, 2 and 3) but made large plans overshoot (102 m² requested, 196 m² read back at scale 3), so the median area error grew (22.8 %, 27.3 %, 37.2 %; {ref:fig_guidance}). Guidance 1 was therefore selected. **No setting meets any registered target.**"),
    figure("fig_speckle", "fig_speckle.png", 6.2, "Isolated pixels by sampler: four plans (a) and 16 validation floors (b)."),
    table("tab_sweep", "Sampler and guidance sweep on 16 validation floors (single draw per floor).", [1950, 850, 800, 750, 800, 1300, 750, 900, 1538],
          ["Setting", "Median area error", "Rooms equal", "±1", "Collapsed", "Isolated pixels %", "VALID", "Corr. A / N", "Time"], _SWEEP_ROWS, fs=7.5, aligns=["l", "c", "c", "c", "c", "c", "c", "c", "c"],
          note="Median area error; collapsed = read-back area under 20 % of the request; isolated pixels in % for walls / rooms / doors and windows; correlations for area / room count; time for 16 plans on a T4."),
    ("p0", f"**(d) Adherence of the selected configuration.** With ancestral DDPM, 100 steps and guidance 1, the read-back area follows the request ({{ref:fig_adherence}}a): {R.WITHIN10_G1} of 16 plans are within 10 %, {R.WITHIN18_G1} within 18 %, and three requests (20, 40 and 45 m²) collapsed to 0–7 m². The room count does not follow the request ({{ref:fig_adherence}}b): none of the 16 plans has the requested count, one is within one room, and {R.ROOMS_TOO_MANY_G1} of 16 read back more rooms than requested; the median read-back count is {int(R.MEDIAN_GOT_ROOMS_G1)} for a median request of {int(R.median(R.ASKED_ROOMS))}. The plans are fragmented rather than empty: the typical error is too many rooms. In {{ref:fig_adherence}}b, values above 66 rooms are drawn at 66."),
    figure("fig_adherence", "fig_adherence.png", 6.2, "Requested against read-back area (a) and room count (b) for the selected configuration."),
    ("p0", "**(e) Best of eight candidates (E4).** {ref:tab_bon} and {ref:fig_passk} show what drawing eight candidates per request gives. A single draw meets all three criteria (area within 10 %, room count within one, VALID) for 4 % of the plans; with two candidates, 0 % of the requests have a match; with four, 12 %; with eight, 25 % (4 of 16 requests). A VALID plan is found for every request with six candidates, and an area match for 94 % of the requests with eight. The room count is the limit: 110 of the 128 candidates (86 %) read back more rooms than requested, the read-back count for one request varies widely (for one request of 7 rooms, from 8 to 52; for one of 12 rooms, from 14 to 60; one candidate for a 20 m² request read back 243 rooms), and the median read-back count over all candidates is 18 for a median request of 8. For 12 of the 16 requests no candidate met all three criteria."),
    table("tab_bon", "Best-of-8 probe (DDPM, 100 steps, guidance 1; 16 requests).", [2200, 1450, 1300, 1450, 1250, 1988],
          ["", "Area ≤ 10 %", "Rooms equal", "Rooms ±1", "VALID", "All three"], _BON_ROWS, fs=8.5, aligns=["l", "c", "c", "c", "c", "c"],
          note="Per plan: share of all 128 candidates. pass@k: share of the 16 requests with at least one match among the first k candidates. “All” = area within 10 %, rooms within one and VALID."),
    figure("fig_passk", "fig_passk.png", 5.0, "Share of requests with a match among the first k candidates."),
    ("p0", "The check that selects a candidate is the reader that scores it, so these results measure a procedure (draw eight, keep a match) and not the quality of one draw. They are reported separately from the single-draw results. Whether the plans chosen by this procedure look like real plans was not inspected for this report: the grid image written by the script (best_of_n.png) is not among the project files."),
    ("p0", "**(f) The fine-tune (stage 4, experiment E6).** The fine-tune adds the constraints to the timestep embedding. Its checkpoint at step 2,000 was evaluated on all 493 validation floors with the same requests, seeds and sampler as the baseline, so the two models can be compared floor by floor. The rule was fixed before the run: the fine-tune is adopted only if its 95 % Wilson interval for rooms exact or for rooms within one lies entirely above the baseline's, and the median nearest-training IoU of its plans is at most that of real validation floors plus 0.05. {ref:tab_ft} gives the paired result; the p-values are from the exact McNemar test on the discordant floors."),
    table("tab_ft", "Baseline and fine-tune (checkpoint 2,000) on the same 493 validation floors.", [2300, 1700, 1900, 1250, 1250, 1238],
          ["Measure", "Baseline", "Fine-tune", "Only fine-tune", "Only baseline", "McNemar p"], [
        ["Rooms exact", "19 (3.9 %)", "11 (2.2 %)", "7", "15", "0.13"],
        ["Rooms within one", "53 (10.8 %)", "41 (8.3 %)", "21", "33", "0.13"],
        ["Area within 10 %", "90 (18.3 %)", "85 (17.2 %)", "32", "37", "0.63"],
        ["VALID", "165 (33.5 %)", "138 (28.0 %)", "20", "47", "0.001"],
    ], fs=8, aligns=["l", "c", "c", "c", "c", "c"], first_col_bold=True),
    ("p", "The registered rule is not met. For rooms exact the fine-tune's interval is 1.3–4.0 % against 2.5–5.9 % for the baseline, and for rooms within one 6.2–11.1 % against 8.3–13.8 %. Its plans are not copies (median nearest-training IoU 0.389 against 0.634 for real floors), but its share of valid plans is lower than the baseline's, and this difference is the only one that is statistically clear. The fine-tune is therefore not adopted. An earlier check on 16 floors had suggested an improvement; on 493 floors it did not hold. The result is limited to an intermediate checkpoint: the run was resumed and finished all 10,000 steps on 9 December 2026, but the final weights were not evaluated before this report."),
]

_CMP = [
    ["B0, requested floor", f"{B0['area_err_median_pct']:.1f} %", f"{B0['area_within_10_pct']:.0f} %", f"{B0['rooms_equal_pct']:.1f} %", f"{B0['rooms_within_1_pct']:.0f} %", f"{B0['valid_pct']:.0f} %"],
    ["B2, nearest real floor (copy)", f"{B2['area_err_median_pct']:.1f} %", f"{B2['area_within_10_pct']:.0f} %", f"{B2['rooms_equal_pct']:.1f} %", f"{B2['rooms_within_1_pct']:.0f} %", f"{B2['valid_pct']:.0f} %"],
    ["B1, random real floor (ignores request)", f"{B1['area_err_median_pct']:.1f} %", f"{B1['area_within_10_pct']:.1f} %", f"{B1['rooms_equal_pct']:.1f} %", f"{B1['rooms_within_1_pct']:.1f} %", f"{B1['valid_pct']:.1f} %"],
    ["**Model, single draw** (DDPM, 100 steps, guidance 1)", f"**{SEL[0]:.1f} %**", f"**{100 * R.WITHIN10_G1 / 16:.1f} %**", f"**{SEL[1]:.1f} %**", f"**{SEL[2]:.1f} %**", f"**{SEL[5]:.1f} %**"],
    ["Model, best of 8 (share of requests with a match)", "—", "94 %", "38 %", "56 %", "100 %"],
    ["Registered target (single draw)", "≤ 10 %", "—", "≥ 40 %", "≥ 80 %", "≥ 70 %"],
]

SEC3["9.3"] = [
    ("p0", "{ref:tab_cmp} puts the model between the reference conditions. On the area, the model is better than a random real floor (median error 22.8 % against 46.0 %) and far from a copy (0.3 %), which is what a conditioned model with a moderate adherence should show. On the room count it is worse than a random real floor: 0 % exact and 6.2 % within one room, against 7.2 % and 25.2 %. The reason is the fragmentation of Section 9.2d: a generator that over-counts rooms scores below a procedure that draws any real plan, because the room count of a real plan at least lies in the range of the data. For validity the model reaches 50.0 % against 86.2 % for random real floors. The best-of-8 row counts requests, not plans, and is not comparable with the others; it is shown to place the selection result."),
    table("tab_cmp", "Comparison of the model with the reference conditions and the targets (16 validation requests).", [3700, 1200, 1100, 1200, 1100, 1338],
          ["Condition", "Median area error", "Area ≤ 10 %", "Rooms equal", "±1", "VALID"], _CMP, fs=8.5, aligns=["l", "c", "c", "c", "c", "c"]),
]

_ABL = [
    ["Weights: raw instead of EMA", "Noise-prediction error at t = 10, 100, 250 (validation floors)", "0.0019, 0.00023, 0.00015 with EMA against 0.0046, 0.00054, 0.00028 with raw (2.4, 2.3 and 1.9 times higher)"],
    ["Start of the DDIM grid: t = 980 instead of 999", "Isolated wall / room pixels, 4 plans", "27.6 % / 14.8 % against 1.4 % / 0.2 %"],
    ["Sampler: DDIM 50 steps instead of DDPM 100 steps", "16 floors, guidance 1", "Isolated walls 8.0 % against 0.3 %; median area error 35.8 % against 22.8 %; VALID 12.5 % against 50.0 %"],
    ["Steps: DDIM 250 instead of 50", "16 floors, guidance 1", "Isolated walls 12.7 % against 8.0 %; median area error 29.1 % against 35.8 %; VALID 18.8 % against 12.5 %"],
    ["Guidance 3 instead of 1 (DDPM, 100 steps)", "16 floors", "Median area error 37.2 % against 22.8 %; room-count correlation 0.48 against 0.31; VALID 37.5 % against 50.0 %"],
]

SEC3["9.4"] = [
    ("p0", "A component ablation of the model (without cross-attention, without guidance dropout, without the cosine schedule, with a different conditioning route) was not done. Each variant is a new training of about 36–39 GPU-hours on a T4, which the project could not afford within its schedule. The fine-tune of stage 4 would have been the first model-side comparison, between cross-attention only and cross-attention plus the timestep-embedding route, and it was evaluated only at its step-2,000 checkpoint (Section 9.2). What was ablated is the sampling pipeline and the averaging of the weights ({ref:tab_ablation}); each row changes one factor and keeps the rest of the setting."),
    table("tab_ablation", "Effect of single factors on the sampling pipeline and the weights.", [3000, 2600, 4038], ["Change", "Measured on", "Effect"], _ABL, fs=8, aligns=["l", "l", "l"], keep=False),
]

_STAT = []
_STAT.append(["Median area error, single draw", "16", f"{R.MEDIAN_ERR_G1:.1f} %", f"{R.MEDIAN_ERR_G1_CI[0]:.1f}–{R.MEDIAN_ERR_G1_CI[1]:.1f} %", "Percentile bootstrap, 10,000 resamples"])
for name, k, n in [("Area within 10 %, single draw", R.WITHIN10_G1, 16), ("Room count equal, single draw", 0, 16), ("Room count within ±1, single draw", 1, 16), ("VALID, single draw", 8, 16), ("Collapsed plans, single draw", 3, 16),
                   ("Area within 10 %, per plan (best-of-8 probe)", 30, 128), ("Rooms within ±1, per plan", 14, 128), ("All three criteria, per plan", 5, 128),
                   ("Area match, pass@8", 15, 16), ("Rooms ±1, pass@8", 9, 16), ("All three criteria, pass@8", 4, 16), ("VALID, pass@8", 16, 16)]:
    _STAT.append([name, str(n), f"{100 * k / n:.1f} %", f"{wil(k, n)} %", "Wilson score"])
_STAT.append(["Correlation, requested and read-back area", "16", f"{R.CORR_AREA_G1:.2f}", f"{R.CORR_AREA_CI[0]:.2f} to {R.CORR_AREA_CI[1]:.2f}", "Fisher z"])
_STAT.append(["Correlation, requested and read-back rooms", "16", f"{R.CORR_ROOMS_G1:.2f}", f"{R.CORR_ROOMS_CI[0]:.2f} to {R.CORR_ROOMS_CI[1]:.2f}".replace("-", "−"), "Fisher z"])

SEC3["9.5"] = [
    ("p0", "{ref:tab_stats} gives 95 % intervals for the main results of the selected configuration. Proportions use the Wilson score interval [#Wilson], the median uses a percentile bootstrap over the 16 floors [#Efron], and the correlations use Fisher’s z transformation [#Fisher]. The median in the table, computed from the rounded per-plan areas, is 23.0 %; the script log gives 22.8 % from the unrounded areas, and the text uses the log value. The per-plan proportions of the best-of-8 probe treat the 128 candidates as independent, which they are not (eight candidates share one request), so those intervals are too narrow; the pass@8 rows count requests and do not have this problem."),
    table("tab_stats", "Point estimates and 95 % intervals (selected configuration, 16 validation floors).", [3500, 600, 1150, 1700, 2688], ["Quantity", "n", "Estimate", "95 % interval", "Method"], _STAT, fs=8, aligns=["l", "c", "c", "c", "l"], keep=False),
    ("p", f"Three limits follow. First, with 16 floors the intervals are wide: the interval of the median area error ({R.MEDIAN_ERR_G1_CI[0]:.1f}–{R.MEDIAN_ERR_G1_CI[1]:.1f} %) contains the target of 10 %, and the interval of the VALID share ({wil(8, 16)} %) contains 70 %, so for H1 and H4 these data cannot separate “near the target” from “far from it”, although the point estimates are on the wrong side. For H2 they can: the upper end of the interval for an exact room count ({wil(0, 16).split('–')[1]} %) is below the 40 % target and that for a count within one room ({wil(1, 16).split('–')[1]} %) is below 80 %. Second, one training run was made, so no variance between trainings is estimated and the intervals describe the sampling of floors only. Third, the sampler was chosen on the same floors, so the estimates are optimistic. No hypothesis test was run: the comparison is between an estimate and a fixed target, and the interval is the more informative quantity. The full validation split addresses the first and the third limit; it is reported next."),
    ("p", "**Full validation split (30 November 2026).** The selected configuration (DDPM, 100 steps, guidance 1, one draw per request) was run on all 493 validation floors, each floor’s own area and room count being the request, and the reference conditions B0 to B2 were recomputed on the same 493 requests (B1 with 5 random training floors per request). {ref:tab_full} gives the result. The 16-floor numbers were optimistic: the median area error is 36.1 % instead of 22.8 %, the VALID share 33.5 % instead of 50.0 %, and 91 of the 493 plans (18 %) collapse below a fifth of the requested area. The correlation between the requested and the read-back area falls from 0.88 to 0.16, and for the room count it is 0.00. The model is still better than a random real floor on the area (18.3 % of plans within 10 %, against 11.4 %), but on the room count it is worse (3.9 % exact and 10.8 % within one room, against 9.4 % and 26.3 %), so on the full split the room count is not followed at all. Leaving out the eight flagged near-duplicate floors changes no figure by more than 0.7 percentage points (485 floors: area within 10 % 17.9 %, rooms exact 3.9 %, within one room 10.9 %, VALID 33.6 %), so the duplicates of Section 4.6 do not inflate the result. These 493-floor values replace the 16-floor values as the reference for any later change; a change counts as an improvement only if its interval for the exact or the within-one room count lies above that of {ref:tab_full}, with the memorization check of Section 10.1 unchanged."),
    table("tab_full", "Selected configuration and reference conditions on all 493 validation floors (single draw; 95 % Wilson intervals).", [2900, 1000, 1500, 1300, 1400, 1538],
          ["Condition", "Median area error", "Area ≤ 10 %", "Rooms equal", "±1", "VALID"], [
              ["**Model, single draw**", "**36.1 %**", "**18.3 %** (15.1–21.9)", "**3.9 %** (2.5–5.9)", "**10.8 %** (8.3–13.8)", "**33.5 %** (29.4–37.7)"],
              ["Model, without the 8 flagged floors (485)", "36.8 %", "17.9 %", "3.9 %", "10.9 %", "33.6 %"],
              ["B0, requested floor read back", "0.8 %", "99.0 %", "91.5 %", "99.0 %", "86.4 %"],
              ["B1, random real floor (2,465 plans)", "43.9 %", "11.4 %", "9.4 %", "26.3 %", "88.9 %"],
              ["B2, nearest real floor", "0.9 %", "99.0 %", "92.3 %", "98.4 %", "89.7 %"],
              ["Registered target (single draw)", "≤ 10 %", "—", "≥ 40 %", "≥ 80 %", "≥ 70 %"],
          ], fs=8, aligns=["l", "c", "c", "c", "c", "c"]),
]

_PERF = [
    ["Training speed", "2.6–2.8 s per step, T4, batch 16, fp16, gradient checkpointing", "From the training log"],
    ["Training time, 50,000 steps", "About 36–39 GPU-hours", "Computed from the speed; the run was spread over several sessions and the hours were not summed"],
    ["Training energy", "About 2.5–2.7 kWh", "Computed: T4 board power 70 W times the hours, before data-center overhead"],
    ["Memory", "Fits one T4 at batch 16; does not fit the 9 GiB GPU limit of the laptop at batch 8", "Probe and measurement of 7 Oct 2026"],
    ["Model size", "61.6 M parameters; 123.5 MB as FP16 ONNX", "Counted; file size"],
    ["Sampling, T4, batch 8: DDPM 100 steps, guidance 1", f"{R.SWEEP['DDPM 100, g 1'][8]} s for 16 plans, 10.3 s per plan", "Sweep log"],
    ["Sampling, T4: DDPM 100 steps, guidance 2 or 3", f"{R.SWEEP['DDPM 100, g 2'][8]} s for 16 plans, 20.4 s per plan", "Two network passes per step"],
    ["Sampling, T4: DDIM 250 steps, guidance 1", f"{R.SWEEP['DDIM 250, g 1'][8]} s for 16 plans, 25.3 s per plan", "Sweep log"],
    ["Best of 8, T4", "About 82 s per request", "Computed: 8 times 10.3 s"],
    ["Laptop, ONNX FP16 with Core ML: DDIM, 50 steps", "13.7 s sampling, 15.1 s end to end", "Measured 8 Oct 2026 with untrained weights ({ref:tab_speed}); speed does not depend on the weights"],
    ["Laptop, selected sampler (DDPM, 100 steps)", "Not measured; about 27 s if the 0.27 s per step of the measured graph holds", "Estimate; the ONNX loop still implements DDIM"],
    ["Reader and mesh, laptop", "About 5 ms per floor each", "Measured on 122 real floors"],
]

SEC3["9.6"] = [
    ("p0", "{ref:tab_perf} collects the resource measures. The cost of one request is the number of sampling steps times one or two U-Net evaluations (two unless the guidance scale is 1), so the selected setting costs 100 network evaluations of one 61.6 M-parameter U-Net on a batch of plans. Training was the largest cost; sampling a plan on the T4 takes about 10 s, and the laptop can run a trained model but cannot train it."),
    table("tab_perf", "Computational performance.", [3100, 3500, 3038], ["Item", "Measurement", "Source or note"], _PERF, fs=8, aligns=["l", "l", "l"], first_col_bold=True, keep=False),
]

# ----------------------------------------------------------------------------------------------- Section 10
SEC3["10"] = [
    ("p0", "The template lists eight kinds of robustness test. {ref:tab_kinds} says which of them apply to this project, which were done and which were not. The choice follows the risks of Section 2.6: the constraint adherence (R2) and the plans’ dependence on the sampler and on the random seed matter more here than cross-validation or missing sensor channels."),
    table("tab_kinds", "Kinds of validation and robustness tests and their status.", [2400, 4300, 2938], ["Kind of test", "What was done", "Where"], [
        ["Cross-validation", "Not used. A fixed official split and one trained model; k-fold would need k trainings of 36–39 GPU-hours", "—"],
        ["Multiple random seeds", "Sampling: 8 seeds per request. Training: one seed only", "Section 10.2, R6"],
        ["Noise injection", "A real floor noised to four levels and denoised again", "Section 9.2a, R5"],
        ["Missing features", "Not applicable to the inputs (two numbers). Missing conditions: guidance 0 on four plans, and 10 % condition dropout in training", "Section 9.2b"],
        ["Reduced training data", "Not done", "—"],
        ["Distribution shift", "Small requests (collapse) examined; requests outside the training range are clamped by the code and were not tested; no second data source", "Section 10.2, R7"],
        ["Different hardware", "ONNX FP16 against PyTorch; T4 against the laptop, speed only", "Section 10.2, R8 and R9"],
        ["Stress and extreme conditions", "Extreme requests inside the best-of-N probe (20 m², 2 rooms)", "Section 10.2, R7"],
    ], fs=8.5, aligns=["l", "l", "l"], first_col_bold=True, keep=False),
]

SEC3["10.1"] = [
    ("p0", "The protocol separates three roles of the data. The training split trains the weights. The validation split is used for every choice and for every number of Section 9: the sampler, the number of steps and the guidance scale were chosen on 16 of its floors. The test split has not been touched and is reserved for one final evaluation of the frozen configuration with the registered measures. Because the validation numbers were also used for selection, they are optimistic and do not validate the model independently; they are evidence for the choices and for the diagnosis, not a final result."),
    ("p", "Three checks were made that do not depend on the selection. The measurement code was validated on real floors before any generated plan was measured (Section 3.2.6 and B0 of {ref:tab_refcond}); the noise-prediction error on validation floors was compared with that on training floors (Section 9.2a); and the reference conditions B1 and B2 were computed with the same reader and validator as the model. What is missing is the independent part: the test split, the registered controls with the trained model and the KID measurement."),
    ("p", "**Memorization check (30 November 2026).** For each of the 493 generated plans of Section 9.5, the nearest training floor was found by mask IoU over the eight rotations and mirror images, and the same was done for the 493 real validation floors as a reference. A generator that reproduced its training set would score above the reference. The generated plans score below it: median IoU 0.371 (90th percentile 0.502, maximum 0.656, none at 0.90 or above), against 0.634 for the real validation floors (90th percentile 0.747, 1.6 % at 0.90 or above). No generated plan is a copy or a near-copy of a training floor. Part of the distance is due to the lower quality of the generated plans (Section 9.5), so the check shows the absence of copying, not originality of design."),
]

_ROB = [
    ["R1", "Start of the DDIM grid: t = 980 instead of 999", "Isolated wall pixels 27.6 % against 1.4 % (4 plans)", "The first sampler was fragile: one grid setting produced the speckle"],
    ["R2", "Sampler: DDIM instead of ancestral DDPM", "Isolated walls 8.0 % against 0.3 %; VALID 12.5 % against 50.0 %", "The choice of sampler matters more than the number of steps"],
    ["R3", "Guidance scale 1, 2, 3 (and 5 for DDIM)", "Median area error 22.8, 27.3, 37.2 %; room-count correlation 0.31, 0.43, 0.48; large plans overshoot", "More guidance trades area accuracy for a little room-count adherence ({ref:fig_guidance})"],
    ["R4", "Number of steps, DDIM 50 and 250", "Median area error 35.8 and 29.1 %; isolated walls 8.0 and 12.7 %", "More steps did not remove the defect"],
    ["R5", "Noise injection: real floor noised to t₀ = 100, 300, 600, 999", "0.0, 0.0, 0.4 and 37.4 % of floor pixels differ (EMA)", "The denoiser is stable under noise up to t₀ = 600; at 999 it generates a new plan"],
    ["R6", "Sampling seed: 8 seeds per request", "One draw meets all three criteria for 4 % of plans, eight draws for 25 % of requests; room counts for one request range from 8 to 52", "Results depend strongly on the seed: a single draw is not representative"],
    ["R7", "Small and extreme requests", "20, 40 and 45 m² collapse to 0–7 m² at guidance 1; a 20 m², 2-room request gave from 4 to 243 rooms over 8 candidates", "The model is least reliable for small areas and few rooms"],
    ["R8", "Export precision: FP16 ONNX instead of PyTorch", "Difference 0.24 % of the output range, limit 2 %", "Deployment does not change the output noticeably"],
    ["R9", "Hardware: T4 against the laptop", "10.3 s per plan on the T4; 13.7 s for 50 DDIM steps on the laptop with Core ML; 218 s on the laptop CPU", "Speed depends on the accelerator; the output does not (measured for the export only)"],
    ["R10", "No condition: guidance 0, four plans (first sampler)", "Read-back 84, 56, 49, 34 m² for requests of 50, 50, 110, 110", "Without the condition the area is unrelated to the request, so the condition has an effect"],
]

SEC3["10.2"] = [
    ("p0", "{ref:tab_robust} lists the stress conditions. Each row changes one factor from the normal operating condition, the selected sampler on the 16 validation floors, and gives the effect. The normal condition itself does not meet the targets, so the table shows sensitivity and not a degradation from a good state."),
    table("tab_robust", "Robustness scenarios and observed effects.", [550, 2500, 3600, 2988], ["No.", "Change", "Effect", "Reading"], _ROB, fs=8, aligns=["c", "l", "l", "l"], keep=False),
    figure("fig_guidance", "fig_guidance.png", 6.2, "Sensitivity to the guidance scale: read-back area (a) and summary measures (b)."),
    ("p", "In {ref:fig_guidance}a, plans that read back less than 1 m² are drawn at 0.5 m². Two results stand out. The method is sensitive to the sampler and to the seed: a good configuration was found only after the diagnosis, and the same request can give plans with very different room counts. And the weights are robust in the sense of a denoiser (R5), so the weak points are the coupling of the two constraints to the generated structure, not the generation of clean plans."),
]

_ACC = [
    ["PR1", "Room count equal ≥ 40 %; within ±1 ≥ 80 %", f"{SEL[1]:.1f} %; {SEL[2]:.1f} % (single draw, 16 floors); 3.9 %; 10.8 % on all 493 floors. Best of 8: 38 %; 56 % of requests", "Not met"],
    ["PR2", "Median area error ≤ 10 %", f"{SEL[0]:.1f} % (95 % interval {R.MEDIAN_ERR_G1_CI[0]:.1f}–{R.MEDIAN_ERR_G1_CI[1]:.1f} %, 16 floors); 36.1 % on all 493 floors. Best of 8: area match for 94 % of requests", "Not met"],
    ["PR3", "Clearly better than the two controls", "Better than a random real floor for the area, worse for the room count, on 16 and on 493 floors; controls with the model not run", "Not assessed"],
    ["PR4", "KID reported for each guidance scale", "Not measured", "Not assessed"],
    ["PR5", "VALID ≥ 70 %", f"{SEL[5]:.1f} % (interval {wil(8, 16)} %, 16 floors); 33.5 % (29.4–37.7 %) on all 493 floors. Best of 8: 100 % of requests", "Not met"],
    ["PR6", "≤ 30 s per plan on the laptop", "13.7 s for 50 DDIM steps (measured, untrained export); the selected 100-step sampler on the laptop not measured, estimate 27 s; 10.3 s on the T4; 19.7 s for one 50-step plan with the trained FP16 export in the application (6 Dec)", "Met for the export; open for the selected sampler"],
    ["PR7", "Watertight meshes: 100 %", "100 % on 122 real floors; generated plans not yet meshed", "Met on real floors"],
    ["PR8", "50,000 steps in about 35 GPU-hours", "50,000 steps done on 28 Oct 2026; about 36–39 GPU-hours computed from the step time", "Met (hours estimated)"],
]

SEC3["10.3"] = [
    ("p0", "{ref:tab_accept} states the acceptance criteria of Section 1.2.2 and the result of each. The targets are unchanged. The functional requirements FR1 to FR9 of Section 1.2.1 are implemented and were verified by tests and demonstrations on real floors and with untrained weights; with trained weights, FR2 (different seeds give different alternatives) is confirmed by the eight candidates per request, and FR7 (the browser interface) was demonstrated with the trained weights on 6 December 2026 (Section 11.1)."),
    table("tab_accept", "Acceptance criteria and results on 30 November 2026 (validation split).", [550, 2700, 4400, 1988], ["ID", "Criterion", "Result", "Verdict"], _ACC, fs=8, aligns=["c", "l", "l", "l"], keep=False),
    ("p", "Summary of the verdicts. Of the registered measures of adherence and validity, PR1, PR2 and PR5 are not met by a single draw of the selected configuration and PR3 is only partly assessed; the target for the room count (PR1) is missed by a wide margin. The best-of-8 procedure reaches the area and validity targets for most requests but not the room-count target, and it is not a single-draw result. The infrastructure targets (PR6 to PR8) are met or open for reasons stated in the table. Stage 4 is complete, but its paired check at step 2,000 found no improvement in the room count (Section 9.2). What would change the verdict is a model whose room count follows the request and an independent evaluation on the test split (stage 6), which was not done before the deadline."),
]

# ----------------------------------------------------------------------------------------------- Section 12 (the two subsections that already had text)
SEC3["12.2"] = [
    ("p0", "Third-party material: the CubiCasa5K data set (CC BY-NC-SA 4.0) and the open-source libraries PyTorch, Hugging Face Diffusers and Accelerate (including its U-Net class and its DDPM and DDIM schedulers), ONNX Runtime, Gradio, trimesh, OpenCV, BeautifulSoup and lxml, and the published methods cited in Sections 1.3.2 and 5 (denoising diffusion, the U-Net, classifier-free guidance, DDIM sampling, AdamW, and the statistical methods of Section 9.5). The system design, the constraint encoder, the room, graph and validation code, the 3D export, the experiment scripts, the experimental design and the analysis of Sections 5 to 10, the work plan and this report are the student’s project work, produced with the AI assistance described in Section 12.3."),
]

SEC3["12.3"] = [
    ("p0", "Generative AI was used in this project and its role is stated in full. The AI assistant Claude (Anthropic), used through Claude Code, (1) helped write and test the project software: the data pipeline, the diffusion model and sampler, the room, graph, validation and 3D code, the ONNX export, the Gradio application and the Google Colab training notebook; (2) ran the literature search of Section 1.3.1 and screened the records; (3) wrote the experiment scripts of Section 8 and the statistics of Section 9.5, proposed the order of the diagnosis of Section 9.2 and ran the reference floors of Section 9.1; and (4) drafted the abstract, the text, tables, figures and work plan of Sections 1 to 13 and the appendices of this report from the project’s own records and measurements. The student specified the system phase by phase, ran the training and the evaluation scripts on Google Colab, and is responsible for the final content of this report."),
]

ORDER3 = ["5", "5.1", "5.2", "5.3", "5.4", "5.5", "5.6", "5.7", "6", "6.1", "6.2", "6.3", "6.4", "6.5", "6.6", "6.7", "6.8", "6.9",
          "7", "7.1", "7.2", "7.3", "7.4", "7.5", "8", "8.1", "8.2", "8.3", "8.4", "8.5", "9", "9.1", "9.2", "9.3", "9.4", "9.5", "9.6",
          "10", "10.1", "10.2", "10.3", "11", "11.1", "11.2", "12", "12.1", "12.2", "12.3", "12.4", "13"]

# ----------------------------------------------------------------------------------------------- Sections 11, 12.1, 12.4, 13 (10 Dec 2026)
SEC3["11"] = [
    ("p0", "This section joins the parts of the system into one pipeline and judges the whole against the aim of Section 1: a tool that turns two numbers, the floor area and the number of rooms, into a checked floor plan and a 3D model on an ordinary laptop."),
]

SEC3["11.1"] = [
    ("p0", "The system has two halves that meet in one file. The offline half runs on Google Colab: the data pipeline of Section 4 turns the CubiCasa5K drawings into masks, the trainer of Section 6 writes checkpoints and the averaged (EMA) weights to Google Drive, and the export script converts the weights to an ONNX model in FP16. The online half runs on the laptop: the Gradio application takes the request, the ONNX model is sampled with guidance, the mask is thresholded, the reader of Section 3.2 finds the rooms and doors, the validator applies its three checks and the mesh code extrudes the walls into a 3D model. The only interface between the halves is the exported model with its model_config.json, which carries the area bounds and the scale, so the application cannot apply a different normalization from the one used in training."),
    ("p", "The integration was tested at three levels. The automated tests (101 test functions in eight files) cover each module and one end-to-end run of the application with an untrained export (Section 3.1.6). The export of the trained baseline weights on 6 December 2026 was compared with PyTorch on the same input: the largest absolute difference was 0.0143 on outputs up to 4.90, which is 0.29 % of the range. The complete chain was then run once in the application with the trained export on the laptop: the request 80 m² and four rooms gave, after 50 sampling steps in 19.7 s with Core ML, a plan of 128 m² with ten rooms that passed all three checks, and its 3D model was displayed. This one run shows that the parts work together; it is not a measurement of quality, which is the subject of Section 9. For the demonstration, the application on the laptop was also made reachable through a temporary public Gradio link, https://9e82a54ec0fb24a5f4.gradio.live (created on 10 December 2026). The link works only while the application runs on the laptop and expires within a week; a new link is created with python app.py --share."),
    ("p", "Two integration faults were found late. The fine-tune changes three source files (the U-Net, the trainer and the generator), and on Colab these were copied over the code bundle before each run; a test-split evaluation on 9 December 2026 stopped at once because the bundle still held an older generator. The fault is a version mismatch between the bundle on Google Drive and the local code, not a fault of the method, but it shows that the code of every Colab run should have been taken from one versioned source."),
]

SEC3["11.2"] = [
    ("p0", "Judged as an integrated system, the project meets its infrastructure aims and misses its quality aims. The pipeline runs end to end without a network connection, one plan takes about 20 seconds on the laptop (PR6, target 30 s), meshes of real floors are watertight (PR7), and the training budget was met (PR8). The generator, however, does not yet follow the request closely enough to be useful on a single draw. On the 493 validation floors the median area error is 36.1 % against a target of 10 % (PR2), the room count is exact for 3.9 % of the plans against a target of 40 % (PR1), and 33.5 % of the plans are valid against a target of 70 % (PR5)."),
    ("p", "The results also show where the value of the system lies. The area constraint is followed better than by a randomly chosen real floor (18.3 % against 11.4 % of plans within 10 %), so the conditioning works for the area. The room count does not, because the model splits rooms into small regions that the reader counts separately. Because the validator rejects most poor plans, drawing several candidates and keeping a valid one is a practical way to use the current model: with eight candidates, every one of the 16 requests of Section 9.2 had a valid plan. The generated plans are not copies of the training data (Section 10.1). The second conditioning route of stage 4 did not improve the room count at its step-2,000 checkpoint (Section 9.2), and the final weights and the test split remain to be evaluated. All quality numbers in this report are therefore validation estimates."),
]

SEC3["12"] = [
    ("p0", "This section lists what another student would need to repeat the work, and how each reported number can be traced to the run that produced it. The environment and the controls on randomness are described in Sections 6.1 and 6.9."),
]

SEC3["12.1"] = [
    table("tab_repro", "Reproducibility package.", [2400, 4400, 2838], ["Item", "Where", "Version or note"], [
        ["Dataset", "CubiCasa5K, Zenodo record 2613548 [#Zenodo]; official plan-level split", "Archive MD5 in Section 4.1; CC BY-NC-SA 4.0, so it is not redistributed"],
        ["Processed data", "Rebuilt by src/data/dataset.py on first use (masks, index.csv, skipped.csv, meta.json)", "Same split and rasterization as Section 4.5"],
        ["Source code", "https://github.com/youssefzuaiter/FloorPlan-Diffusion (structure in Section 6.8); for Colab, a tar bundle on Google Drive plus the three fine-tune files", "Published on GitHub on 10 Dec 2026; the bundle on Drive is older than the local code (Section 11.1)"],
        ["Environment", "requirements.txt (Python 3.12, pinned versions); Colab cells pin diffusers 0.41.0 and accelerate 1.15.0", "Colab PyTorch and CUDA versions not recorded"],
        ["Configuration", "config.json and model_config.json next to the weights of each run; {ref:tab_trainconf}", "Written by the trainer"],
        ["Random seeds", "Training seed 0; sampling seeds fixed in each script (Section 6.9)", "Evaluation: seed = batch index"],
        ["Model weights", "Google Drive floorplan-run/: baseline/final, finetune/final, finetune checkpoints 8,000–10,000, finetune_ckpt2000_evaluated; ONNX export outputs/baseline/onnx", "About 250 MB per weight file; FP16 export 124 MB"],
        ["Logs and scripts", "train_log.csv and train_resume.log per run; eval.log and eval_arrays.npz per evaluation; scripts/ (Section 8); Colab runbooks in docs/", "Every number of Sections 9 and 10 is printed by one of these scripts"],
        ["Tests", "tests/ (101 test functions), run with pytest", "Pass on the laptop"],
    ], fs=8, aligns=["l", "l", "l"], first_col_bold=True, keep=False),
    ("p", "The package is complete for the data, the configuration and the weights. Its weak point is the code history: the project folder was placed under version control only at the end, on GitHub (https://github.com/youssefzuaiter/FloorPlan-Diffusion), so the code that produced an earlier run is identified by date and by the bundle and the files copied in its Colab cell, not by a commit hash. The data set and the weights are not in the repository, because of the data license and the file sizes."),
]

SEC3["12.4"] = [
    ("p0", "Because the runs predate the repository, each result is traced through the date of the run, the script, and the output folder on Google Drive. {ref:tab_trace} maps the main results of this report to their sources."),
    table("tab_trace", "Traceability of the reported results.", [2700, 3700, 3238], ["Result", "Script and run", "Output"], [
        ["Sampler diagnosis and sweep, 16 floors (Sections 9.1–9.4)", "diagnose_sampling.py, diagnose_sampler_variants.py, sweep_sampler.py, best_of_n.py; Colab, 28–30 Oct 2026", "Logs collected in docs/sampler_diagnosis_2026-10-29.md; numbers in results_data.py"],
        ["Reference floors B0–B2", "real_baselines.py", "outputs/diagnose/real_baselines.json and real_baselines_493.json"],
        ["Leakage audit (Section 4.6)", "leakage_audit.py, 29 Nov 2026", "docs/leakage_audit_2026-11-29.md"],
        ["Baseline on 493 validation floors (Section 9.5)", "eval_checkpoint.py on baseline/final/model_ema.pt, 30 Nov 2026", "floorplan-run/eval_baseline_493/: eval.log, eval_arrays.npz, first8.png"],
        ["Memorization check (Section 10.1)", "Same run as the line above", "Same folder"],
        ["Fine-tune at step 2,000 (Section 9.2 (f))", "eval_checkpoint.py on finetune/checkpoint-2000; compare_paired.py", "floorplan-run/eval_finetune_493/: eval.log, eval_arrays.npz, weights.txt"],
        ["Fine-tune training to 10,000 steps", "train.py with --resume, 8–9 Dec 2026", "finetune/train_log.csv, train_resume.log, train_log_backup_crash.csv"],
        ["Application run with trained weights (Section 11.1)", "export_onnx.py and app.py on the laptop, 6 Dec 2026", "outputs/baseline/onnx/export_info.json; outputs/app_screenshot_80m2_4rooms.jpg"],
        ["Figures and tables of this report", "figs.py, figs2.py and build_docx.py in docs/ain4311_report_build", "Regenerated from results_data.py and the files above"],
    ], fs=8, aligns=["l", "l", "l"], first_col_bold=True, keep=False),
]

SEC3["13"] = [
    ("p0", "In summary, this project built a constraint-conditioned diffusion model that draws a floor plan from two numbers, the floor area and the number of rooms, and a pipeline around it that reads the plan, checks it and turns it into a 3D model on a laptop. A U-Net of 61.6 million parameters was trained for 50,000 steps on 5,092 floors of CubiCasa5K, with the constraints entering through cross-attention and classifier-free guidance. The first samples were full of speckle; the diagnosis showed that the weights were sound and that the sampler started from a timestep the network had not learned to handle, and a 100-step DDPM sampler removed the fault without retraining."),
    ("p", "The evaluation was designed before the results were known: targets fixed in October, a test split kept unused, results reported with intervals, and a decision rule written before each comparison. On all 493 validation floors the model follows the requested area better than a random real floor, but it misses the targets for the area error, the room count and validity, and it does not copy its training data. A second conditioning route, added by a fine-tune, was not adopted at its step-2,000 checkpoint. Two lessons stand out: a result on 16 floors was too optimistic and did not hold on 493, and an apparent failure of training was in fact a fault of the sampler."),
    ("p0", "In conclusion, the project delivers a working and reproducible system and an honest measurement of what its model can and cannot do. Diffusion learns realistic floor-plan structure from a few thousand plans and can be steered by the floor area, but a global room count given as one token is not enough to control how the model divides space into rooms. Within the present system the most useful mode is to draw several candidates and let the validator choose."),
    ("p", "The next steps follow from this. The finished fine-tune should be evaluated with the same rule, and the selected model then measured once on the 504 test floors, together with the realism measure (KID) and the controls with the model. To improve the room count itself, the model needs a signal that acts at the level of rooms, for example a loss term that penalizes fragmented regions or a conditioning that describes rooms rather than counting them."),
]

ABSTRACT = [
    "Early floor-plan design is slow to explore by hand. This project studies whether a generative model can draft a residential floor plan from two numbers, the total floor area and the number of rooms. A denoising diffusion model with a U-Net of 61.6 million parameters was trained on 5,092 floors of the CubiCasa5K data set, rasterized at 10 cm per pixel into three-channel masks of walls, rooms and openings; the two constraints enter through cross-attention with classifier-free guidance. Around the model, the system reads the generated mask into rooms and doors, checks it with three validity rules, and extrudes it into a 3D model, all running offline on a laptop in about 20 seconds per plan.",
    "Targets and the evaluation protocol were fixed before results were seen, and the test split was kept unused. On all 493 validation floors, 18.3 % of the generated plans are within 10 % of the requested area, against 11.4 % for a randomly chosen real floor, so the area constraint is followed; the room count is exact for only 3.9 % of the plans, because the model fragments rooms, and 33.5 % of the plans pass all validity checks. The targets for area error, room count and validity are therefore not met. A nearest-neighbour check found no copied training plans. A fine-tune that adds a second conditioning route was evaluated against a rule fixed in advance and was not adopted. The work shows that diffusion can learn realistic layouts steered by area, and that room-level control needs a stronger signal than a global count.",
]
KEYWORDS = "Key Words: diffusion models, floor-plan generation, conditional generation, classifier-free guidance, CubiCasa5K, design validation"

ACKNOWLEDGEMENTS = [
    "I would like to thank my course instructor for the guidance and honest feedback given throughout this project. The questions raised in our discussions pushed me to test my results more carefully instead of accepting the first numbers that looked good, and that habit shaped much of this report.",
    "Working alone on a project of this size was demanding, and I am grateful to my family and friends for their patience and encouragement during the many evenings spent waiting for training runs to finish.",
    "I also thank the authors of the CubiCasa5K data set for making their annotated floor plans publicly available, and Google for the free Colab GPUs on which every model in this project was trained.",
]

APPENDIX_A = [
    ("p0", "**Reproducing the pipeline.** The commands below rebuild the data, train the baseline, evaluate a checkpoint and run the application. Training and evaluation were run on a Colab T4 GPU through the notebooks and runbooks in docs/; the commands are the ones those cells run."),
    ("code", [
        "# environment (laptop)",
        "python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt",
        "python -m src.data.download_cubicasa          # archive from Zenodo, MD5 checked",
        "python -m pytest tests/                          # 101 tests",
        "",
        "# training (Colab T4); --resume continues from the newest checkpoint",
        "python -m src.models.train --output-dir $D/baseline --max-steps 50000 \\",
        "    --batch-size 16 --mixed-precision fp16 --gradient-checkpointing --resume",
        "",
        "# fine-tune with the second conditioning route (stage 4)",
        "python -m src.models.train --output-dir $D/finetune \\",
        "    --init-from $D/baseline/final/model_ema.pt --time-conditioning \\",
        "    --lr 5e-5 --lr-schedule cosine --warmup-steps 200 --new-lr-mult 20 \\",
        "    --max-steps 10000 --batch-size 16 --mixed-precision fp16 \\",
        "    --gradient-checkpointing --resume",
        "",
        "# evaluation on all validation floors, then the paired comparison",
        "python scripts/eval_checkpoint.py $D/baseline $D/baseline/final/model_ema.pt OUT_B",
        "python scripts/eval_checkpoint.py $D/finetune $D/finetune/checkpoint-2000 OUT_F",
        "python scripts/compare_paired.py OUT_B/eval_arrays.npz OUT_F/eval_arrays.npz",
        "# FT_EVAL_SPLIT=test FT_EVAL_N=504 selects the test split",
        "",
        "# application on the laptop",
        "python -m src.models.export_onnx                # FP16 ONNX in outputs/baseline/onnx",
        "python app.py                                    # Gradio at http://127.0.0.1:7860",
    ]),
]

APPENDIX_B = [
    ("p0", "**Pre-registered decision rule.** The function below, from scripts/compare_paired.py, applies the rule of Section 9.2 (f) to two evaluations made on the same floors with the same seeds. The full script also prints the exact McNemar test of {ref:tab_ft}."),
    ("code", [
        "def wilson(k, n, z=1.96):",
        "    p = k / n",
        "    d = 1 + z * z / n",
        "    c = (p + z * z / (2 * n)) / d",
        "    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d",
        "    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)",
        "",
        "# adopt only if the candidate's interval lies above the baseline's",
        "# for rooms exact or rooms within one, and its plans are not copies",
        "better = []",
        "for key in (\"rooms exact\", \"rooms within 1\"):",
        "    lo_c, hi_c = wilson(int(sc[key].sum()), n)",
        "    lo_b, hi_b = wilson(int(sb[key].sum()), n)",
        "    better.append(lo_c > hi_b)",
        "gen = float(np.median(cand[\"gen_nn\"]))",
        "real = float(np.median(cand[\"real_nn\"]))",
        "mem_ok = gen <= real + 0.05",
        "adopt = any(better) and mem_ok",
    ]),
]
