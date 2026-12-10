"""Figures for sections 5-10 (matplotlib, PNG). Run: python figs2.py <out_dir>

Data come from results_data.py; nothing is typed in twice.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import figs as F  # reuse box/arrow helpers; importing it does not draw anything
import results_data as R

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("figs")
OUT.mkdir(parents=True, exist_ok=True)
F.OUT = OUT

# categorical slots in fixed order (reference palette, light mode)
BLUE, ORANGE, AQUA, VIOLET, GREEN, RED = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#008300", "#e34948"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#dcdcd8"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 220,
})


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ------------------------------------------------------------------ Figure: method and experiment stages
def fig_method():
    DONE, PART, TODO = "#e4efd6", "#fff0c2", "#eeeeee"
    fig, ax = F.new_ax(6.5, 5.7)
    ax.text(0.05, 5.62, "A. Training (stage 1, done)", fontsize=8, fontweight="bold", va="top")
    ax.text(0.05, 4.30, "B. Sampling (stages 2 and 3, done)", fontsize=8, fontweight="bold", va="top")
    ax.text(0.05, 2.98, "C. Measurement and selection", fontsize=8, fontweight="bold", va="top")
    # lane A
    ya = 4.45
    a = [("CubiCasa5K masks\nand labels (A, N)\n5,092 train floors", TODO), ("Condition dropout\n10 % (null tokens)", DONE), ("U-Net, cross-attention\nat 32 x 32,\nnoise prediction", DONE), ("50,000 steps,\ncosine schedule", DONE), ("EMA weights\n(model_ema.pt)", DONE)]
    w, gap = 1.1, 0.22
    xs = [0.05 + i * (w + gap) for i in range(len(a))]
    for (t, c), x in zip(a, xs):
        F.box(ax, x, ya, w, 0.8, t, fc=c, fs=6.6)
    for i in range(len(a) - 1):
        F.arrow(ax, (xs[i] + w, ya + 0.4), (xs[i + 1], ya + 0.4))
    # lane B
    yb = 3.1
    b = [("Request (A, N)\nand seed", TODO), ("Sampler: DDPM, 100 steps,\nguidance 1, start at t = 999\n(chosen on validation)", DONE), ("Threshold at 0:\n3-channel mask", DONE)]
    xb, wb = [0.05, 1.45, 3.85], [1.1, 2.1, 1.25]
    for (t, c), x, ww in zip(b, xb, wb):
        F.box(ax, x, yb, ww, 0.8, t, fc=c, fs=6.6)
    F.arrow(ax, (xb[0] + wb[0], yb + 0.4), (xb[1], yb + 0.4))
    F.arrow(ax, (xb[1] + wb[1], yb + 0.4), (xb[2], yb + 0.4))
    F.arrow(ax, (xs[4] + 0.3, ya), (xb[1] + wb[1] - 0.3, yb + 0.8), "weights", off=(0.2, 0.02))
    F.box(ax, 5.3, yb, 1.15, 0.8, "Fine-tune (stage 4):\n2,000 of 10,000\nsteps, not evaluated", fc=PART, fs=6.0)
    F.arrow(ax, (xs[4] + 0.85, ya), (5.3 + 0.8, yb + 0.8), ls="--", color=MUTED)
    ax.text(6.18, ya - 0.28, "init from EMA", fontsize=5.8, color=MUTED, ha="right")
    # lane C
    yc = 1.65
    c = [("Reader: find_rooms,\narea A', rooms N'", DONE), ("Metrics against\nthe request", DONE), ("Validator,\n3 rules", DONE), ("Best of k\ncandidates\n(reported apart)", DONE), ("3D mesh and\napplication\n(untrained weights)", PART)]
    xc = [0.05 + i * 1.3 for i in range(len(c))]
    for (t, col), x in zip(c, xc):
        F.box(ax, x, yc, 1.2, 0.8, t, fc=col, fs=6.4)
    for i in range(len(c) - 1):
        F.arrow(ax, (xc[i] + 1.2, yc + 0.4), (xc[i + 1], yc + 0.4))
    F.arrow(ax, (xb[2] + wb[2] / 2, yb), (xc[0] + 1.0, yc + 0.8), "mask", off=(0.0, 0.0), rad=-0.06)
    # reference conditions and final evaluation
    F.box(ax, 0.05, 0.55, 3.1, 0.62, "Reference conditions on real floors (stage 5, done):\nrequested floor, random floor, nearest floor", fc=DONE, fs=6.4)
    F.box(ax, 3.3, 0.55, 3.15, 0.62, "Final evaluation (stage 6, not done): test split,\nKID, controls with the model, memorization check", fc=TODO, fs=6.4)
    for i, (c_, t) in enumerate([(DONE, "done"), (PART, "started, not finished"), (TODO, "input, or not done")]):
        ax.add_patch(plt.Rectangle((0.05 + i * 2.1, 0.08), 0.16, 0.14, fc=c_, ec=F.EDGE, lw=0.8))
        ax.text(0.27 + i * 2.1, 0.15, t, fontsize=6.4, va="center")
    save(fig, "fig_method.png")


# ------------------------------------------------------------------ Figure: weights diagnostic
def fig_eps():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.45), gridspec_kw={"width_ratios": [1.35, 1]})
    t = R.EPS_T
    a1.plot(t, R.EPS_EMA_TRAIN, "-o", color=BLUE, ms=3.5, lw=1.6, label="EMA, train floors")
    a1.plot(t, R.EPS_EMA_VAL, "--s", color=BLUE, ms=3.5, lw=1.2, mfc="white", label="EMA, validation floors")
    a1.plot(t, R.EPS_RAW_TRAIN, "-o", color=ORANGE, ms=3.5, lw=1.6, label="raw, train floors")
    a1.plot(t, R.EPS_RAW_VAL, "--s", color=ORANGE, ms=3.5, lw=1.2, mfc="white", label="raw, validation floors")
    a1.set_yscale("log")
    a1.set_xlabel("timestep t")
    a1.set_ylabel("noise-prediction error (MSE)")
    a1.set_yticks([2e-4, 5e-4, 1e-3, 2e-3, 5e-3], ["2e-4", "5e-4", "1e-3", "2e-3", "5e-3"])
    a1.minorticks_off()
    a1.set_title("(a) error at fixed timesteps, 32 floors per split", fontsize=8, loc="left")
    a1.legend(fontsize=6.5, loc="upper right")
    ts = [100, 300, 600, 999]
    ema = [R.RECON[k][0][1] for k in ts]
    raw = [R.RECON[k][1][1] for k in ts]
    x = np.arange(len(ts))
    a2.bar(x - 0.19, ema, 0.36, color=BLUE, label="EMA")
    a2.bar(x + 0.19, raw, 0.36, color=ORANGE, label="raw")
    for xi, v in zip(x, ema):
        a2.text(xi - 0.19, v + 0.8, f"{v + 1e-6:.1f}", ha="center", fontsize=6.3)
    for xi, v in zip(x, raw):
        a2.text(xi + 0.19, v + 0.8, f"{v + 1e-6:.1f}", ha="center", fontsize=6.3)
    a2.set_xticks(x, [f"t₀ = {k}" for k in ts])
    a2.set_ylabel("floor pixels that differ (%)")
    a2.set_ylim(0, 46)
    a2.set_title("(b) noise a real floor, then denoise", fontsize=8, loc="left")
    a2.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_eps.png")


# ------------------------------------------------------------------ Figure: speckle by sampler
def fig_speckle():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.5), gridspec_kw={"width_ratios": [1.15, 1]})
    chans = ["walls", "rooms", "doors and windows"]
    cols = [BLUE, ORANGE, VIOLET]
    names1 = ["real floors", "DDIM 50\nstart t = 980", "DDIM 50\nstart t = 999", "DDPM 1,000"]
    vals1 = [R.VARIANTS4[i][2] for i in range(4)]
    x = np.arange(4)
    for j, (c, col) in enumerate(zip(chans, cols)):
        a1.bar(x + (j - 1) * 0.26, [v[j] for v in vals1], 0.24, color=col, label=c)
    a1.set_xticks(x, names1, fontsize=6.6)
    a1.set_ylabel("isolated set pixels (%)")
    a1.set_title("(a) four plans, guidance 1", fontsize=8, loc="left")
    a1.legend(fontsize=6.3, loc="upper right")
    names2 = ["DDIM 50", "DDIM 250", "DDPM 100"]
    keys = ["DDIM 50, g 1", "DDIM 250, g 1", "DDPM 100, g 1"]
    vals2 = [R.SWEEP[k][4] for k in keys]
    x2 = np.arange(3)
    for j, col in enumerate(cols):
        a2.bar(x2 + (j - 1) * 0.26, [v[j] for v in vals2], 0.24, color=col)
    a2.set_xticks(x2, names2, fontsize=6.8)
    a2.set_title("(b) 16 validation floors, guidance 1", fontsize=8, loc="left")
    fig.tight_layout(w_pad=1.4)
    save(fig, "fig_speckle.png")


# ------------------------------------------------------------------ Figure: adherence scatter
def fig_adherence():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.9))
    asked, got = np.array(R.ASKED_AREA), np.array(R.GOT_AREA_G1)
    lim = 135
    xs = np.linspace(0, lim, 10)
    a1.fill_between(xs, 0.9 * xs, 1.1 * xs, color="#cfe0f5", lw=0, label="within 10 %")
    a1.plot(xs, xs, color=MUTED, lw=0.9, label="exact")
    a1.scatter(asked, got, s=22, color=BLUE, zorder=3, label="one draw per floor")
    a1.text(52, 4, "3 plans collapsed\n(under 20 % of the request)", fontsize=6.2, color=INK)
    a1.set_xlim(0, lim)
    a1.set_ylim(0, lim)
    a1.set_xlabel("requested area (m²)")
    a1.set_ylabel("read-back area (m²)")
    a1.set_title(f"(a) area, r = {R.CORR_AREA_G1:.2f}", fontsize=8, loc="left")
    a1.legend(fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    a1.set_aspect("equal")
    rng = np.random.default_rng(0)
    for r in R.BON_REQ:
        jit = rng.uniform(-0.18, 0.18, len(r[6]))
        a2.scatter(r[1] + jit, np.minimum(r[6], 66), s=7, color="#9db8dc", zorder=2, linewidths=0)
    a2.scatter(R.ASKED_ROOMS, np.minimum(R.GOT_ROOMS_G1, 66), s=22, color=BLUE, zorder=3, label="sweep draw")
    a2.scatter([], [], s=7, color="#9db8dc", label="8 candidates per request")
    a2.plot([0, 14], [0, 14], color=MUTED, lw=0.9, label="exact")
    a2.set_xlim(0, 14.5)
    a2.set_ylim(-1, 68)
    a2.set_xlabel("requested rooms")
    a2.set_ylabel("read-back rooms")
    a2.annotate("one candidate read\nback 243 rooms", (2.1, 66), (4.2, 60), fontsize=6.2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    a2.set_title(f"(b) rooms, r = {R.CORR_ROOMS_G1:.2f}", fontsize=8, loc="left")
    a2.legend(fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_adherence.png")


# ------------------------------------------------------------------ Figure: pass@k
def fig_passk():
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    k = R.BON_K
    spec = [("valid", "VALID", GREEN), ("area", "area within 10 %", BLUE), ("rooms +-1", "rooms within 1", ORANGE), ("all", "all three", VIOLET)]
    for key, label, col in spec:
        ax.plot(k, R.BON_PASS[key], "-o", color=col, lw=1.6, ms=3.5)
        ax.text(8.12, R.BON_PASS[key][-1] + (2.5 if key == "valid" else -1 if key == "area" else 0), label, fontsize=6.8, va="center", color=INK)
    ax.plot(k, R.BON_PASS["rooms ==" ], "--", color=MUTED, lw=1.0)
    ax.text(8.12, R.BON_PASS["rooms =="][-1] - 3, "rooms equal", fontsize=6.8, va="center", color=MUTED)
    ax.axhline(70, color=MUTED, lw=0.7, ls=":")
    ax.text(5.1, 72.5, "VALID target 70 % (single draw)", fontsize=6.2, color=MUTED)
    ax.set_xlim(0.8, 9.9)
    ax.set_ylim(-2, 104)
    ax.set_xticks(k)
    ax.set_xlabel("candidates drawn per request, k")
    ax.set_ylabel("requests with a match (%)")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_passk.png")


# ------------------------------------------------------------------ Figure: guidance sensitivity
def fig_guidance():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})
    asked = np.array(R.ASKED_AREA)
    xs = np.linspace(15, 125, 10)
    a1.plot(xs, xs, color=MUTED, lw=0.9)
    for g, got, col, mk in [(1, R.GOT_AREA_G1, BLUE, "o"), (2, R.GOT_AREA_G2, ORANGE, "s"), (3, R.GOT_AREA_G3, VIOLET, "^")]:
        a1.scatter(asked, np.maximum(got, 0.5), s=18, color=col, marker=mk, alpha=0.9, label=f"guidance {g}", linewidths=0)
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xlim(15, 140)
    a1.set_ylim(0.4, 260)
    a1.set_xticks([20, 40, 80, 120], ["20", "40", "80", "120"])
    a1.set_yticks([1, 10, 100], ["1", "10", "100"])
    a1.minorticks_off()
    a1.set_xlabel("requested area (m²)")
    a1.set_ylabel("read-back area (m²)")
    a1.set_title("(a) DDPM, 100 steps, 16 floors", fontsize=8, loc="left")
    a1.legend(fontsize=6.4, loc="lower right")
    gs = [1, 2, 3]
    err = [R.SWEEP[f"DDPM 100, g {g}"][0] for g in gs]
    val = [R.SWEEP[f"DDPM 100, g {g}"][5] for g in gs]
    x = np.arange(3)
    a2.bar(x - 0.19, err, 0.36, color=BLUE, label="median area error (%)")
    a2.bar(x + 0.19, val, 0.36, color=GREEN, label="VALID plans (%)")
    for xi, v in zip(x, err):
        a2.text(xi - 0.19, v + 1, f"{v:.1f}", ha="center", fontsize=6.4)
    for xi, v in zip(x, val):
        a2.text(xi + 0.19, v + 1, f"{v:.1f}", ha="center", fontsize=6.4)
    a2.set_xticks(x, [f"guidance {g}" for g in gs])
    a2.set_ylim(0, 64)
    a2.set_title("(b) summary measures", fontsize=8, loc="left")
    a2.legend(fontsize=6.3, loc="upper left")
    fig.tight_layout(w_pad=1.4)
    save(fig, "fig_guidance.png")


if __name__ == "__main__":
    fig_method()
    fig_eps()
    fig_speckle()
    fig_adherence()
    fig_passk()
    fig_guidance()
    print("wrote", sorted(p.name for p in OUT.glob("fig_*.png")))
