"""Figures for the report (matplotlib, PNG). Run: python figs.py <out_dir>"""

import csv
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from PIL import Image

import plan_data as P
import search_data as S

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("figs")
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path.home() / "floorplan-diffusion" / "data" / "processed" / "cubicasa5k"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "figure.dpi": 100, "savefig.dpi": 220})
BLUE, GREEN, ORANGE, GREY, RED = "#dde9f7", "#e4efd6", "#fbe5d0", "#eeeeee", "#c0392b"
EDGE = "#34495e"


def new_ax(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fc=BLUE, ec=EDGE, fs=7.5, bold=False, lw=1.0, style="round,pad=0.02,rounding_size=0.06"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(ax, p1, p2, label=None, color=EDGE, lw=1.1, fs=6.5, off=(0, 0.07), rad=0.0, ls="-", ha="center"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=9, lw=lw, color=color, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))
    if label:
        ax.text((p1[0] + p2[0]) / 2 + off[0], (p1[1] + p2[1]) / 2 + off[1], label, ha=ha, va="bottom", fontsize=fs, color="#222222")


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ Figure 1: interface diagram
def fig_architecture():
    fig, ax = new_ax(6.4, 4.0)
    ax.text(0.05, 3.95, "Offline: data preparation and training (Google Colab, T4 GPU)", fontsize=8, fontweight="bold", va="top")
    y = 2.9
    top = [("CubiCasa5K\nSVG plans", GREY), ("SVG parser +\nrasterizer\n(256x256x3)", GREEN), ("Dataset\n(masks, area,\nroom count)", GREEN),
           ("Trainer\nDDPM + EMA", GREEN), ("Checkpoints\n(Google Drive)", GREY)]
    w, gap, x0 = 1.0, 0.325, 0.05
    xs = [x0 + i * (w + gap) for i in range(len(top))]
    for (t, c), x in zip(top, xs):
        box(ax, x, y, w, 0.8, t, fc=c)
    for i in range(len(top) - 1):
        arrow(ax, (xs[i] + w, y + 0.4), (xs[i + 1], y + 0.4))
    box(ax, xs[4], 1.85, w, 0.62, "ONNX FP16\nexport", fc=ORANGE)
    arrow(ax, (xs[4] + w / 2, y), (xs[4] + w / 2, 1.85 + 0.62), "weights", off=(0.3, -0.03))

    ax.text(0.05, 1.95, "Online: interactive use (MacBook M2, no internet needed)", fontsize=8, fontweight="bold", va="top")
    y2 = 0.42
    bot = [("Designer\n(Gradio UI)", GREY), ("ONNX sampler\nencoder, U-Net,\nDDIM + CFG", BLUE), ("Mask decode\n(threshold)", BLUE),
           ("Topology\nrooms, adjacency,\naccess graph", BLUE), ("Validator\n3 checks", BLUE), ("3D mesh\n(.obj)", BLUE)]
    w2, gap2 = 0.9, 0.18
    xb = [0.05 + i * (w2 + gap2) for i in range(len(bot))]
    for (t, c), x in zip(bot, xb):
        box(ax, x, y2, w2, 0.85, t, fc=c, fs=6.6)
    labels = ["area, rooms", "3x256x256\nmask", "binary\nmasks", "rooms,\ngraphs", "valid plan"]
    for i in range(len(bot) - 1):
        arrow(ax, (xb[i] + w2, y2 + 0.42), (xb[i + 1], y2 + 0.42))
        ax.text(xb[i] + w2 + gap2 / 2, y2 + 0.9, labels[i], ha="center", va="bottom", fontsize=5.6, linespacing=1.05)
    # export feeds the sampler
    cx = xb[1] + w2 / 2
    ax.plot([xs[4] + w / 2, xs[4] + w / 2, cx], [1.85, 1.58, 1.58], color=EDGE, lw=1.1)
    arrow(ax, (cx, 1.58), (cx, y2 + 0.85 + 0.0))
    ax.text(3.2, 1.6, "model file (ONNX FP16)", fontsize=6.3, va="bottom")
    # results back to the designer
    ax.plot([xb[5] + w2 / 2, xb[5] + w2 / 2, xb[0] + w2 / 2], [y2, 0.2, 0.2], color=EDGE, lw=1.1)
    arrow(ax, (xb[0] + w2 / 2, 0.2), (xb[0] + w2 / 2, y2))
    ax.text(3.2, 0.02, "2D plan, verdict and 3D view back to the designer", fontsize=6.3, ha="center", va="bottom")
    save(fig, "fig_architecture.png")


# ------------------------------------------------------------------ Figure 2: process chart
def diamond(ax, cx, cy, w, h, text, fs=7):
    ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)], closed=True, fc=ORANGE, ec=EDGE, lw=1.0))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs)


def fig_process():
    fig, ax = new_ax(6.4, 3.3)
    bw, bh = 1.2, 0.66
    r1y, r2y = 2.4, 1.05
    xs = [0.3, 1.8, 3.3, 4.8]
    row1 = ["Enter area (m2)\nand room count", "Draw random noise\n(seed)", "50 DDIM steps with\nguidance (scale 7.5)", "Threshold at 0:\n3 binary channels"]
    for x, t in zip(xs, row1):
        box(ax, x, r1y, bw, bh, t, fs=6.8)
    for i in range(3):
        arrow(ax, (xs[i] + bw, r1y + bh / 2), (xs[i + 1], r1y + bh / 2))
    row2 = [("Designer reviews plan,\nverdict and 3D view", GREEN), ("Extrude 3D mesh\n(2.8 m walls)", GREEN), ("Validator returns\nVALID or violations", BLUE),
            ("Extract rooms,\nadjacency and\naccess graph", BLUE)]
    for x, (t, c) in zip(xs, row2):
        box(ax, x, r2y, bw, bh, t, fs=6.8, fc=c)
    arrow(ax, (xs[3] + bw / 2, r1y), (xs[3] + bw / 2, r2y + bh))
    for i in (3, 2, 1):
        arrow(ax, (xs[i], r2y + bh / 2), (xs[i - 1] + bw, r2y + bh / 2))
    # the designer keeps the plan or asks for another one
    arrow(ax, (xs[0] + bw / 2, r2y), (xs[0] + bw / 2, 0.62), "satisfied", off=(0.08, 0.0), ha="left")
    box(ax, xs[0], 0.12, bw, 0.5, "Plan kept as a\nconcept", fs=6.6, fc=GREY)
    ax.plot([xs[0], 0.12, 0.12], [r2y + bh / 2, r2y + bh / 2, r1y + bh / 2], color=EDGE, lw=1.1)
    arrow(ax, (0.12, r1y + bh / 2), (xs[0], r1y + bh / 2))
    ax.text(0.18, 1.95, "not satisfied or\nnot VALID: new seed\nor new constraints", fontsize=5.8, va="center", ha="left", color="#333333")
    save(fig, "fig_process.png")


# ------------------------------------------------------------------ Figure 3: WBS
WBS = [
    ("1", "Project definition and planning", ["1.1 Topic selection, requirements", "1.2 Literature search and review", "1.3 Work plan and risk assessment"]),
    ("2", "Data pipeline", ["2.1 Download and verify CubiCasa5K", "2.2 SVG parser", "2.3 Rasterizer (256x256x3 masks)", "2.4 Dataset class and augmentation", "2.5 Data verification"]),
    ("3", "Generative model", ["3.1 Constraint encoder", "3.2 U-Net with bottleneck cross-attention", "3.3 Training loop (EMA, CFG dropout, checkpoints)", "3.4 Training on Colab (50,000 steps)", "3.5 CFG + DDIM sampler"]),
    ("4", "Analysis, validation and 3D", ["4.1 Room and graph extraction", "4.2 Design validator", "4.3 3D mesh generator"]),
    ("5", "Deployment and interface", ["5.1 ONNX FP16 export", "5.2 ONNX inference loop", "5.3 Gradio application"]),
    ("6", "Evaluation and reporting", ["6.1 KID/FID and constraint adherence", "6.2 Guidance sweep, memorization check", "6.3 Robustness tests", "6.4 Final report and presentation"]),
]


def fig_wbs():
    n_leaf = sum(len(w[2]) for w in WBS)
    row = 0.235
    gap = 0.12
    H = n_leaf * row + (len(WBS) - 1) * gap + 0.3
    fig, ax = new_ax(6.4, H)
    y = H - 0.15
    centers = []
    for num, name, leaves in WBS:
        ys = []
        for leaf in leaves:
            y -= row
            box(ax, 3.85, y + 0.015, 2.5, row - 0.04, leaf, fc="white", fs=6.8, style="square,pad=0")
            ys.append(y + row / 2)
        cy = (ys[0] + ys[-1]) / 2
        box(ax, 1.2, cy - 0.17, 2.3, 0.34, f"{num}  {name}", fc=BLUE, fs=6.8, bold=True)
        for yy in ys:
            ax.plot([3.5, 3.85], [cy, yy], color=EDGE, lw=0.8)
        centers.append(cy)
        y -= gap
    ymid = (centers[0] + centers[-1]) / 2
    box(ax, 0.03, ymid - 0.4, 0.95, 0.8, "Constraint-\nconditioned\nfloor plan\nassistant", fc=ORANGE, fs=7, bold=True)
    for cy in centers:
        ax.plot([0.98, 1.2], [ymid, cy], color=EDGE, lw=0.8)
    save(fig, "fig_wbs.png")


# ------------------------------------------------------------------ Figure 4: project network
def fig_network():
    c = P.CPM
    ids = P.IDS
    W, Hh = 6.4, 4.4
    fig, ax = new_ax(W, Hh)
    bw, bh = 0.62, 0.78
    custom = {"A": (0, 3.0), "B": (0, 1.6), "C": (1, 1.6), "E": (1, 3.0), "D": (2, 1.6), "F": (2, 3.0), "G": (3, 1.6), "H": (3, 0.3),
              "I": (4, 3.0), "J": (4, 1.6), "K": (4, 0.3), "L": (5, 1.6), "M": (6, 1.6), "N": (7, 1.6)}
    ncol = 8
    colx = lambda l: 0.05 + l * ((W - 0.1 - bw) / (ncol - 1))
    pos = {aid: (colx(custom[aid][0]), custom[aid][1]) for aid in ids}
    for aid in ids:
        x, yy = pos[aid]
        crit = aid in c["critical"]
        ec = RED if crit else EDGE
        ax.add_patch(FancyBboxPatch((x, yy), bw, bh, boxstyle="square,pad=0", fc="#fdecea" if crit else "white", ec=ec, lw=1.6 if crit else 1.0))
        ax.plot([x, x + bw], [yy + bh * 0.68, yy + bh * 0.68], color=ec, lw=0.7)
        ax.plot([x, x + bw], [yy + bh * 0.32, yy + bh * 0.32], color=ec, lw=0.7)
        ax.text(x + bw * 0.08, yy + bh * 0.84, f"{c['es'][aid]}", ha="left", va="center", fontsize=6.5)
        ax.text(x + bw * 0.92, yy + bh * 0.84, f"{c['ef'][aid]}", ha="right", va="center", fontsize=6.5)
        ax.text(x + bw / 2, yy + bh * 0.84, f"{P.INFO[aid][3]} w", ha="center", va="center", fontsize=5.8, color="#555555")
        ax.text(x + bw / 2, yy + bh * 0.5, aid, ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(x + bw * 0.08, yy + bh * 0.16, f"{c['ls'][aid]}", ha="left", va="center", fontsize=6.5)
        ax.text(x + bw * 0.92, yy + bh * 0.16, f"{c['lf'][aid]}", ha="right", va="center", fontsize=6.5)
        ax.text(x + bw / 2, yy + bh * 0.16, f"slack {c['slack'][aid]}", ha="center", va="center", fontsize=5.3, color="#555555")
    for aid in ids:
        for p in P.INFO[aid][4]:
            (x1, y1), (x2, y2) = pos[p], pos[aid]
            crit = p in c["critical"] and aid in c["critical"]
            ax.add_patch(FancyArrowPatch((x1 + bw, y1 + bh / 2), (x2, y2 + bh / 2), arrowstyle="-|>", mutation_scale=7, lw=1.4 if crit else 0.8,
                                         color=RED if crit else "#7f8c8d", shrinkA=0, shrinkB=0))
    ax.text(0.05, Hh - 0.08, "Corner values are weeks: earliest start (top left), earliest finish (top right), latest start (bottom left),\n"
            "latest finish (bottom right). Red boxes and arrows form the critical path (slack 0).", fontsize=6.6, va="top")
    save(fig, "fig_network.png")


# ------------------------------------------------------------------ Figure 5: model architecture
def fig_model():
    fig, ax = new_ax(6.4, 3.35)
    # constraint encoder
    ax.text(0.05, 3.28, "Constraint encoder", fontsize=8, fontweight="bold", va="top")
    box(ax, 0.05, 2.35, 1.0, 0.5, "area (m2)\nlog-normalized", fc=GREY, fs=6.5)
    box(ax, 1.25, 2.35, 1.1, 0.5, "Fourier features\n+ MLP", fc=GREEN, fs=6.5)
    box(ax, 0.05, 1.7, 1.0, 0.5, "room count\n(integer)", fc=GREY, fs=6.5)
    box(ax, 1.25, 1.7, 1.1, 0.5, "learned\nembedding", fc=GREEN, fs=6.5)
    arrow(ax, (1.05, 2.6), (1.25, 2.6))
    arrow(ax, (1.05, 1.95), (1.25, 1.95))
    box(ax, 2.6, 1.95, 1.0, 0.65, "2 tokens x 512\n(or learned null\ntokens, p = 0.1)", fc=ORANGE, fs=6.3)
    arrow(ax, (2.35, 2.6), (2.6, 2.4))
    arrow(ax, (2.35, 1.95), (2.6, 2.15))
    # U-Net
    ax.text(0.05, 1.5, "U-Net (61.6 M parameters)", fontsize=8, fontweight="bold", va="top")
    y, h = 0.38, 0.66
    spec = [("noisy mask\nx_t\n3x256x256", 0.66, GREY), ("Down 1\n64 ch\n256 px", 0.62, BLUE), ("Down 2\n128 ch\n128 px", 0.62, BLUE),
            ("Down 3\n256 ch\n64 px", 0.62, BLUE), ("Down 4\n512 ch\n32 px", 0.62, BLUE),
            ("Mid block\n32 px\nResNet,\ncross-attn,\nResNet", 0.9, ORANGE), ("Up blocks\n512 to 64 ch\n32 to 256 px", 0.78, BLUE),
            ("noise\nestimate\n3x256x256", 0.66, GREY)]
    x = 0.03
    xs = []
    for i, (t, wd, c) in enumerate(spec):
        box(ax, x, y, wd, h, t, fc=c, fs=5.5)
        xs.append((x, wd))
        if i:
            arrow(ax, (xs[i - 1][0] + xs[i - 1][1], y + h / 2), (x, y + h / 2))
        x += wd + 0.12
    mid_cx = xs[5][0] + xs[5][1] / 2
    up_cx = xs[6][0] + xs[6][1] / 2
    for i in (1, 2, 3, 4):
        cx_i = xs[i][0] + xs[i][1] / 2
        ax.add_patch(FancyArrowPatch((cx_i, y + h), (up_cx, y + h), arrowstyle="-", lw=0.6, color="#7f8c8d",
                                     connectionstyle=f"arc3,rad=-{0.265 - 0.045 * i}", linestyle=":"))
    ax.text(0.05, 0.12, "dotted lines: skip connections from each encoder level to the decoder", fontsize=5.8, va="center", color="#555555")
    # constraint tokens enter the mid block as keys / values
    ax.plot([3.1, 3.1, mid_cx], [1.95, 1.56, 1.56], color=EDGE, lw=1.1)
    arrow(ax, (mid_cx, 1.56), (mid_cx, y + h))
    ax.text(3.2, 1.58, "keys / values", fontsize=6, va="bottom")
    box(ax, 5.35, 1.95, 1.0, 0.65, "timestep t\nsinusoidal\nembedding", fc=GREY, fs=6.2)
    ax.text(5.85, 1.88, "added in every\nResNet block", fontsize=5.6, ha="center", va="top")
    save(fig, "fig_model.png")


# ------------------------------------------------------------------ Figure 6: analysis pipeline
def fig_analysis():
    fig, ax = new_ax(6.4, 2.75)
    box(ax, 0.05, 1.45, 1.05, 0.9, "3-channel mask\nwalls, rooms,\ndoors/windows", fc=GREY, fs=6.6)
    box(ax, 1.4, 1.45, 1.35, 0.9, "find_rooms\nroom channel minus walls\n4-connected regions\narea, centroid, contour", fc=BLUE, fs=6.1)
    box(ax, 3.05, 1.45, 1.55, 0.9, "connectivity graph\nadjacency: shared wall >= 0.5 m\naccess: door/window or\nopen boundary", fc=BLUE, fs=6.1)
    box(ax, 4.9, 1.45, 1.45, 0.9, "mesh generator\nwalls minus openings,\nrectangles extruded\n2.8 m, lintels at 2.1 m", fc=GREEN, fs=6.1)
    for a, b in [(1.1, 1.4), (2.75, 3.05), (4.6, 4.9)]:
        arrow(ax, (a, 1.9), (b, 1.9))
    arrow(ax, (2.075, 1.45), (2.075, 1.12))
    arrow(ax, (3.825, 1.45), (3.825, 1.12))
    arrow(ax, (5.6, 1.45), (5.6, 1.12))
    ax.text(5.68, 1.2, "watertight .obj", fontsize=6.3, va="center", ha="left")
    ax.add_patch(Polygon([(0.05, 0.1), (4.55, 0.1), (4.55, 1.12), (0.05, 1.12)], closed=True, fc="white", ec=EDGE, lw=1.0))
    ax.text(0.12, 1.06, "DesignValidator", fontsize=7, fontweight="bold", va="top")
    checks = [("1 Topology", "every room reachable from the\nlargest room (BFS on adjacency)"),
              ("2 Code compliance", "at least 1 room of >= 8 m2\n(per plan, not per room)"),
              ("3 Structural span", "no room pixel with clear span\n> 10 m between parallel walls")]
    for i, (h, t) in enumerate(checks):
        x = 0.12 + i * 1.5
        box(ax, x, 0.17, 1.42, 0.68, "", fc=BLUE, lw=0.8)
        ax.text(x + 0.71, 0.77, h, ha="center", va="top", fontsize=6.3, fontweight="bold")
        ax.text(x + 0.71, 0.55, t, ha="center", va="top", fontsize=5.4, linespacing=1.1)
    box(ax, 4.9, 0.3, 1.45, 0.3, "VALID or violations", fc=ORANGE, fs=6.3, bold=True)
    arrow(ax, (4.55, 0.45), (4.9, 0.45))
    save(fig, "fig_analysis.png")


# ------------------------------------------------------------------ Figure 7: real data samples
def load_rows():
    return list(csv.DictReader(open(DATA / "index.csv")))


def composite(mask):
    walls, rooms, doors = (mask[..., i] > 0 for i in range(3))
    img = np.ones(mask.shape[:2] + (3,), dtype=np.float32)
    img[rooms] = np.array([0.62, 0.80, 0.62])
    img[walls] = np.array([0.35, 0.35, 0.35])
    img[doors] = np.array([0.95, 0.55, 0.15])
    return img


def crop_box(mask, pad=6):
    occupied = mask.max(axis=2) > 0
    ys, xs = np.where(occupied)
    return max(ys.min() - pad, 0), min(ys.max() + pad, mask.shape[0]), max(xs.min() - pad, 0), min(xs.max() + pad, mask.shape[1])


def fig_samples():
    rows = [r for r in load_rows() if r["split"] == "train"]
    rnd = random.Random(11)
    picks = []
    wanted = [(35, 55), (60, 80), (85, 110), (120, 170)]  # area bands in m2 for variety
    for lo, hi in wanted:
        cand = [r for r in rows if lo <= float(r["area_m2"]) <= hi and 4 <= int(r["room_count"]) <= 12]
        picks.append(rnd.choice(cand))
    fig, axes = plt.subplots(2, 4, figsize=(6.4, 3.45))
    for ax, r in zip(axes[0], picks):
        m = np.array(Image.open(DATA / r["mask"]).convert("RGB"))
        y0, y1, x0, x1 = crop_box(m)
        ax.imshow(composite(m)[y0:y1, x0:x1])
        ax.set_title(f"{float(r['area_m2']):.0f} m2, {r['room_count']} rooms", fontsize=7)
        ax.axis("off")
    r = picks[1]
    m = np.array(Image.open(DATA / r["mask"]).convert("RGB"))
    y0, y1, x0, x1 = crop_box(m)
    for ax, i, name in zip(axes[1][:3], range(3), ["channel 0: walls", "channel 1: rooms", "channel 2: doors/windows"]):
        ax.imshow(255 - m[y0:y1, x0:x1, i], cmap="gray", vmin=0, vmax=255)
        ax.set_title(name, fontsize=6.6)
        ax.axis("off")
    ax = axes[1][3]
    ax.axis("off")
    for k, (c, t) in enumerate([((0.62, 0.80, 0.62), "room"), ((0.35, 0.35, 0.35), "wall"), ((0.95, 0.55, 0.15), "door / window")]):
        ax.add_patch(plt.Rectangle((0.05, 0.72 - 0.25 * k), 0.14, 0.16, color=c, transform=ax.transAxes))
        ax.text(0.26, 0.8 - 0.25 * k, t, fontsize=7, va="center", transform=ax.transAxes)
    fig.tight_layout(pad=0.9)
    save(fig, "fig_samples.png")
    return picks


# ------------------------------------------------------------------ Figure 8: label distributions
def fig_distributions():
    rows = [r for r in load_rows() if r["split"] == "train"]
    area = np.array([float(r["area_m2"]) for r in rows])
    rooms = np.array([int(r["room_count"]) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.35))
    ax = axes[0]
    ax.hist(area, bins=np.arange(0, 281, 10), color="#7fa8d6", ec="white", lw=0.4)
    ax.axvline(np.median(area), color=RED, lw=1)
    ax.text(np.median(area) + 3, ax.get_ylim()[1] * 0.92, f"median {np.median(area):.0f} m2", color=RED, fontsize=7)
    ax.set_xlabel("floor area (m2)")
    ax.set_ylabel("floors")
    ax = axes[1]
    ax.bar(np.arange(1, 30), [(rooms == k).sum() for k in range(1, 30)], color="#8fc08f", ec="white", lw=0.4)
    ax.axvline(np.median(rooms), color=RED, lw=1)
    ax.text(np.median(rooms) + 0.6, ax.get_ylim()[1] * 0.92, f"median {np.median(rooms):.0f} rooms", color=RED, fontsize=7)
    ax.set_xlabel("room count")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=7)
    fig.tight_layout(pad=0.6)
    save(fig, "fig_distributions.png")


# ------------------------------------------------------------------ Figure 9: PRISMA-style flow
def fig_prisma():
    import textwrap
    s = S.SUMMARY
    fig, ax = new_ax(6.4, 3.4)
    box(ax, 0.1, 2.65, 2.6, 0.62, f"Identified: {s['identified']} search results\n({s['queries']} queries, 22 Oct 2026)", fc=BLUE, fs=7.2)
    box(ax, 3.1, 2.65, 3.2, 0.62, f"Duplicates removed: {s['duplicates']}", fc=GREY, fs=7.2)
    arrow(ax, (2.7, 2.96), (3.1, 2.96))
    box(ax, 0.1, 1.45, 2.6, 0.62, f"Screened (title and abstract): {s['screened']}", fc=BLUE, fs=7.2)
    arrow(ax, (1.4, 2.65), (1.4, 2.07))
    lines = []
    for lab, n in s["excluded_by_reason"]:
        wrapped = textwrap.wrap(lab, 50)
        lines.append(f"{n:>2}  {wrapped[0]}")
        lines += ["      " + w for w in wrapped[1:]]
    ax.add_patch(FancyBboxPatch((3.1, 0.2), 3.2, 2.2, boxstyle="round,pad=0.02,rounding_size=0.06", fc=GREY, ec=EDGE, lw=1.0))
    ax.text(3.2, 2.3, f"Excluded: {s['excluded']}", fontsize=7.4, fontweight="bold", va="top")
    ax.text(3.2, 2.02, "\n".join(lines), fontsize=5.9, va="top", ha="left", linespacing=1.3, family="DejaVu Sans")
    arrow(ax, (2.7, 1.76), (3.1, 1.76))
    box(ax, 0.1, 0.25, 2.6, 0.62, f"Retained for detailed analysis: {s['retained']}", fc=GREEN, fs=7.2, bold=True)
    arrow(ax, (1.4, 1.45), (1.4, 0.87))
    save(fig, "fig_prisma.png")


if __name__ == "__main__":
    fig_architecture()
    fig_process()
    fig_wbs()
    fig_network()
    fig_model()
    fig_analysis()
    picks = fig_samples()
    fig_distributions()
    fig_prisma()
    print("figures written to", OUT)
    print("sample picks:", [(p["plan"], p["floor"], p["area_m2"], p["room_count"]) for p in picks])
