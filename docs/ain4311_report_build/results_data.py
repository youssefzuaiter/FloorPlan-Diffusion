"""Measured results behind Sections 7-10, copied from the experiment logs (28-30 Oct 2026) and the statistics derived from them.

Every number printed in the report text comes from here. Sources: scripts/diagnose_sampling.py (eps-MSE and
reconstruction), scripts/diagnose_sampler_variants.py (four-plan sampler comparison), scripts/sweep_sampler.py
(16-floor sweep) and scripts/best_of_n.py (8 candidates per request); outputs are summarized in
docs/sampler_diagnosis_2026-10-29.md.
"""

import math
import random

# ----------------------------------------------------------------------------------------------- 9.2: noise-prediction error
EPS_T = [10, 50, 100, 250, 500, 750, 950]
EPS_EMA_TRAIN = [0.00181, 0.00037, 0.00021, 0.00014, 0.00025, 0.00048, 0.00031]
EPS_EMA_VAL = [0.00193, 0.00040, 0.00023, 0.00015, 0.00028, 0.00044, 0.00030]
EPS_RAW_TRAIN = [0.00465, 0.00104, 0.00054, 0.00027, 0.00033, 0.00056, 0.00035]
EPS_RAW_VAL = [0.00462, 0.00103, 0.00054, 0.00028, 0.00036, 0.00051, 0.00033]

# reconstruction of 4 real validation floors from noise level t0 (EMA / raw): background error %, floor-pixel error %
RECON = {100: ((0.00, 0.00), (0.00, 0.00)), 300: ((0.00, 0.00), (0.00, 0.00)), 600: ((0.00, 0.40), (0.00, 0.44)), 999: ((2.54, 37.42), (2.70, 39.55))}
RECON_REAL_ROOMS = [8, 3, 8, 8]
RECON_ROOMS_999 = {"EMA": [8, 6, 12, 5], "raw": [8, 6, 15, 7]}

# ----------------------------------------------------------------------------------------------- 9.1 / 9.4: first four plans
ASKED4_AREA = [50, 50, 110, 110]
ASKED4_ROOMS = [5, 10, 5, 10]
FIRST_SAMPLES = {"area": [29, 4, 27, 26], "rooms": [33, 8, 33, 60]}  # DDIM 50 steps, leading spacing, guidance 7.5
GUIDANCE4 = {  # DDIM 50 leading, guidance g: measured area, rooms (first four plans)
    0.0: ([84, 56, 49, 34], [18, 12, 43, 62]), 1.0: ([46, 16, 113, 63], [20, 18, 29, 60]),
    2.0: ([32, 17, 83, 31], [27, 22, 25, 63]), 4.0: ([31, 7, 25, 29], [28, 12, 35, 62]),
}
VARIANTS4 = [  # name, set % (walls, rooms, doors), isolated % (walls, rooms, doors), area, rooms
    ("Real validation floors", (2.5, 8.1, 0.7), (0.0, 0.0, 0.0), [36, 40, 78, 73], [8, 3, 8, 8]),
    ("DDIM 50 steps, start t = 980 (leading)", (15.2, 12.8, 22.3), (27.6, 14.8, 34.7), [46, 16, 113, 63], [20, 18, 29, 60]),
    ("DDIM 50 steps, start t = 999 (trailing)", (20.3, 12.7, 16.9), (1.4, 0.2, 20.8), [52, 34, 146, 34], [6, 8, 29, 115]),
    ("DDPM 1,000 steps", (19.6, 12.4, 3.1), (0.7, 0.0, 4.7), [54, 1, 114, 105], [7, 6, 11, 10]),
]

# ----------------------------------------------------------------------------------------------- 9.2: sweep on 16 validation floors
# key: (area err %, rooms exact %, rooms +-1 %, collapsed /16, isolated % walls/rooms/doors, VALID %, corr area, corr rooms, seconds for 16 plans)
SWEEP = {
    "real": (0.8, 81.2, 100.0, 0, (0.0, 0.0, 0.0), 100.0, 1.00, 0.99, None),
    "DDIM 50, g 1": (35.8, 6.2, 25.0, 2, (8.0, 5.3, 20.3), 12.5, None, None, None),
    "DDIM 50, g 2": (36.5, 0.0, 12.5, 2, (8.2, 6.0, 21.3), 37.5, None, None, None),
    "DDIM 50, g 3": (33.8, 12.5, 12.5, 2, (8.4, 6.3, 21.3), 37.5, None, None, None),
    "DDIM 50, g 5": (43.7, 6.2, 18.8, 2, (8.4, 5.0, 20.9), 25.0, None, None, None),
    "DDIM 250, g 1": (29.1, 18.8, 18.8, 2, (12.7, 9.4, 28.5), 18.8, None, None, 405),
    "DDPM 100, g 1": (22.8, 0.0, 6.2, 3, (0.3, 0.0, 2.9), 50.0, 0.88, 0.31, 165),
    "DDPM 100, g 2": (27.3, 6.2, 6.2, 3, (0.2, 0.1, 2.7), 50.0, 0.91, 0.43, 327),
    "DDPM 100, g 3": (37.2, 6.2, 6.2, 3, (0.2, 0.1, 2.5), 37.5, 0.92, 0.48, 327),
}

# per-plan values for DDPM 100 steps, guidance 1 (16 validation floors; each floor's own area and room count is the request)
ASKED_AREA = [36, 82, 102, 45, 110, 40, 20, 118, 70, 101, 79, 103, 50, 28, 95, 72]
ASKED_ROOMS = [8, 7, 10, 7, 12, 3, 2, 13, 10, 10, 8, 8, 5, 3, 11, 8]
GOT_AREA_G1 = [51, 54, 99, 7, 96, 0, 1, 127, 76, 119, 54, 74, 46, 36, 107, 67]
GOT_ROOMS_G1 = [5, 10, 14, 24, 14, 0, 5, 14, 17, 18, 54, 16, 8, 8, 15, 6]
GOT_AREA_G2 = [27, 68, 179, 1, 123, 0, 1, 166, 65, 150, 53, 103, 47, 30, 121, 67]
GOT_AREA_G3 = [26, 82, 196, 0, 157, 0, 1, 184, 59, 155, 54, 112, 37, 30, 135, 67]

# ----------------------------------------------------------------------------------------------- 9.2: best of 8 candidates
BON_K = list(range(1, 9))
BON_PER_PLAN = {"area": [31, 25, 29, 25, 25, 26, 24, 23], "rooms ==": [0, 0, 2, 5, 4, 3, 4, 5], "rooms +-1": [6, 6, 8, 11, 10, 8, 11, 11],
                "valid": [50, 41, 46, 47, 46, 45, 43, 40], "all": [0, 0, 2, 3, 2, 2, 4, 4]}
BON_PASS = {"area": [31, 38, 62, 69, 88, 88, 88, 94], "rooms ==": [0, 0, 6, 19, 19, 19, 25, 38], "rooms +-1": [6, 12, 19, 31, 31, 31, 50, 56],
            "valid": [50, 69, 81, 88, 94, 100, 100, 100], "all": [0, 0, 6, 12, 12, 12, 19, 25]}
# per request: (asked area, asked rooms, all x/8, area y/8, rooms+-1 z/8, best area error %, got rooms over the 8 candidates)
BON_REQ = [
    (36, 8, 0, 1, 1, 4, [0, 0, 5, 9, 17, 26, 40, 47]), (82, 7, 0, 1, 2, 7, [8, 8, 10, 13, 46, 52, 52, 52]),
    (102, 10, 0, 3, 0, 1, [13, 13, 14, 17, 23, 30, 48, 50]), (45, 7, 0, 1, 0, 5, [2, 11, 15, 20, 20, 24, 28, 42]),
    (110, 12, 0, 1, 0, 7, [14, 14, 24, 36, 41, 44, 51, 60]), (40, 3, 1, 2, 1, 2, [0, 3, 5, 7, 11, 12, 13, 27]),
    (20, 2, 0, 0, 0, 20, [4, 4, 5, 18, 22, 26, 29, 243]), (118, 13, 1, 5, 3, 3, [13, 14, 14, 16, 18, 19, 19, 21]),
    (70, 10, 0, 3, 0, 1, [0, 1, 17, 18, 22, 25, 33, 56]), (101, 10, 0, 2, 1, 5, [10, 12, 15, 18, 21, 29, 31, 47]),
    (79, 8, 1, 2, 1, 4, [0, 0, 8, 14, 30, 37, 48, 54]), (103, 8, 0, 2, 0, 7, [15, 16, 16, 29, 38, 43, 50, 70]),
    (50, 5, 0, 1, 0, 7, [8, 8, 16, 30, 35, 59, 61, 71]), (28, 3, 0, 1, 2, 7, [0, 3, 4, 7, 8, 18, 27, 66]),
    (95, 11, 2, 3, 2, 3, [11, 11, 13, 15, 19, 51, 58, 65]), (72, 8, 0, 2, 1, 2, [6, 9, 10, 13, 37, 47, 49, 62]),
]
N_REQ, N_CAND = 16, 8


# ----------------------------------------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    """95 % Wilson score interval for a proportion, in percent."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0, c - h), 100 * min(1, c + h)


def fisher_ci(r, n, z=1.96):
    zr = math.atanh(r)
    se = 1 / math.sqrt(n - 3)
    return math.tanh(zr - z * se), math.tanh(zr + z * se)


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sxy / (sx * sy)


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def rel_errors(asked, got):
    return [100 * abs(g - a) / a for a, g in zip(asked, got)]


def bootstrap_median_ci(values, n_boot=10000, seed=0):
    rng = random.Random(seed)
    meds = sorted(median([rng.choice(values) for _ in values]) for _ in range(n_boot))
    return meds[int(0.025 * n_boot)], meds[int(0.975 * n_boot)]


ERR_G1 = rel_errors(ASKED_AREA, GOT_AREA_G1)
MEDIAN_ERR_G1 = median(ERR_G1)
MEDIAN_ERR_G1_CI = bootstrap_median_ci(ERR_G1)
WITHIN10_G1 = sum(e <= 10 for e in ERR_G1)
WITHIN18_G1 = sum(e <= 18 for e in ERR_G1)
CORR_AREA_G1 = pearson(ASKED_AREA, GOT_AREA_G1)
CORR_ROOMS_G1 = pearson(ASKED_ROOMS, GOT_ROOMS_G1)
CORR_AREA_CI = fisher_ci(round(CORR_AREA_G1, 2), 16)
CORR_ROOMS_CI = fisher_ci(round(CORR_ROOMS_G1, 2), 16)
ROOMS_TOO_MANY_G1 = sum(g > a for a, g in zip(ASKED_ROOMS, GOT_ROOMS_G1))
MEDIAN_GOT_ROOMS_G1 = median(GOT_ROOMS_G1)
ERR_G3 = rel_errors(ASKED_AREA, GOT_AREA_G3)
MEDIAN_ERR_G2 = median(rel_errors(ASKED_AREA, GOT_AREA_G2))
MEDIAN_ERR_G3 = median(ERR_G3)

# best of 8
BON_ALL_COUNTS = {"all": sum(r[2] for r in BON_REQ), "area": sum(r[3] for r in BON_REQ), "rooms +-1": sum(r[4] for r in BON_REQ)}  # of 128 plans
BON_PASS8_COUNTS = {k: round(v[-1] * N_REQ / 100) for k, v in BON_PASS.items()}  # of 16 requests
BON_GOT_ALL = [c for r in BON_REQ for c in r[6]]
BON_TOO_MANY = sum(g > r[1] for r in BON_REQ for g in r[6])
BON_MEDIAN_GOT = [median(r[6]) for r in BON_REQ]
BON_ASKED = [r[1] for r in BON_REQ]
BON_CORR_MEDIAN = pearson(BON_ASKED, BON_MEDIAN_GOT)
BON_MEDIAN_OVERALL = median(BON_GOT_ALL)


def _spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    return pearson(ranks(x), ranks(y))


BON_SPEARMAN_MEDIAN = _spearman(BON_ASKED, BON_MEDIAN_GOT)

if __name__ == "__main__":
    print("median err g1 %.1f CI %s | within10 %d within18 %d" % (MEDIAN_ERR_G1, MEDIAN_ERR_G1_CI, WITHIN10_G1, WITHIN18_G1))
    print("g2 median err %.1f | g3 %.1f" % (MEDIAN_ERR_G2, MEDIAN_ERR_G3))
    print("corr area %.2f CI (%.2f, %.2f) | rooms %.2f CI (%.2f, %.2f)" % (CORR_AREA_G1, *CORR_AREA_CI, CORR_ROOMS_G1, *CORR_ROOMS_CI))
    print("rooms too many (g1): %d of 16 | median got rooms %s" % (ROOMS_TOO_MANY_G1, MEDIAN_GOT_ROOMS_G1))
    print("best-of-8 counts of 128:", BON_ALL_COUNTS, "| pass@8 counts of 16:", BON_PASS8_COUNTS)
    print("candidates with too many rooms: %d of 128 | median got %s | corr(asked, median got) %.2f spearman %.2f" % (BON_TOO_MANY, BON_MEDIAN_OVERALL, BON_CORR_MEDIAN, BON_SPEARMAN_MEDIAN))
    for name, k, n in [("area<=10 single g1", WITHIN10_G1, 16), ("rooms+-1 single", 1, 16), ("rooms exact single", 0, 16), ("valid single", 8, 16),
                       ("collapsed single", 3, 16), ("pass@8 area", 15, 16), ("pass@8 rooms+-1", 9, 16), ("pass@8 all", 4, 16), ("pass@8 valid", 16, 16),
                       ("per-plan area (30/128)", 30, 128), ("per-plan rooms+-1 (14/128)", 14, 128), ("per-plan all (5/128)", 5, 128)]:
        lo, hi = wilson(k, n)
        print(f"{name:28s} {k}/{n} = {100*k/n:5.1f} %   95 % CI {lo:4.1f}-{hi:4.1f}")
    print("per-plan sums per-request check: all", sum(r[2] for r in BON_REQ), "area", sum(r[3] for r in BON_REQ), "rooms+-1", sum(r[4] for r in BON_REQ))
