"""Floor-by-floor comparison of two evaluations made by scripts/eval_checkpoint.py on the same floors and seeds.

    python scripts/compare_paired.py <baseline eval_arrays.npz> <candidate eval_arrays.npz>

For each criterion (room count exact, within one room, area within 10 %, VALID) it counts the floors where only the
candidate succeeds (b) and where only the baseline succeeds (c), and gives the exact two-sided McNemar p-value
(binomial test on the b + c discordant floors). Also prints the pre-registered decision: the candidate is adopted only
if its 95 % Wilson interval for rooms exact or rooms within 1 lies above the baseline's interval, and the median
nearest-training IoU of its plans is at most the real validation reference + 0.05.
"""

import math
import sys

import numpy as np


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def successes(d):
    err = np.abs(d["area"] - d["asked_area"]) / d["asked_area"]
    return {
        "rooms exact": d["rooms"] == d["asked_rooms"],
        "rooms within 1": np.abs(d["rooms"] - d["asked_rooms"]) <= 1,
        "area within 10 %": err <= 0.10,
        "VALID": d["valid"].astype(bool),
    }


def main(argv):
    base, cand = np.load(argv[0]), np.load(argv[1])
    if not (np.array_equal(base["asked_rooms"], cand["asked_rooms"]) and np.allclose(base["asked_area"], cand["asked_area"])):
        raise SystemExit("the two runs did not use the same requests: the paired comparison is not valid")
    n = len(base["asked_rooms"])
    sb, sc = successes(base), successes(cand)
    print(f"\npaired comparison on {n} floors (same requests, same seeds)")
    print(f"  {'criterion':<18}{'baseline':>18}{'candidate':>18}{'only cand.':>12}{'only base':>11}{'McNemar p':>11}")
    for key in sb:
        kb, kc = int(sb[key].sum()), int(sc[key].sum())
        b, c = int((sc[key] & ~sb[key]).sum()), int((sb[key] & ~sc[key]).sum())
        print(f"  {key:<18}{f'{kb} ({100 * kb / n:.1f} %)':>18}{f'{kc} ({100 * kc / n:.1f} %)':>18}{b:>12}{c:>11}{mcnemar_exact(b, c):>11.4f}")

    print("\npre-registered rule")
    better = []
    for key in ("rooms exact", "rooms within 1"):
        lo_c, hi_c = wilson(int(sc[key].sum()), n)
        lo_b, hi_b = wilson(int(sb[key].sum()), n)
        ok = lo_c > hi_b
        better.append(ok)
        print(f"  {key:<16} candidate {lo_c:.1f}–{hi_c:.1f} %  vs baseline {lo_b:.1f}–{hi_b:.1f} %  -> {'above' if ok else 'not above'}")
    gen, real = float(np.median(cand["gen_nn"])), float(np.median(cand["real_nn"]))
    mem_ok = gen <= real + 0.05
    print(f"  memorization     generated median {gen:.3f} vs real {real:.3f} + 0.05 -> {'clean' if mem_ok else 'FAILS'}")
    print(f"\nVERDICT: {'ADOPT the candidate' if any(better) and mem_ok else 'do NOT adopt: no registered improvement'}")


if __name__ == "__main__":
    main(sys.argv[1:])
