r"""compare_enclosures.py (independent check of a working note): the recheck's own quadrature
(recheck_moments.py) of the group moment with the exact two-member factor (j = 2) and of the two-sided moment with the
Hoelder factor, against the enclosures stored in results/tightness-pivot-sharpened/{fixed,random}.jsonl.

For each moment: the recheck's value of M - 1 at two resolutions of the panels (the second doubles the panels of S and
of x), the stored enclosure [lo, up] of M - 1, the distance of the recheck's value from the enclosure (0 if inside),
and T |log M_recheck - log M_up|. Cells: all 32 cells of Table 1 and all 12 of Table 2 for j = 2 (also the bound with
Kt of Lemma C0, to show the size of the gain); for the two-sided moment the cells of Table 1 with theta < 1 and a
sample with theta = 1, and in Table 2 every k with theta < 1 and the smallest k. No random numbers.
Usage: python compare_enclosures.py   (writes compare_enclosures.txt)
"""
import json
import math
from decimal import Decimal
from fractions import Fraction as Fr
from pathlib import Path

import recheck_moments as am

HERE = Path(__file__).resolve().parent
REC = HERE.parent / "tightness-pivot-sharpened"
out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def cmp(label, T, mine, mine2, enc):
    lo, up = float(Decimal(enc[0])), float(Decimal(enc[1]))
    dist = 0.0 if lo <= mine <= up else min(abs(mine - lo), abs(mine - up))
    dT = T * abs(math.log1p(mine) - math.log1p(up))
    say(f"  {label}: recheck M-1 {mine:.15e} (finer {mine2:.15e}); stored [{lo:.15e}, {up:.15e}]; "
        f"outside by {dist:.1e}; T|dlogM| {dT:.1e}")
    return dist, dT, abs(mine - mine2)


worst = [0.0, 0.0, 0.0]
fixed = [json.loads(l) for l in (REC / "fixed.jsonl").read_text().splitlines() if l.strip()]
rand = [json.loads(l) for l in (REC / "random.jsonl").read_text().splitlines() if l.strip()]
say("Group moment j = 2 with the exact factor K2 (Lemma S4); Kt for comparison")
for r in fixed + rand:
    if "groups" not in r:
        continue
    n, T, tau = r["n"], r["T"], float(Fr(r["tau"]))
    gam = float(Fr(r["gamma"]))
    d = r["groups"]["2"]
    v1, _ = am.M2m1(n, tau, d["lam"], gam, "K2")
    v2, _ = am.M2m1(n, tau, d["lam"], gam, "K2", P=48, PX=(120, 80))
    vt, _ = am.M2m1(n, tau, d["lam"], gam, "Kt")
    tag = "fixed" if "KK" not in r else "random"
    res = cmp(f"{tag} tau {r['tau']} n {n} T {T}", T, v1, v2, d["M_minus_1"])
    say(f"      with Kt instead: M-1 {vt:.6e}; binom(n,2) M^T: K2 {math.comb(n, 2) * math.exp(T * math.log1p(v1)):.4e}, "
        f"Kt {math.comb(n, 2) * math.exp(T * math.log1p(vt)):.4e}")
    worst = [max(a, b) for a, b in zip(worst, res)]
say(f"worst over j = 2: outside {worst[0]:.1e}, T|dlogM| {worst[1]:.1e}, |coarse - fine| {worst[2]:.1e}")

say("\nTwo-sided moment (Mtwo for theta = 1, MtwoH with m = 1 for theta < 1)")
w2 = [0.0, 0.0, 0.0]


def two(n, T, tau, k, d, label):
    global w2
    th, rho = Fr(d["theta"]), Fr(d["rho"])
    W = n + k
    aK = Fr(2 * k, W)
    args = (n, tau, k, d["lam_rho"], float(rho * (1 - aK)), float(-rho * aK), 1.0, float(1 - th), 1)
    v1, _ = am.MtwoHm1(*args)
    v2, _ = am.MtwoHm1(*args, P=32, PX=(120, 80))
    res = cmp(f"{label} k {k} theta {th}", T, v1, v2, d["two_M_minus_1"])
    w2 = [max(a, b) for a, b in zip(w2, res)]


for r in fixed:
    if r.get("floor") is None:
        continue
    if Fr(r["theta"]) < 1 or (r["n"], r["T"]) in ((10, 8760), (25, 4000), (40, 8760), (15, 2000)):
        two(r["n"], r["T"], float(Fr(r["tau"])), r["k"], r, f"fixed tau {r['tau']} n {r['n']} T {r['T']}")
for r in rand:
    for d in r["per_k"]:
        if Fr(d["theta"]) < 1 or d["k"] == r["KK"][0]:
            two(r["n"], r["T"], float(Fr(r["tau"])), d["k"], d, f"random tau {r['tau']} n {r['n']}")
say(f"worst over the two-sided moments: outside {w2[0]:.1e}, T|dlogM| {w2[1]:.1e}, |coarse - fine| {w2[2]:.1e}")
(HERE / "compare_enclosures.txt").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
