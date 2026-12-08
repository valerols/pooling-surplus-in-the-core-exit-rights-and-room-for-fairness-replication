r"""check_berry_esseen.py: numerical falsification for the independent check of repair Berry-Esseen of the independent check of
a working note (check file: a working note, branch
an earlier version).

The statement checked (one hour t, n members drawn independently with replacement from H homes with net demands x_h):

    |E[V_t] - E_N[V_t]| <= C_1 r_t sigma_t / 2,

E[V_t] = E min(S_t, D_t) under the sampling model, E_N[V_t] = (n E|x| - E|W|)/2 with W ~ N(n mu_t, n sigma_t^2),
r_t = E|x - mu_t|^3 / sigma_t^3 (moments over the homes, divisor H), C_1 the constant of the non-uniform
Berry-Esseen inequality in the form (1 + |y|)^{-3} of the paper's proof of Theorem 13(e) (thm:G(e)) (C_1 <= 127.8).

For every case the script computes, from the exact law of the community (exact enumeration of the multiset of draws
through a convolution of the joint law of (S_t, D_t), probabilities in float64, the normal parts in mpmath at 30
digits):
  EV       E min(S_t, D_t) directly from the joint law (not through Claim 2);
  EV_c2    (n E|x| - E|Y_n|)/2 (Claim 2), as a check of the identity;
  ENV      (n E|x| - E|W|)/2 (Claim 4);
  L1       the integral of |F_{Y_n} - F_W| over the line, exactly piecewise (closed form of the integral of Phi);
  K_emp    sup_y sqrt(n) (1 + |y|)^3 |F_n(y) - Phi(y)| / r over the atoms (both one-sided limits) and a fine grid,
           a lower bound on the constant the inequality needs for this law;
and reports the ratios |EV - ENV| / (r sigma), L1 / (r sigma), |EV - ENV| / (L1 / 2), against the claim that
|EV - ENV| <= L1 / 2 <= C_1 r sigma / 2.

Cases (seed: master 20261117, case family k uses numpy default_rng([20261117, k])):
  k = 1  random integer homes (lattice, ties allowed), H in 2..8, values in -5..5, both signs present;
  k = 2  random non-lattice homes (values on a grid of 1e-3, H in 2..5);
  fixed  adversarial: the glove hour (x = +-1), a skewed two-point hour, an atom at zero, exact balance with
         heavy tails, one home on one side and many on the other.
Sizes n = 1, 2, 3, 5, 10, 20, 40 (fewer for the largest supports).

Runs from paper1a/code:  python checks/check_berry_esseen.py
                         python checks/check_berry_esseen.py wor   (the finite-population check below)

Part "wor" (added at the author's request, same day): draws WITHOUT replacement, as run_calib.py and
run_calib_sets.py draw the communities of the exact budgets. With f = (H - n)/(H - 1), the normal approximation gives
delta_t^wor <= sqrt(f) delta_t (proved in the note). The part computes, on small hours (random integer homes,
H = 6 to 12, seed [20261117, 3]; all subsets enumerated exactly), the exact overstatement under both models,
n vmin_t - E[V_t], and reports the ratio wor / wr against sqrt(f), and the same ratio under the normal
approximation. A computed check of how far the normal-approximation statement carries to exact laws; not a proof.
"""
import math
import sys

import mpmath as mpm
import numpy as np

mpm.mp.dps = 30
MASTER = 20261117
C1 = 127.8
SQ2PI = mpm.sqrt(2 * mpm.pi)


def Phi(u):
    return mpm.ncdf(u)


def phi(u):
    return mpm.exp(-u * u / 2) / SQ2PI


def int_Phi(a, b):
    """Integral of Phi over [a, b] (a <= b; infinite ends allowed where the integral is finite)."""
    def G(u):
        if u == -mpm.inf:
            return mpm.mpf(0)
        return u * Phi(u) + phi(u)
    return G(b) - G(a)


def joint_law(x, n):
    """Exact law of (S, D) for n draws with replacement from homes with net demands x (z = -x the net position):
    S = sum z^+ = sum x^-, D = sum z^- = sum x^+. Values are scaled to integers by the caller."""
    H = len(x)
    one = {}
    for v in x:
        key = (max(-v, 0), max(v, 0))
        one[key] = one.get(key, 0.0) + 1.0 / H
    law = {(0, 0): 1.0}
    for _ in range(n):
        new = {}
        for (s, d), p in law.items():
            for (s1, d1), q in one.items():
                k = (s + s1, d + d1)
                new[k] = new.get(k, 0.0) + p * q
        law = new
    return law


def check_case(x_int, scale, n):
    x = np.asarray(x_int, dtype=np.int64)
    xf = x / scale
    H = len(x)
    mu = xf.mean()
    sig = math.sqrt(((xf - mu) ** 2).mean())
    r = (np.abs(xf - mu) ** 3).mean() / sig ** 3
    Eabs = np.abs(xf).mean()
    law = joint_law(list(x), n)
    EV = sum(p * min(s, d) for (s, d), p in law.items()) / scale
    ylaw = {}
    for (s, d), p in law.items():
        ylaw[d - s] = ylaw.get(d - s, 0.0) + p
    ys = sorted(ylaw)
    ps = np.array([ylaw[y] for y in ys])
    yv = [mpm.mpf(int(y)) / scale for y in ys]
    EabsY = sum(mpm.mpf(p) * abs(y) for p, y in zip(ps, yv))
    EV_c2 = (n * Eabs - float(EabsY)) / 2
    M, s = mpm.mpf(n * mu), mpm.sqrt(n) * mpm.mpf(sig)
    EabsW = M * (1 - 2 * Phi(-M / s)) + 2 * s * phi(M / s)
    ENV = (n * Eabs - float(EabsW)) / 2
    cum = np.concatenate([[0.0], np.cumsum(ps)])
    cum[-1] = 1.0
    knots = [-mpm.inf] + yv + [mpm.inf]
    L1 = mpm.mpf(0)
    for j in range(len(knots) - 1):
        c = mpm.mpf(cum[j])
        a, b = knots[j], knots[j + 1]
        ua, ub = (a - M) / s, (b - M) / s
        if j == 0:
            seg = int_Phi(ua, ub)
        elif j == len(knots) - 2:
            seg = int_Phi(-ub, -ua)
        else:
            us = ub if c >= 1 else (ua if c <= 0 else mpm.sqrt(2) * mpm.erfinv(2 * c - 1))
            lo, hi = ua, ub
            seg = 0
            m1 = min(max(us, lo), hi)
            if m1 > lo:
                seg += c * (m1 - lo) - int_Phi(lo, m1)
            if hi > m1:
                seg += int_Phi(m1, hi) - c * (hi - m1)
        L1 += s * seg
    K_emp = 0.0
    sq = math.sqrt(n)
    for j, y in enumerate(yv):
        u = float((y - M) / s)
        for Fn in (cum[j], cum[j + 1]):
            K_emp = max(K_emp, sq * (1 + abs(u)) ** 3 * abs(Fn - float(Phi(u))) / r)
    grid = np.linspace(-12, 12, 4801)
    yfl = np.array([float(y) for y in yv])
    idx = np.searchsorted((yfl - float(M)) / float(s), grid, side="right")
    Fn = cum[idx]
    from scipy.special import ndtr
    K_emp = max(K_emp, float(np.max(sq * (1 + np.abs(grid)) ** 3 * np.abs(Fn - ndtr(grid)) / r)))
    L1 = float(L1)
    D = abs(EV - ENV)
    return dict(H=H, n=n, mu=mu, sigma=sig, r=r, EV=EV, EV_c2=EV_c2, ENV=ENV, D=D, L1=L1,
                D_over_rs=D / (r * sig), L1_over_rs=L1 / (r * sig), D_over_halfL1=D / (L1 / 2) if L1 > 0 else 0.0,
                K_emp=K_emp, bound=C1 * r * sig / 2, holds=D <= C1 * r * sig / 2 + 1e-12,
                holds_L1=D <= L1 / 2 + 1e-10, id_err=abs(EV - EV_c2))


def cases():
    out = []
    g = np.random.default_rng([MASTER, 1])
    while len([c for c in out if c[0] == "lattice"]) < 30:
        H = int(g.integers(2, 9))
        x = g.integers(-5, 6, size=H)
        if (x > 0).any() and (x < 0).any():
            out.append(("lattice", list(x), 1))
    g = np.random.default_rng([MASTER, 2])
    while len([c for c in out if c[0] == "nonlattice"]) < 12:
        H = int(g.integers(2, 6))
        x = g.integers(-3000, 3001, size=H)
        if (x > 0).any() and (x < 0).any():
            out.append(("nonlattice", list(x), 1000))
    out += [("glove", [1, -1], 1), ("skewed2", [-1, 9], 1), ("skewed2b", [-9, 1, 1, 1], 1),
            ("atom0", [0, 0, 0, 1, -1], 1), ("balanced_heavy", [-10, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], 1),
            ("one_vs_many", [5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1], 1)]
    return out


def main():
    sizes = [1, 2, 3, 5, 10, 20, 40]
    rows = []
    for name, x, scale in cases():
        for n in sizes:
            if scale > 1 and len(x) >= 4 and n > 20:
                continue
            rows.append((name, check_case(x, scale, n)))
    worst = {}
    for name, d in rows:
        w = worst.setdefault(name, dict(D_over_rs=0, L1_over_rs=0, K_emp=0, D_over_halfL1=0, id_err=0, n=0))
        for k in ("D_over_rs", "L1_over_rs", "K_emp", "D_over_halfL1", "id_err"):
            w[k] = max(w[k], d[k])
        w["n"] += 1
    print(f"cases: {len(rows)} (hour, n) pairs; all hold the claim: {all(d['holds'] for _, d in rows)}; "
          f"all |EV - ENV| <= L1/2: {all(d['holds_L1'] for _, d in rows)}")
    print(f"max |EV - EV_c2| (Claim 2 identity): {max(d['id_err'] for _, d in rows):.2e}")
    print("family          pairs  max|EV-ENV|/(r sig)  max L1/(r sig)  max |EV-ENV|/(L1/2)  max K_emp")
    for name, w in worst.items():
        print(f"{name:15s} {w['n']:5d}  {w['D_over_rs']:19.4f}  {w['L1_over_rs']:14.4f}  {w['D_over_halfL1']:19.4f}"
              f"  {w['K_emp']:9.4f}")
    print("selected rows (family, n, r, sigma, E[V], E_N[V], |diff|, L1, C_1 r sigma / 2):")
    for name, d in rows:
        if name in ("glove", "skewed2", "atom0", "balanced_heavy", "one_vs_many") and d["n"] in (1, 2, 5, 40):
            print(f"  {name:15s} n={d['n']:3d} r={d['r']:.4f} sig={d['sigma']:.4f} EV={d['EV']:.6f} "
                  f"ENV={d['ENV']:.6f} D={d['D']:.6f} L1={d['L1']:.6f} bound={d['bound']:.3f}")
    return 0 if all(d["holds"] and d["holds_L1"] for _, d in rows) else 1


def wor_main():
    import itertools
    g = np.random.default_rng([MASTER, 3])
    rows = []
    hours = 0
    while hours < 40:
        H = int(g.integers(6, 13))
        x = g.integers(-5, 6, size=H)
        if not ((x > 0).any() and (x < 0).any()):
            continue
        hours += 1
        xf = x.astype(float)
        mu = xf.mean()
        sig = math.sqrt(((xf - mu) ** 2).mean())
        vmin = (np.abs(xf).mean() - abs(mu)) / 2
        for n in range(2, H):
            f = (H - n) / (H - 1)
            ev_wor = np.mean([min(np.maximum(-xf[list(c)], 0).sum(), np.maximum(xf[list(c)], 0).sum())
                              for c in itertools.combinations(range(H), n)])
            law = joint_law(list(x), n)
            ev_wr = sum(p * min(a, b) for (a, b), p in law.items())
            d_wor, d_wr = n * vmin - ev_wor, n * vmin - ev_wr
            M, s_ = n * mu, math.sqrt(n) * sig
            gfun = lambda sc: sc * float(phi(mpm.mpf(abs(M)) / sc)) - abs(M) * float(Phi(-mpm.mpf(abs(M)) / sc))
            rows.append(dict(H=H, n=n, f=f, ratio=d_wor / d_wr if d_wr > 1e-12 else float("nan"),
                             ratio_N=gfun(s_ * math.sqrt(f)) / gfun(s_), sqrtf=math.sqrt(f)))
    R = [r for r in rows if r["ratio"] == r["ratio"]]
    exc = [r for r in R if r["ratio"] > r["sqrtf"] + 1e-12]
    excN = [r for r in R if r["ratio_N"] > r["sqrtf"] + 1e-12]
    print(f"wor: {len(R)} (hour, n) pairs with a positive overstatement, 40 hours, H = 6 to 12, n = 2 to H - 1")
    print(f"  normal approximation: ratio wor/wr <= sqrt(f) in all pairs: {not excN}")
    print(f"  exact laws: ratio wor/wr <= sqrt(f) in {len(R) - len(exc)} of {len(R)} pairs")
    q = np.array([r["ratio"] / r["sqrtf"] for r in R])
    print(f"  exact ratio / sqrt(f): min {q.min():.3f}, median {np.median(q):.3f}, max {q.max():.3f}")
    sm = [r for r in R if r["n"] <= r["H"] / 4]
    if sm:
        q2 = np.array([r["ratio"] / r["sqrtf"] for r in sm])
        print(f"  n <= H/4 only ({len(sm)} pairs): min {q2.min():.3f}, max {q2.max():.3f}")
    worst = sorted(R, key=lambda r: -r["ratio"] / r["sqrtf"])[:5]
    for r in worst:
        print(f"  H={r['H']} n={r['n']} f={r['f']:.3f} exact ratio={r['ratio']:.3f} normal ratio={r['ratio_N']:.3f}"
              f" sqrt(f)={r['sqrtf']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(wor_main() if sys.argv[1:2] == ["wor"] else main())
