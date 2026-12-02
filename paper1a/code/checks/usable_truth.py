"""usable_truth.py: what is true in simulated ventures, and what each certificate reaches (the study, note Sections 4 to 6).

Model of Proposition 43 (prop:tight): z_it = a_t + eps_it, a_t ~ N(0, 1), eps_it ~ N(0, tau). Weights: two for the first floor(n/2)
members, one for the others. All 2^n groups are enumerated, so every quantity below is exact for its draw, up to the
tolerance 1e-9 of the linear program for F.

Per instance (one line of truth.jsonl):
  delta_by_size[s-1] = 1 - min over |S| = s of iota(S)/(T phi_n(s))    realised relative shortfall, by size
  F, Pi, L, r = F L/(2 Pi)                                              exact
  F_inf, r_inf                                                          limit game (same program on the table phi_n)
  gamma_cmp, r_cmp   the best the certificate of Lemma 79 (lem:compare) can do in this draw: the largest gamma on a grid
                     of step 1/400 with r = x* + gamma T (r_check - x_bar) stable and r + gamma F_inf (p - r) stable
  gamma_ad, r_ad     the same for the pivot certificate of the note (Theorem 2), r_ad = gamma/(1 + 2 gamma pi(Lo)/L)
  gamma1, gamma2     min over J in H, resp. in Lo, of iota(N minus J)/pi(J)   (the two families of Theorem 2)

Seeds: numpy.random.default_rng([20261117, 10, n, T, tau_index, rep]), tau_index 0 for 1/16 and 1 for 1.
Usage: python usable_truth.py run   (writes results/tightness-usable-constants/truth.jsonl, resumable)
       python usable_truth.py summary
"""
import json
import math
import os
import sys
import time
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import usable_core as c

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "tightness-usable-constants")
TAUS = (1 / 16, 1.0)
GRID = np.linspace(0.0, 1.0, 401)

PLAN = []
for ti in (0, 1):
    for n, reps in ((10, 40), (15, 20), (20, 6 if ti == 0 else 0)):
        for T in (2000, 4000, 8760):
            for rep in range(reps):
                PLAN.append((n, T, ti, rep))


def weights(n):
    w = np.ones(n)
    w[: n // 2] = 2.0
    return w


def limit_game(n, tau, w):
    """F_inf and a best anchor displacement (r_check - x_bar) of the limit game, per market."""
    sz = c.sizes(n)
    phis = np.array([0.0] + [c.phi(n, s, tau) for s in range(1, n)] + [0.0])
    iota_bar = phis[sz]
    hn = c.hval(n, tau)
    gbar = hn * (w / w.sum() - 1.0 / n)
    F, u, _ = c.budget(iota_bar, gbar)
    return F, u / (1.0 - F), gbar, hn


def largest_feasible(test):
    for gam in GRID[::-1]:
        if test(gam):
            return float(gam)
    return float("nan")


def one(job):
    n, T, ti, rep = job
    tau = TAUS[ti]
    seed = [c.MASTER, 10, n, T, ti, rep]
    t0 = time.time()
    z = c.draw(n, T, tau, seed)
    iota, xstar, V = c.tables(z)
    w = weights(n)
    p = V * w / w.sum()
    g = p - xstar
    L = float(np.abs(g).sum())
    full = 2 ** n - 1
    pi = np.array([iota[full ^ (1 << i)] for i in range(n)])
    Pi = float(pi.sum())
    sz = c.sizes(n)
    idx = np.arange(2 ** n)
    proper = (idx > 0) & (idx < full)
    delta = []
    for s in range(1, n):
        delta.append(1.0 - float(iota[sz == s].min()) / (T * c.phi(n, s, tau)))
    F, u, rounds = c.budget(iota, g)
    Finf, dbar, gbar, hn = limit_game(n, tau, w)
    Lbar = float(np.abs(gbar).sum())
    Pibar = n * c.phi(n, n - 1, tau)
    rinf = Finf * Lbar / (2 * Pibar)
    tol = 1e-9 * max(1.0, float(iota.max()))
    gS = c.subset_sums(g)
    dS = c.subset_sums(dbar) * T

    def test_cmp(gam):
        a = iota + gam * dS
        m = iota + gam * dS * (1 - gam * Finf) + gam * Finf * gS
        return a[proper].min() >= -tol and m[proper].min() >= -tol

    gam_cmp = largest_feasible(test_cmp)
    H = g > 0
    piLo = float(pi[~H].sum())
    absg = np.abs(g)

    def test_ad(gam):
        Fg = gam * Pi / (L / 2 + gam * piLo)
        if Fg >= 1:
            return False
        dy = np.where(H, gam * pi, (1 - Fg) * gam * pi - Fg * absg)
        dr = np.where(H, (gam * pi - Fg * g) / (1 - Fg), gam * pi)
        a = iota + c.subset_sums(dr)
        m = iota + c.subset_sums(dy)
        return a[proper].min() >= -tol and m[proper].min() >= -tol

    gam_ad = largest_feasible(test_ad)
    r_ad = gam_ad / (1 + 2 * gam_ad * piLo / L)
    piS = c.subset_sums(pi)
    Hmask = int(sum(1 << i for i in range(n) if H[i]))
    comp = full ^ idx
    inH = ((idx & ~Hmask) == 0) & (idx > 0)
    inLo = ((idx & Hmask) == 0) & (idx > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = iota[comp] / piS
    gamma1 = float(np.min(ratio[inH & (idx != full)])) if inH.any() else float("nan")
    gamma2 = float(np.min(ratio[inLo & (idx != full)])) if inLo.any() else float("nan")
    return dict(n=n, T=T, tau=tau, rep=rep, seed=seed, V=float(V), Pi=Pi, L=L, F=float(F), r=float(F * L / (2 * Pi)),
                F_inf=float(Finf), r_inf=float(rinf), delta_by_size=delta, delta_max=max(delta),
                gamma_cmp=gam_cmp, r_cmp=gam_cmp * Finf * L / (2 * Pi), gamma_ad=gam_ad, r_ad=r_ad,
                gamma1=gamma1, gamma2=gamma2, k_H=int(H.sum()), piLo=piLo, lp_rounds=rounds,
                seconds=time.time() - t0)


def run():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "truth.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            d = json.loads(line)
            done.add((d["n"], d["T"], TAUS.index(d["tau"]), d["rep"]))
    todo = [j for j in PLAN if j not in done]
    todo.sort(key=lambda j: j[0])
    with Pool(3) as pool, open(path, "a", newline="\n") as f:
        for rec in pool.imap_unordered(one, todo, chunksize=1):
            f.write(json.dumps(rec) + "\n"); f.flush()


def summary():
    path = os.path.join(OUT, "truth.jsonl")
    recs = [json.loads(l) for l in open(path)]
    lines = ["usable_truth.py summary. Simulation, exact per draw. Means with standard errors in brackets.",
             "planned %d instances, completed %d" % (len(PLAN), len(recs)), ""]
    hdr = "  tau   n     T reps |      r          r_inf |  delta_max    delta(n-1)  delta(n/2) | gamma_cmp     r_cmp     | gamma_ad      r_ad      | gamma1      gamma2"
    lines.append(hdr)
    out = []
    for tau in TAUS:
        for n in (10, 15, 20):
            for T in (2000, 4000, 8760):
                rs = [d for d in recs if d["n"] == n and d["T"] == T and d["tau"] == tau]
                if not rs:
                    continue

                def ms(key, f=None):
                    x = np.array([f(d) if f else d[key] for d in rs], dtype=float)
                    return x.mean(), (x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan"))

                cell = dict(tau=tau, n=n, T=T, reps=len(rs))
                for key, f in (("r", None), ("r_inf", None), ("delta_max", None),
                               ("delta_pivot", lambda d: d["delta_by_size"][-1]),
                               ("delta_half", lambda d: d["delta_by_size"][n // 2 - 1]),
                               ("gamma_cmp", None), ("r_cmp", None), ("gamma_ad", None), ("r_ad", None),
                               ("gamma1", None), ("gamma2", None)):
                    cell[key], cell[key + "_se"] = ms(key, f)
                out.append(cell)
                lines.append("%6.4f %3d %5d %4d | %.3f (%.3f) %.3f | %.3f (%.3f) %.3f (%.3f) %.3f (%.3f) | %.3f (%.3f) "
                             "%.3f (%.3f) | %.3f (%.3f) %.3f (%.3f) | %.3f (%.3f) %.3f (%.3f)" % (
                                 tau, n, T, len(rs), cell["r"], cell["r_se"], cell["r_inf"], cell["delta_max"],
                                 cell["delta_max_se"], cell["delta_pivot"], cell["delta_pivot_se"], cell["delta_half"],
                                 cell["delta_half_se"], cell["gamma_cmp"], cell["gamma_cmp_se"], cell["r_cmp"],
                                 cell["r_cmp_se"], cell["gamma_ad"], cell["gamma_ad_se"], cell["r_ad"], cell["r_ad_se"],
                                 cell["gamma1"], cell["gamma1_se"], cell["gamma2"], cell["gamma2_se"]))
    with open(os.path.join(OUT, "truth_summary.txt"), "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, "truth_summary.json"), "w", newline="\n") as f:
        json.dump(out, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run()
    elif sys.argv[1:] == ["summary"]:
        summary()
    elif sys.argv[1:2] == ["one"]:
        print(json.dumps(one(tuple(int(x) for x in sys.argv[2:6]))))
    else:
        print(__doc__)
