r"""thresholdproof_lemma_checks.py: numerical checks of the lemmas of a working note (Paper 1A; rerun).
Floating point and Monte Carlo. A check that passes is evidence, not proof. Each check says what it would detect.

 C1 (Lemma U1). 0 < h'(x) < 1 with h' = h (h - x), h(x) = phi(x)/Phi(-x), and x < h(x) < x + 1/x for x > 0, on a grid
    of x in [-30, 200]. Detects a wrong sign or a failure of monotonicity of u = h - x.
 C2 (Lemma U1). iota(u) by direct maximization over s against the parametric form -h^2/2 - ln Phi(-x) at u = h - x.
    Detects a wrong maximizer or a wrong change of variables.
 C3 (Lemma U2). iota(u) <= ln(2 sqrt(2 pi)/u) - 1 for u <= 1/4, and iota(u(x)) <= 2 (1 - Phi(|x|)) for x <= 0.
 C4 (Proposition C). R(c, lambda) <= A_inf/c for 2,000 random weights w (random step functions and random smooth
    decreasing functions with values in [0, 1]), random c and lambda. Seed default_rng([20261122, 11]). Detects an
    inequality in the wrong direction or a missing factor.
 C5 (Proposition B). Independent floating-point value of R for 12 cells of the certificate, by scipy quad with the
    weight written again here, against the certified enclosures in results/threshold/upper_certified.json.
    Detects an error in the scaled form or in the pieces of the certified integral.
 C6 (Step 2 of the proof of Proposition 27 (prop:linear), used with the new weight). Monte Carlo of
    P(X_t >= -c kappa_t for all t, sum_t w_t X_t <= 0) for T = 5 markets against the bound exp(-sum_t g(kappa_t)),
    1,000,000 draws, seed default_rng([20261122, 12, case]). Detects a wrong sign in the exponent.
 C7 (Lemma L). For m = 8, 32, 128, 512 and c on a grid: the two bounds
      ln(1/p_m(c)) >= m iota(c + eta) - sqrt(m) s*(c + eta) + ln q1, eta = 1/sqrt(m), q1 = P(|N| <= 1),
      ln(1/p_m(c)) <= m iota(c - delta) + ln 2 for 2 delta < c <= K_m, delta = sqrt(8/m), where phi(K_m) >= delta/2,
      ln(1/p_m(c)) <= m (ln(1/c) + ln sqrt(2 pi) + c^2/8),
    with p_m from kway_independent.ln_p. Detects a wrong direction or constant in the bounds.
 C8 (erfcx). U(1/2, 1/2, z^2)/sqrt(pi) against exp(z^2) erfc(z) at 40 points z in [0.1, 30], in Arb at 256 bits (the
    two enclosures must overlap).
  python checks/thresholdproof_lemma_checks.py      # about 10 seconds; writes results/threshold/lemma_checks.json
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
from scipy import integrate, optimize, special

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kway_independent as kw
import thresholdproof_certify_upper as cu

OUT = Path(__file__).resolve().parents[2] / "results" / "threshold"
MASTER = 20261122
SQ2 = math.sqrt(2)


def hz(x):
    return math.sqrt(2 / math.pi) / special.erfcx(x / SQ2)


def x_of_u(u):
    f = lambda x: hz(x) - x - u
    hi = 1.0
    while f(hi) > 0: hi = 2 * hi + 1
    return optimize.brentq(f, -u - 1.0, hi, xtol=1e-14, rtol=1e-15)


def iota_x(x):
    h = hz(x); u = h - x
    return (-u * (h + x) / 2 - math.log(special.erfcx(x / SQ2) / 2)) if x > 5 else (-h * h / 2 - special.log_ndtr(-x))


def iota(u):
    return iota_x(x_of_u(u))


def Gam(u, s):
    return -s * s / 2 - special.log_ndtr(u - s)


def main():
    t0 = time.time(); out = {}
    xs = np.concatenate([np.linspace(-30, 30, 6001), np.geomspace(30, 200, 200)])
    hp = np.array([hz(x) * (hz(x) - x) for x in xs])
    pos = xs[xs > 0]
    out["C1"] = dict(min_hprime=float(hp.min()), max_hprime=float(hp.max()),
                     bracket_holds=bool(all(x < hz(x) < x + 1 / x for x in pos)), points=int(len(xs)))
    worst = 0.0
    for u in np.geomspace(1e-3, 8, 60):
        r = optimize.minimize_scalar(lambda s: -Gam(u, s), bounds=(-2, 2 / u + 5), method="bounded",
                                     options={"xatol": 1e-12})
        worst = max(worst, abs(-r.fun - iota(u)))
    out["C2"] = dict(max_abs_diff=worst)
    us = np.geomspace(1e-8, 0.25, 300)
    m3 = min(math.log(2 * math.sqrt(2 * math.pi) / u) - 1 - iota(u) for u in us)
    xl = np.linspace(-12, 0, 241)
    m3b = min(2 * special.ndtr(-abs(x)) - iota_x(x) for x in xl)
    out["C3"] = dict(min_margin_small_u=float(m3), min_margin_left_tail=float(m3b))
    import thresholdproof_cover_constants as cc
    Ainf = cc.A_inf()
    encl = json.loads((OUT / "upper_certified.json").read_text())["part_a"]
    rng = np.random.default_rng([MASTER, 11])
    kg = np.concatenate([np.geomspace(1e-8, 1, 3000, endpoint=False), np.linspace(1, 60, 3000)])
    worst4 = -1e9
    for i in range(2000):
        c = float(np.exp(rng.uniform(-2, 3))); lam = float(np.exp(rng.uniform(-2, 7)))
        if i % 2 == 0:
            br = np.sort(np.exp(rng.uniform(-8, 2, 6))); vals = rng.uniform(0, 1, 7)
            w = vals[np.searchsorted(br, kg)]; w[kg > br[-1]] = 0.0
        else:
            w = np.minimum(1.0, rng.uniform(0.001, 1) / kg ** rng.uniform(0.3, 1.5)) * np.exp(-(kg * rng.uniform(0.1, 3)) ** 2)
        g = Gam(c * kg, lam * w)
        R = 2 * float(np.sum((g[1:] + g[:-1]) * np.diff(kg)) / 2)
        worst4 = max(worst4, R * c - Ainf)
    out["C4"] = dict(A_inf_float=Ainf, A_inf_certified=[encl["A_inf_lower"], encl["A_inf_upper"]],
                     float_minus_enclosure_midpoint=Ainf - (encl["A_inf_lower"] + encl["A_inf_upper"]) / 2,
                     max_of_cR_minus_A_inf=worst4, cases=2000, seed=[MASTER, 11])
    cert = json.loads((OUT / "upper_certified.json").read_text())["part_b"]
    cells = [r for r in cert["cell_list"] if float(r["beta"]) > 0]
    pick = [cells[i] for i in np.linspace(0, len(cells) - 1, 12).astype(int)]
    B, GA, Q, C0, K1 = cu.B_F, cu.GAM_F, cu.Q_F, cu.C0_F, cu.K1_F
    sh = lambda u: math.exp(-u * u / 2) * (1 / (u * (1 + B * u * u) ** GA) + Q)
    Lam = sh(C0 * K1); worst5 = 0.0
    for r in pick:
        bnum, den = map(int, r["b"].split("/")); c = math.sqrt(bnum / (den - bnum)); be = float(r["beta"])
        def g(k):
            s = be * (Lam if k <= K1 else sh(C0 * k)); a = c * k; Z = s - a
            return (-s * a + a * a / 2 - math.log(special.erfcx(Z / SQ2) / 2)) if Z > 0 else Gam(a, s)
        pts = [0, K1] + [K1 * 2 ** j for j in range(1, 13)] + [16 / c + 6]
        val = 2 * sum(integrate.quad(g, a, b, epsabs=0, epsrel=1e-11, limit=300)[0] for a, b in zip(pts[:-1], pts[1:]))
        worst5 = max(worst5, abs(val - r["R_lower"]) / val)
    out["C5"] = dict(cells=12, max_rel_diff=worst5)
    res6 = []
    for case, (c, lam) in enumerate([(2.2, 1.0), (1.0, 2.5), (3.0, 0.4)]):
        rng = np.random.default_rng([MASTER, 12, case]); T = 5
        kap = np.abs(rng.standard_normal(T)) * 0.6 + 0.05
        w = np.array([min(1.0, sh(C0 * k) / Lam) for k in kap]) * 300
        w = np.minimum(w, 1.0)
        X = rng.standard_normal((1_000_000, T))
        p = float(np.mean(np.all(X >= -c * kap, axis=1) & (X @ w <= 0)))
        bound = math.exp(-float(np.sum(Gam(c * kap, lam * w))))
        res6.append(dict(c=c, lam=lam, kappa=kap.tolist(), w=w.tolist(), p_mc=p,
                         se=math.sqrt(p * (1 - p) / 1e6), bound=bound, holds=bool(p <= bound), seed=[MASTER, 12, case]))
    out["C6"] = res6
    q1 = math.erf(1 / SQ2); res7 = []
    for m in [8, 32, 128, 512]:
        eta = 1 / math.sqrt(m); delta = math.sqrt(8 / m)
        K = 0.0
        while math.exp(-(K + 0.01) ** 2 / 2) / math.sqrt(2 * math.pi) >= delta / 2: K += 0.01
        lo_margin, up_margin, small_margin = 1e9, 1e9, 1e9
        for c in np.geomspace(0.02, 6, 80):
            L = -kw.ln_p(m, float(c))
            xe = x_of_u(c + eta)
            lo_margin = min(lo_margin, L - (m * iota_x(xe) - math.sqrt(m) * hz(xe) + math.log(q1)))
            if 2 * delta < c <= K:
                up_margin = min(up_margin, m * iota(c - delta) + math.log(2) - L)
            small_margin = min(small_margin, m * (math.log(1 / c) + math.log(math.sqrt(2 * math.pi)) + c * c / 8) - L)
        res7.append(dict(m=m, K_m=K, min_margin_lower_bound=float(lo_margin),
                         min_margin_upper_bound=(float(up_margin) if up_margin < 1e9 else None),
                         min_margin_small_c_bound=float(small_margin)))
    out["C7"] = res7
    from flint import acb, arb, ctx
    ctx.prec = 256; ok = True
    for z in np.geomspace(0.1, 30, 40):
        zz = acb(arb(float(z)))
        a = cu.erfcx(zz).real; b = ((zz * zz).exp() * zz.erfc()).real
        ok = ok and a.overlaps(b)
    out["C8"] = dict(points=40, overlap=bool(ok))
    out["seconds"] = time.time() - t0
    (OUT / "lemma_checks.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, json.dumps(v)[:600])


if __name__ == "__main__":
    sys.exit(main())
