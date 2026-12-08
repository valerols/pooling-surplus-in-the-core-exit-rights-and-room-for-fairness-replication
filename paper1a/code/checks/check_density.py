"""Density check: isolation costs with a non-Gaussian shock (bounded density, continuous at the balance point).

  python checks/check_density.py            # about a minute; writes results/density.json and .txt

Model (Proposition 56 (prop:isolation-exact) with the shock's law replaced): z_it = a_t + b + eps_it, eps_it ~ N(0, sigma^2), balance
point a* = -b = 0, shock density f with f <= f1, continuous at 0, f(0) > 0. For a group of size s in n members,
  mu_n(s) = E iota_t(S),  c0 = f(0) sigma^2 / 2,  q = 1 - s/n.
Claims of the working note a working note checked here:
  (a) kappa' <= mu_n(s) / (c0 q) <= f1 / f(0) for every s, with kappa' = sup_eta (1 - w(eta)/f(0))^+ g(eta/sigma)
      h(eta/sigma), g(x) = E N^2 1{|N| <= x}, h(x) = P(|N| <= x), w the modulus of continuity of f at 0;
  (b) |mu_n(s) / (c0 q) - 1| <= eps(s) = inf_eta [w(eta) + 2 sqrt(3) f1 exp(-s eta^2 / (4 sigma^2))] / f(0);
  (c) the Gaussian case reproduces the closed form c0 q kappa_s of Proposition 56 (prop:isolation-exact);
  (d) the size of 3 / c_star in the Gaussian case at r = 1/16 (the paper's theta threshold).
The mean uses the exact law of the two noise averages (eps_bar_S ~ N(0, sigma^2/s), eps_bar_{N-S} ~ N(0,
sigma^2/(n-s)), independent) and the closed-form conditional expectation over the shock (Rao-Blackwell).
A simulation: evidence, not proof.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

SEED = 20261028
OUT = Path(__file__).resolve().parents[2] / "results"
SIGMA = 0.25


def gauss(tau):
    f = lambda x: norm.pdf(x / tau) / tau
    return dict(name=f"gauss(tau={tau})", F=lambda x: norm.cdf(x / tau), G=lambda x: -tau * norm.pdf(x / tau), f=f,
                f1=f(0.0))


def laplace(scale, loc):
    f = lambda x: np.exp(-np.abs(x - loc) / scale) / (2 * scale)

    def F(x):
        y = (x - loc) / scale
        return np.where(y < 0, 0.5 * np.exp(np.minimum(y, 0)), 1 - 0.5 * np.exp(-np.maximum(y, 0)))

    def G(x):
        y = (x - loc) / scale
        return np.where(y < 0, 0.5 * np.exp(np.minimum(y, 0)) * (x - scale),
                        loc - 0.5 * np.exp(-np.maximum(y, 0)) * (x + scale))
    return dict(name=f"laplace(scale={scale}, loc={loc})", F=F, G=G, f=f, f1=1 / (2 * scale))


def triangle():
    """f = 1 - |x| on [-1, 1]: continuous at a* = 0 with a kink there."""
    f = lambda x: np.maximum(1 - np.abs(x), 0.0)

    def F(x):
        x = np.clip(x, -1, 1)
        return np.where(x <= 0, (1 + x) ** 2 / 2, 1 - (1 - x) ** 2 / 2)

    def G(x):
        x = np.clip(x, -1, 1)
        return np.where(x <= 0, x ** 2 / 2 + x ** 3 / 3 - 1 / 6, -1 / 6 + x ** 2 / 2 - x ** 3 / 3)
    return dict(name="triangle(kink at a*)", F=F, G=G, f=f, f1=1.0)


def uniform(lo, hi):
    """Uniform on [lo, hi] with lo < 0 < hi: continuous at a*, jumps elsewhere, not symmetric."""
    L = hi - lo
    f = lambda x: np.where((x >= lo) & (x <= hi), 1 / L, 0.0)
    F = lambda x: (np.clip(x, lo, hi) - lo) / L
    G = lambda x: (np.clip(x, lo, hi) ** 2 - lo ** 2) / (2 * L)
    return dict(name=f"uniform[{lo}, {hi}]", F=F, G=G, f=f, f1=1 / L)


def modulus(sh, eta):
    u = np.linspace(-eta, eta, 2001)
    return float(np.max(np.abs(sh["f"](u) - sh["f"](0.0))))


def kappa_prime(sh):
    f0 = float(sh["f"](0.0))
    best = 0.0
    for eta in np.geomspace(1e-3, 10, 400):
        x = eta / SIGMA
        g = quad(lambda t: t * t * norm.pdf(t), -x, x)[0]
        h = 2 * norm.cdf(x) - 1
        best = max(best, max(0.0, 1 - modulus(sh, eta) / f0) * g * h)
    return best


def eps_bound(sh, s):
    f0 = float(sh["f"](0.0))
    vals = [(modulus(sh, eta) + 2 * math.sqrt(3) * sh["f1"] * math.exp(-s * eta ** 2 / (4 * SIGMA ** 2))) / f0
            for eta in np.geomspace(1e-3, 10, 300)]
    return min(vals)


def mean_ratio(rng, sh, n, s, draws):
    """mu_n(s) / (c0 q) with its standard error: E[Y | noises] = s int_I |a - a_S| f(a) da."""
    U = rng.normal(0, SIGMA / math.sqrt(s), draws)
    W = rng.normal(0, SIGMA / math.sqrt(n - s), draws)
    aS = -U
    aN = -(s * U + (n - s) * W) / n
    lo, hi = np.minimum(aS, aN), np.maximum(aS, aN)
    mass = sh["F"](hi) - sh["F"](lo)
    first = sh["G"](hi) - sh["G"](lo)
    val = s * np.where(aS <= aN, first - aS * mass, aS * mass - first)
    c0q = float(sh["f"](0.0)) * SIGMA ** 2 / 2 * (1 - s / n)
    return val.mean() / c0q, val.std(ddof=1) / math.sqrt(draws) / c0q


def gaussian_cstar(r):
    m1 = 2 * math.sqrt(2 / math.pi)
    C1 = quad(lambda t: abs(t) ** 3 * math.exp(abs(t)) * norm.pdf(t), -40, 40)[0]
    cB = min(3 / (2 * m1), 3 / (2 * C1), 1.0)
    gamma = math.sqrt(r) / (4 * math.sqrt(2 * math.pi) * (1 + r))
    return cB * gamma, m1, C1, cB


def main():
    rng = np.random.default_rng(SEED)
    n, draws = 400, 400_000
    sizes = [1, 2, 3, 5, 10, 20, 50, 100, 200, 300, 399]
    tau = 1.0
    shocks = [gauss(tau), laplace(0.8, 0.3), triangle(), uniform(-0.3, 1.0)]
    out, lines, ok = {}, [], True
    for sh in shocks:
        kp = kappa_prime(sh)
        upper = sh["f1"] / float(sh["f"](0.0))
        rows = []
        for s in sizes:
            m, se = mean_ratio(rng, sh, n, s, draws)
            eb = eps_bound(sh, s)
            row = dict(s=s, ratio=m, se=se, kappa_prime=kp, upper=upper, eps_bound=eb,
                       a_ok=bool(kp - 4 * se <= m <= upper + 4 * se), b_ok=bool(abs(m - 1) <= eb + 4 * se))
            if sh["name"].startswith("gauss"):
                r = SIGMA ** 2 / tau ** 2
                row["closed_form"] = 2 / (math.sqrt(1 + r / s) + math.sqrt(1 + r / n))
                row["c_ok"] = bool(abs(m - row["closed_form"]) <= 4 * se)
            ok &= row["a_ok"] and row["b_ok"] and row.get("c_ok", True)
            rows.append(row)
        out[sh["name"]] = rows
        lines.append(f"{sh['name']}: f(a*) = {float(sh['f'](0.0)):.4f}, f1 = {sh['f1']:.4f}, kappa' = {kp:.4f}, "
                     f"f1/f(a*) = {upper:.4f}  (n = {n}, sigma = {SIGMA})")
        lines.append(f"  {'s':>4} {'mu/(c0 q)':>10} {'se':>8} {'eps(s)':>8} {'|.-1|<=eps':>10} {'in [k\', f1/f]':>13}"
                     + ("  closed form" if sh["name"].startswith("gauss") else ""))
        for x in rows:
            lines.append(f"  {x['s']:4d} {x['ratio']:10.5f} {x['se']:8.5f} {x['eps_bound']:8.4f} {str(x['b_ok']):>10} "
                         f"{str(x['a_ok']):>13}" + (f"  {x['closed_form']:.5f} ({'ok' if x['c_ok'] else 'MISMATCH'})"
                                                     if "closed_form" in x else ""))
        lines.append("")
    cs, m1, C1, cB = gaussian_cstar(1 / 16)
    out["gaussian_cstar_r_1_16"] = dict(c_star=cs, three_over_c_star=3 / cs, m1=m1, C1=C1, c_B=cB)
    lines.append(f"Gaussian c_star at r = 1/16: m1 = {m1:.4f}, C1 = {C1:.4f}, c_B = {cB:.4f}, c_star = {cs:.6f}, "
                 f"3/c_star = {3 / cs:.1f}")
    lines.append(f"seed {SEED}; {draws} noise draws per cell. ALL CLAIMS {'CONSISTENT' if ok else 'VIOLATED'}. "
                 "A simulation: evidence, not proof.")
    OUT.mkdir(exist_ok=True)
    (OUT / "density.json").write_text(json.dumps(out, indent=1))
    (OUT / "density.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
