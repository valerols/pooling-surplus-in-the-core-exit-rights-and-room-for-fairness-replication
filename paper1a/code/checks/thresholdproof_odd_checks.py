r"""thresholdproof_odd_checks.py: numerical checks of Proposition O of a working note (the lower end 0.593
along odd n). Paper 1A, threshold rerun. Floating point and Monte Carlo: evidence, not proof.

Setting: n = 2m + 1 members with positions a_t + eps_it, standard normal shocks and noise, zero types. Member e = n is
put on the first side. U is the set of cuts of the other 2m members into two halves. For u in U,
Y_{u,t} = sum_{i <= 2m} u_i eps_it + z_et, and the cut mirrors the grand coalition in market t when |Y_{u,t}| <= |R_t|.
With kappa_t = |R_t|/sqrt(2m) and d_t = z_et/sqrt(2m): P(mirror | F) = P(kappa_t; d_t) = Pr(|X + d_t| <= kappa_t).

 O1. The two bounds on a shifted window, on 4,000 random points (seed default_rng([20261122, 21])):
     P2(kappa, r; d, d) <= P2(kappa, r) (Anderson), and ln(P(kappa)/P(kappa; d)) <= d^2 omega(kappa) for
     d^2 <= P(1)/1.8, omega = 1/2 below kappa = 1 and 2 (kappa + 1) phi(kappa - 1)/P(1) above. Detects a wrong
     direction or a wrong omega.
 O2. The inequality of the proof on whole games, exactly: n = 9 (70 cuts), T = 8 markets, 300 draws of the
     conditioning variables (seed default_rng([20261122, 22])). E[N | F] and E[N^2 | F] are computed from normal
     rectangle probabilities, and the check is E[N^2 | F]/E[N | F]^2 <= exp(2D) E_{u,u'} exp(Psi(rho)).
     Detects an error in the conditioning (for example a missing shift or a wrong variance).
 O3. Direct simulation: the share of games in which some cut of U mirrors the grand coalition in every market, for
     n = 11, 15, 19 and, for comparison, the halvings of n = 10, 14, 18, at theta = 0.2 and 0.4, T = round(theta n^1.5),
     400 games each (seed default_rng([20261122, 23, n, round(100 theta)])), with Wilson 95 percent intervals, and the
     mean of D = sum_t ln(P(kappa_t)/P(kappa_t; d_t)) against the limit bound theta s0 J_4 of the proof.
     The proposition's lower bound exp(-2 theta s0 J_4) sqrt(1 - 2 theta s0 J_2) is printed beside the shares. A share
     near zero at odd n while the even neighbours are near one would contradict the proposition.
  python checks/thresholdproof_odd_checks.py     # about 20 seconds; writes results/threshold/odd_checks.json
"""
import itertools, json, math, sys, time
from pathlib import Path
import numpy as np
from scipy import integrate, special, stats

OUT = Path(__file__).resolve().parents[2] / "results" / "threshold"
MASTER = 20261122
S0 = 1 / math.sqrt(2 * math.pi)
P1 = math.erf(1 / math.sqrt(2))
phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def Pk(k, d=0.0):
    return special.ndtr(k - d) - special.ndtr(-k - d)


def omega(k):
    return 0.5 if k < 1 else 2 * (k + 1) * phi(k - 1) / P1


def P2(k, r, d):
    """Pr(|X1 + d| <= k, |X2 + d| <= k) for standard normals with correlation r."""
    if r >= 1 - 1e-12: return float(Pk(k, d))
    if r <= -1 + 1e-12: return float(max(0.0, special.ndtr(min(k - d, k + d)) - special.ndtr(max(-k - d, -k + d))))
    mv = stats.multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]])
    lo, hi = -k - d, k - d
    F = lambda a, b: mv.cdf([a, b])
    return float(F(hi, hi) - F(lo, hi) - F(hi, lo) + F(lo, lo))


def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def halvings(nn):
    """All sign vectors of length nn with sum zero, as an array."""
    rows = []
    for S in itertools.combinations(range(nn), nn // 2):
        u = -np.ones(nn); u[list(S)] = 1; rows.append(u)
    return np.array(rows)


def main():
    t0 = time.time(); out = {}
    rng = np.random.default_rng([MASTER, 21]); worst_a, worst_b = -1e9, -1e9
    for _ in range(4000):
        k = float(np.exp(rng.uniform(-3, 1.5))); r = float(rng.uniform(-0.99, 0.99)); d = float(rng.uniform(-0.6, 0.6))
        worst_a = max(worst_a, P2(k, r, d) - P2(k, r, 0.0))
        if d * d <= P1 / 1.8:
            worst_b = max(worst_b, math.log(Pk(k) / Pk(k, d)) - d * d * omega(k))
    out["O1"] = dict(points=4000, max_P2shift_minus_P2=worst_a, max_lnratio_minus_d2omega=worst_b, seed=[MASTER, 21],
                     note="the first maximum may be positive by the error of the bivariate normal routine, about 1e-8")
    n, m, T = 9, 4, 8
    U = halvings(2 * m); G = (U @ U.T) / (2 * m)
    rhos, counts = np.unique(np.round(G, 12), return_counts=True)
    rng = np.random.default_rng([MASTER, 22]); worst = -1e9; rows = 0
    for _ in range(300):
        a = rng.standard_normal(T); eps_e = rng.standard_normal(T); sum_rest = math.sqrt(2 * m) * rng.standard_normal(T)
        R = n * a + sum_rest + eps_e; ze = a + eps_e
        kap = np.abs(R) / math.sqrt(2 * m); d = ze / math.sqrt(2 * m)
        lnP1 = np.log([Pk(k, dd) for k, dd in zip(kap, d)]); lnP0 = np.log([Pk(k) for k in kap])
        D = float(np.sum(lnP0 - lnP1))
        ln_ratio_terms, ln_psi_terms = [], []
        for r in rhos:
            p2s = np.array([P2(k, r, dd) for k, dd in zip(kap, d)]); p20 = np.array([P2(k, r, 0.0) for k in kap])
            if np.any(p2s <= 0):
                ln_ratio_terms.append(-np.inf)
            else:
                ln_ratio_terms.append(float(np.sum(np.log(p2s)) - 2 * np.sum(lnP1)))
            ln_psi_terms.append(float(np.sum(np.log(np.maximum(p20, 1e-300))) - 2 * np.sum(lnP0)))
        wts = counts / counts.sum()
        lhs = math.log(float(np.sum(wts * np.exp(np.array(ln_ratio_terms)))))
        rhs = 2 * D + math.log(float(np.sum(wts * np.exp(np.array(ln_psi_terms)))))
        worst = max(worst, lhs - rhs); rows += 1
    out["O2"] = dict(n=n, T=T, cuts=int(len(U)), draws=rows, max_ln_lhs_minus_ln_rhs=worst, seed=[MASTER, 22])
    J2 = 2 * integrate.quad(lambda k: 2 * k * k * phi(k) ** 2 / Pk(k) ** 2, 0, 12)[0]
    J4 = 1 + 4 * (phi(0) + 1) / P1
    res = []
    for n in [10, 11, 14, 15, 18, 19]:
        odd = n % 2 == 1; mm = n // 2
        U = halvings(2 * mm).astype(np.float32)
        for theta in [0.2, 0.4]:
            T = int(round(theta * n ** 1.5)); games = 400; hit = 0; Ds = []
            rng = np.random.default_rng([MASTER, 23, n, int(round(100 * theta))])
            for _ in range(games):
                a = rng.standard_normal(T); eps = rng.standard_normal((n, T))
                z = a[None, :] + eps; R = z.sum(axis=0)
                Y = U @ z[:2 * mm].astype(np.float32)
                if odd:
                    Y = Y + z[-1][None, :].astype(np.float32)
                    kap = np.abs(R) / math.sqrt(2 * mm); d = z[-1] / math.sqrt(2 * mm)
                    Ds.append(float(np.sum(np.log(Pk(kap) / Pk(kap, d)))))
                hit += int(np.any(np.all(np.abs(Y) <= np.abs(R)[None, :], axis=1)))
            row = dict(n=n, theta=theta, T=T, games=games, cuts=int(len(U)), share_with_mirroring_cut=hit / games,
                       wilson95=wilson(hit, games), seed=[MASTER, 23, n, int(round(100 * theta))])
            if odd:
                row.update(mean_D=float(np.mean(Ds)), se_D=float(np.std(Ds, ddof=1) / math.sqrt(games)),
                           limit_bound_theta_s0_J4=theta * S0 * J4,
                           proposition_lower_bound=math.exp(-2 * theta * S0 * J4) * math.sqrt(1 - 2 * theta * S0 * J2))
            else:
                row.update(prop_bracket_lower_bound=math.sqrt(1 - 2 * theta * S0 * J2))
            res.append(row)
            print(row, flush=True)
    out["O3"] = res; out["J_2"] = J2; out["J_4"] = J4; out["seconds"] = time.time() - t0
    (OUT / "odd_checks.json").write_text(json.dumps(out, indent=1))
    print("O1", out["O1"]); print("O2", out["O2"]); print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
