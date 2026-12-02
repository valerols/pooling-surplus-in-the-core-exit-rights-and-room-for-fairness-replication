r"""thresholdproof_cover_constants.py: first-moment constants of regular covers (note a working note, Section 3,
Proposition C). Paper 1A, threshold rerun. Floating point: every number written here is COMPUTED or ESTIMATED, none is certified.

An (m, r) cover is a family P_1..P_m of coalitions with every member in exactly r of them. It is fully balanced when
every r-subset of {1..m} is the membership pattern of the same number of members. The complements N \ P_j with weights
1/(m - r) are a balanced collection. In the model of Proposition 27 (prop:bracket) (standard normal shocks and noise, zero types), in a
market at scaled distance kappa from balance, all m complements of a fully balanced cover have zero slack with
probability p_m(a kappa), a = a_{m,r} = sqrt((m - r)/r) sqrt((m - 1)/m), where p_m(c) = P(max_j (G_j - Gbar) <= c)
is the function of checks/kway_independent.py. The first-moment constant is
    theta_{m,r} = ln C(m, r) / (s0 J_{m,r}),  J_{m,r} = int ln(1/p_m(a |y|)) dy = A_m / a,  A_m = J_m (m - 1)/sqrt(m),
so theta_{m,r} = [ln C(m, r)/ln m] sqrt((m - r)/(r (m - 1))) theta_m, and theta_{m,1} = theta_m (co-partitions).

What the script does.
 1. J_m: read from results/kway_independent.json for the m of that record (m = 7, 12 and 48 are also recomputed
    and compared), and computed by kway_independent.J for m = 14, 20, 28, 40, 64, 96, 128, 192, 256.
 2. The table theta_{m,r}, the best r for each m, and every (m, r) with theta_{m,r} > theta_7.
 3. The limit: A_inf = 2 int iota (quadrature, in the variable x of thresholdproof_certify_upper.py Part A for x <= 5 and in
    the variable u beyond; compare the certified enclosure of Part A), A_m/m against A_inf,
    and theta_inf = max_rho H(rho) sqrt((1 - rho)/rho)/(s0 A_inf).
 4. A Monte Carlo check of the one-market probability: members with positions a + eps_i, a fully balanced (m, r)
    cover on n members, the shock set so that the grand coalition's net position is kappa sqrt(n); the share of
    draws in which every P_j has net position at most that of the grand coalition, against p_m(a kappa).
    Seeds numpy default_rng([20261122, 1, m, r, index of kappa]); 200,000 draws each. It would detect a wrong
    constant a_{m,r} or a wrong covariance (for example the factor sqrt((m - 1)/m) left out moves p by 3 to 15
    standard errors at these points).
 5. An exact check on small games that the complements of a cover with zero slack are held: n = 6, (m, r) = (4, 2),
    T = 2 markets, games drawn until 200 have all four complements with zero slack at the market split (seed
    default_rng([20261122, 2])); for each, a linear program over all 62 proper coalitions maximizes x(C_j) over the
    core, which must equal v(C_j). Control: 200 games without the condition, where the same maximum exceeds v(C_j)
    for at least one j in most games.
  python checks/thresholdproof_cover_constants.py        # about 1 minute; writes results/threshold/cover_constants.json
"""
import itertools, json, math, sys, time
from pathlib import Path
import numpy as np
from scipy import integrate, optimize, special

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kway_independent as kw

RES = Path(__file__).resolve().parents[2] / "results"
OUT = RES / "threshold"
S0 = kw.S0
MS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 24, 28, 32, 40, 48, 64, 96, 128, 192, 256]
MASTER = 20261122
RECHECK = [7, 12, 48]


def lnC(m, r):
    return math.lgamma(m + 1) - math.lgamma(r + 1) - math.lgamma(m - r + 1)


def a_mr(m, r):
    return math.sqrt((m - r) / r) * math.sqrt((m - 1) / m)


def hz(x):
    return math.sqrt(2 / math.pi) / special.erfcx(x / math.sqrt(2))


def x_of_u(u):
    f = lambda x: hz(x) - x - u
    hi = 1.0
    while f(hi) > 0: hi = 2 * hi + 1
    return optimize.brentq(f, -u - 1.0, hi, xtol=1e-14, rtol=1e-15)


def iota_x(x):
    h = hz(x); u = h - x
    return (-u * (h + x) / 2 - math.log(special.erfcx(x / math.sqrt(2)) / 2)) if x > 5 else (-h * h / 2 - special.log_ndtr(-x))


def A_inf():
    """2 int_0^inf iota(u) du in floating point. For x <= 5 in the variable x (weight D = 1 - h (h - x)); for
    x > 5, where D loses its digits in floating point, in the variable u, with iota(u) by root finding."""
    cuts = [-12, -4, 0, 2, 5]
    left = sum(integrate.quad(lambda x: iota_x(x) * (1 - hz(x) * (hz(x) - x)), a, b, epsabs=0, epsrel=1e-12,
                              limit=400)[0] for a, b in zip(cuts[:-1], cuts[1:]))
    u5 = hz(5.0) - 5.0
    ucuts = [0.0, 1e-9, 1e-7, 1e-5, 1e-3, 1e-2, u5]
    right = sum(integrate.quad(lambda u: iota_x(x_of_u(u)), a, b, epsabs=0, epsrel=1e-11, limit=400)[0]
                for a, b in zip(ucuts[:-1], ucuts[1:]))
    return 2 * (left + right)


def mc_check():
    out = []
    for (m, r, per) in [(4, 2, 40), (5, 2, 24), (6, 3, 12)]:
        pats = list(itertools.combinations(range(m), r)); n = per * len(pats)
        memb = np.zeros((m, n))
        for k, pat in enumerate(pats):
            for j in pat:
                memb[j, k * per:(k + 1) * per] = 1.0
        size = n * r // m
        for idx, kappa in enumerate([0.4, 0.8, 1.5]):
            rng = np.random.default_rng([MASTER, 1, m, r, idx]); draws, hit = 200_000, 0
            for _ in range(20):
                eps = rng.standard_normal((draws // 20, n))
                Rt = kappa * math.sqrt(n)
                a = (Rt - eps.sum(axis=1)) / n
                Z = eps @ memb.T + size * a[:, None]
                hit += int(np.sum(np.all(Z <= Rt, axis=1)))
            p_mc = hit / draws; p = math.exp(kw.ln_p(m, a_mr(m, r) * kappa))
            p_wrong = math.exp(kw.ln_p(m, math.sqrt((m - r) / r) * kappa))
            se = math.sqrt(p * (1 - p) / draws)
            out.append(dict(m=m, r=r, n=n, kappa=kappa, draws=draws, seed=[MASTER, 1, m, r, idx], p_formula=p,
                            p_mc=p_mc, se=se, z=(p_mc - p) / se, z_if_factor_left_out=(p_mc - p_wrong) / se))
    return out


def game_values(z):
    """z: T x n positions. Returns v (dict over bitmasks), the market split x*, V."""
    T, n = z.shape
    pos, neg = np.maximum(z, 0), np.maximum(-z, 0)
    xs = np.zeros(n)
    for t in range(T):
        xs += neg[t] if z[t].sum() > 0 else pos[t]
    v = {}
    for S in range(1, 2 ** n):
        idx = [i for i in range(n) if S >> i & 1]
        v[S] = float(np.minimum(pos[:, idx].sum(axis=1), neg[:, idx].sum(axis=1)).sum())
    return v, xs, v[2 ** n - 1]


def held_check():
    n, m, r, T = 6, 4, 2, 2
    pats = list(itertools.combinations(range(m), r))
    comp = [sum(1 << i for i in range(n) if j not in pats[i]) for j in range(m)]
    rng = np.random.default_rng([MASTER, 2])
    full = 2 ** n - 1

    def max_over_core(v, V, S):
        A = [[-(T_ >> i & 1) for i in range(n)] for T_ in range(1, full)]
        b = [-v[T_] for T_ in range(1, full)]
        res = optimize.linprog([-(S >> i & 1) for i in range(n)], A_ub=A, b_ub=b, A_eq=[[1] * n], b_eq=[V],
                               bounds=[(None, None)] * n, method="highs")
        return -res.fun if res.status == 0 else float("nan")

    def one(want):
        tries = 0
        while True:
            tries += 1
            z = rng.standard_normal((T, 1)) + rng.standard_normal((T, n))
            v, xs, V = game_values(z)
            slack = [sum(xs[i] for i in range(n) if C >> i & 1) - v[C] for C in comp]
            zero = all(abs(s) < 1e-12 for s in slack)
            if zero == want:
                return v, V, tries
    worst, tries_tot = 0.0, 0
    for _ in range(200):
        v, V, tr = one(True); tries_tot += tr
        worst = max(worst, max(abs(max_over_core(v, V, C) - v[C]) for C in comp))
    not_held = 0
    for _ in range(200):
        v, V, _tr = one(False)
        not_held += int(max(max_over_core(v, V, C) - v[C] for C in comp) > 1e-7)
    return dict(n=n, m=m, r=r, T=T, games_with_zero_slack_cover=200, draws_needed=tries_tot,
                largest_abs_gap_max_core_minus_value=worst, tolerance=1e-7, all_held=bool(worst < 1e-7),
                control_games=200, control_games_with_a_complement_not_held=not_held, seed=[MASTER, 2])


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rec = json.loads((RES / "kway_independent.json").read_text())["theta"]
    J, agree = {}, 0.0
    for m in MS:
        if str(m) in rec and m not in RECHECK:
            J[m] = float(rec[str(m)]["J_k"])
        else:
            J[m] = float(kw.J(m))
            if str(m) in rec:
                agree = max(agree, abs(J[m] - rec[str(m)]["J_k"]))
        print(f"  J_{m} = {J[m]:.10f} ({time.time() - t0:.0f} s)", flush=True)
    Ainf = A_inf()
    rows, above = [], []
    th7 = math.log(7) / (S0 * J[7])
    for m in MS:
        A = J[m] * (m - 1) / math.sqrt(m); thm = math.log(m) / (S0 * J[m])
        th = {r: a_mr(m, r) * lnC(m, r) / (S0 * A) for r in range(1, m)}
        rb = max(th, key=th.get)
        rows.append(dict(m=m, J_m=J[m], theta_m=thm, A_m_over_m=A / m, best_r=rb, theta_best=th[rb],
                         theta_r2=th.get(2), theta_by_r={str(r): th[r] for r in th}))
        above += [dict(m=m, r=r, theta=th[r]) for r in th if th[r] > th7]
    Hf = lambda x: -x * math.log(x) - (1 - x) * math.log(1 - x)
    res = optimize.minimize_scalar(lambda rho: -Hf(rho) * math.sqrt((1 - rho) / rho), bounds=(0.01, 0.5),
                                   method="bounded", options={"xatol": 1e-12})
    out = dict(status="computed (floating point) and estimated (Monte Carlo); nothing here is certified",
               agreement_with_kway_record_max_abs_J=agree, theta_7=th7, A_inf=Ainf, rho_star=float(res.x),
               theta_inf=float(-res.fun / (S0 * Ainf)), rows=rows, pairs_above_theta_7=above,
               smallest_m_above_theta_7=min(d["m"] for d in above), mc_check=mc_check(), held_check=held_check(),
               seconds=time.time() - t0)
    (OUT / "cover_constants.json").write_text(json.dumps(out, indent=1))
    print(f"theta_7 = {th7:.6f}; A_inf = {Ainf:.8f}; theta_inf = {out['theta_inf']:.6f} at rho = {out['rho_star']:.4f}")
    for d in rows:
        print(f"  m = {d['m']:3d}  theta_m = {d['theta_m']:.6f}  A_m/m = {d['A_m_over_m']:.6f}  best r = {d['best_r']:2d}  "
              f"theta = {d['theta_best']:.6f}")
    print("MC z-scores:", [round(d["z"], 2) for d in out["mc_check"]],
          "if the factor is left out:", [round(d["z_if_factor_left_out"], 1) for d in out["mc_check"]])
    print("held check:", {k: v for k, v in out["held_check"].items() if k != "seed"})
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
