"""Independent recheck for the independent check of a working note (recheckor's own code).

Master seed 7122026; every generator is numpy.random.default_rng([7122026, part, i, j]) or
random.Random(7122026 * 1000 + part * 100 + i). Writes recheck.json next to this file.
Run: python3 recheck.py   (from any folder; under ten minutes).
"""
import itertools, json, math, os, random, sys, time
from fractions import Fraction as Fr
import numpy as np
from scipy.stats import norm
from scipy import integrate

MASTER = 7122026
OUT = {"script": "recheck.py", "master_seed": MASTER}
t0 = time.time()

def values_exact(Z):
    """Z: list of member position tuples (one entry per market). v(S) for every bitmask S, as Fractions."""
    n, T = len(Z), len(Z[0])
    v = {}
    for S in range(1 << n):
        tot = Fr(0)
        for t in range(T):
            sp = sum(Fr(max(Z[i][t], 0)) for i in range(n) if S >> i & 1)
            dm = sum(Fr(max(-Z[i][t], 0)) for i in range(n) if S >> i & 1)
            tot += min(sp, dm)
        v[S] = tot
    return v

def side(S, n):
    k = bin(S).count("1")
    return min(k, n - k)

def analyse(v, p, n, s):
    full = (1 << n) - 1
    V = v[full]
    rat = {}
    for S in range(1, full):
        if side(S, n) > s:
            continue
        pS = sum(p[i] for i in range(n) if S >> i & 1)
        M = V - v[full ^ S]
        if pS > M:
            rat[S] = (M - v[S]) / (pS - v[S])
    U = min([Fr(1)] + list(rat.values()))
    att = [S for S, r in rat.items() if r == U] if U < 1 else []
    return U, att, rat

def need_sorted(S, w, n):
    ins = [w[i] for i in range(n) if S >> i & 1]
    out = [w[i] for i in range(n) if not S >> i & 1]
    return min(ins) >= max(out)

def members(S, n):
    return [i + 1 for i in range(n) if S >> i & 1]

ex = []
for name, Z, w, s in [
    ("4(a)", [(-3, 3), (-2, 3), (3, -1), (1, -2)], [4, 3, 2, 1], 1),
    ("4(b)", [(-3, 3), (3, -2), (1, 1), (2, -3)], [2, 2, 1, 1], 2),
    ("4(c)", [(1,), (-1,), (0,)], [2, 2, 1], 1)]:
    n = len(Z)
    v = values_exact(Z)
    V = v[(1 << n) - 1]
    W = sum(w)
    p = [V * Fr(wi, W) for wi in w]
    U, att, rat = analyse(v, p, n, s)
    Usort = min([Fr(1)] + [r for S, r in rat.items() if need_sorted(S, w, n)])
    caps = [V - v[((1 << n) - 1) ^ (1 << i)] for i in range(n)]
    ex.append({"example": name, "V": str(V), "p": [str(x) for x in p], "caps": [str(x) for x in caps],
               "U_s": str(U), "attaining": [members(S, n) for S in att],
               "attaining_need_sorted": [need_sorted(S, w, n) for S in att], "U_s_sort": str(Usort),
               "all_ratios": {str(members(S, n)): str(r) for S, r in sorted(rat.items())}})
OUT["R1_examples"] = ex

cnt = dict(cases=0, below_one=0, phi_positive=0, attain_mismatch=0, X_violations=0, n_minus_1_attains=0,
           interchangeable_unsorted=0, needs_cases_below_one=0, needs_cases_some_unsorted=0)
for rep in range(600):
    rr = random.Random(MASTER * 1000 + 200 + rep)
    n = rr.choice([3, 4, 5]); T = rr.choice([1, 2, 3])
    if rep % 3 == 0:
        base = [tuple(rr.randint(-3, 3) for _ in range(T)) for _ in range(n - 1)]
        Z = base + [base[0]]
    else:
        Z = [tuple(rr.randint(-3, 3) for _ in range(T)) for _ in range(n)]
    v = values_exact(Z)
    full = (1 << n) - 1
    V = v[full]
    if V == 0:
        continue
    w = [rr.randint(1, 4) for _ in range(n)]
    W = sum(w)
    p = [V * Fr(wi, W) for wi in w]
    for s in range(1, n // 2 + 1):
        cnt["cases"] += 1
        U, att, rat = analyse(v, p, n, s)
        S_s = [S for S in range(1, full) if side(S, n) <= s]
        phi = {S: U * sum(p[i] for i in range(n) if S >> i & 1) + (1 - U) * v[S] + v[full ^ S] - V for S in S_s}
        if max(phi.values()) > 0:
            cnt["phi_positive"] += 1
        if U < 1:
            cnt["below_one"] += 1; cnt["needs_cases_below_one"] += 1
            M = lambda S: V - v[full ^ S]
            char = [S for S in S_s if phi[S] == 0 and sum(p[i] for i in range(n) if S >> i & 1) > M(S)]
            if sorted(char) != sorted(att):
                cnt["attain_mismatch"] += 1
            if any(bin(S).count("1") == n - 1 for S in att):
                cnt["n_minus_1_attains"] += 1
            if any(not need_sorted(S, w, n) for S in att):
                cnt["needs_cases_some_unsorted"] += 1
            for A in att:
                for i in range(n):
                    for j in range(n):
                        if A >> i & 1 and not A >> j & 1:
                            A2 = A ^ (1 << i) ^ (1 << j)
                            lhs = U * (p[j] - p[i])
                            rhs = (1 - U) * (v[A] - v[A2]) + v[full ^ A] - v[full ^ A2]
                            if lhs > rhs:
                                cnt["X_violations"] += 1
                            if rep % 3 == 0 and {i, j} == {0, n - 1} and p[j] > p[i] and U > 0:
                                cnt["interchangeable_unsorted"] += 1
OUT["R2_random_exact_games"] = {"design": "600 draws, n in {3,4,5}, T in {1,2,3}, positions uniform on -3..3, every "
                                "third game with members 1 and n identical; needs weights uniform on 1..4; all s; games "
                                "with V = 0 skipped", **cnt}

m = [integrate.quad(lambda x, k=k: x ** k * norm.pdf(x), 1, 2, epsabs=1e-15, epsrel=1e-14)[0] for k in range(3)]
kappa2 = 2 * (m[0] * m[2] - m[1] ** 2)
m0 = norm.cdf(2) - norm.cdf(1); m1 = norm.pdf(1) - norm.pdf(2); m2 = m0 + norm.pdf(1) - 2 * norm.pdf(2)
kappa2_cf = 2 * (m0 * m2 - m1 ** 2)
const = {"kappa2_quadrature": kappa2, "kappa2_closed_form": kappa2_cf, "by_tau": []}
for tau in [1 / 16, 1.0, 4.0]:
    qa = norm.cdf(math.sqrt(tau)) - norm.cdf(math.sqrt(tau) / 2)
    const["by_tau"].append({"tau": tau, "q_a": qa, "sigma_min_sq": tau * kappa2 * qa / 2,
                            "sigma_0_sq": tau * kappa2 * qa * norm.cdf(-1) ** 2,
                            "rho_3": 8 * tau ** 1.5 / math.sqrt(math.pi),
                            "rho_3_direct": 2 * math.sqrt(2 / math.pi) * (2 * tau) ** 1.5})
const["gamma_s_constant"] = 2 * 3 * 4 * 2
OUT["R3_constants"] = const

tau = 1.0; qa = norm.cdf(1) - norm.cdf(0.5); smin = math.sqrt(tau * kappa2 * qa / 2); rho3 = 8 / math.sqrt(math.pi)
bound = []
for k in range(3, 16):
    n = 10.0 ** k; T = n ** 1.5
    best, bm = 1.0, 1
    mm = 2
    while mm <= min(n, 10 ** 6):
        x = (mm - 1) / (n - 1)
        rho = x / (2 - x)
        q = 2 * rho * math.sqrt(T * (1 + tau)) / (smin * math.sqrt(2 * math.pi)) + 1.12 * rho3 / (smin ** 3 * math.sqrt(T)) + 1 / T
        b = 1 / mm + (mm - 1) * q
        if b < best:
            best, bm = b, mm
        mm = mm + 1 if mm < 1000 else int(mm * 1.01) + 1
    bound.append({"n": "1e%d" % k, "bound": round(best, 4), "m": bm})
OUT["R4_theorem9_bound"] = bound

def vt(zS):
    """zS: array (..., members) of positions in one market per row -> min(supply, demand)."""
    return np.minimum(np.clip(zS, 0, None).sum(-1), np.clip(-zS, 0, None).sum(-1))

mc = []
for ti, tau in enumerate([1 / 16, 1.0]):
    for ni, (n, a) in enumerate([(8, 1), (8, 3), (8, 6), (20, 1), (20, 10), (20, 18)]):
        rng = np.random.default_rng([MASTER, 1, ti, ni])
        K = 200000
        z = rng.normal(0, 1, (K, 1)) + rng.normal(0, math.sqrt(tau), (K, n))
        A = list(range(a)); i = 0; j = a
        A2 = [k for k in A if k != i] + [j]
        NA = [k for k in range(n) if k not in A]; NA2 = [k for k in range(n) if k not in A2]
        dA = vt(z[:, A]) - vt(z[:, A2]); dN = vt(z[:, NA]) - vt(z[:, NA2])
        e = np.abs(z[:, i] - z[:, j])
        qa = norm.cdf(math.sqrt(tau)) - norm.cdf(math.sqrt(tau) / 2)
        s0 = tau * kappa2 * qa * norm.cdf(-1) ** 2; r3 = 8 * tau ** 1.5 / math.sqrt(math.pi)
        for c in [0.1, 0.5, 1.0]:
            Y = (1 - c) * dA + dN
            mc.append({"tau": tau, "n": n, "|A|": a, "c": c, "EY2": float(np.mean(Y ** 2)),
                       "EY2_se": float(np.std(Y ** 2) / math.sqrt(K)), "bound_c2_sigma0_sq": c * c * s0,
                       "E|Y|^3": float(np.mean(np.abs(Y) ** 3)), "bound_8rho3": 8 * r3,
                       "mean_Y": float(np.mean(Y)), "mean_Y_se": float(np.std(Y) / math.sqrt(K)),
                       "max_|dA|-|e|": float(np.max(np.abs(dA) - e)), "max_|dN|-|e|": float(np.max(np.abs(dN) - e))})
OUT["R5_lemma9a_b"] = mc
sym = []
for rep in range(4):
    rng = np.random.default_rng([MASTER, 6, rep])
    n, a, tau, K = 20, 18, 1 / 16, 1000000
    z = rng.normal(0, 1, (K, 1)) + rng.normal(0, math.sqrt(tau), (K, n))
    A = list(range(a)); A2 = list(range(1, a)) + [a]
    NA = [k for k in range(n) if k not in A]; NA2 = [k for k in range(n) if k not in A2]
    Y = 0.9 * (vt(z[:, A]) - vt(z[:, A2])) + vt(z[:, NA]) - vt(z[:, NA2])
    sym.append({"rep": rep, "markets": K, "mean_Y": float(Y.mean()), "se": float(Y.std() / math.sqrt(K))})
OUT["R5b_symmetry_recheck_n20_A18_c0.1"] = sym

tails = []
for li, law in enumerate(["normal", "zero", "cauchy"]):
    for (n, q, T, tau) in [(10, 3, 50, 1.0), (10, 5, 50, 0.25), (6, 1, 20, 1.0)]:
        rng = np.random.default_rng([MASTER, 2, li, n * 100 + q])
        K = 40000
        if law == "normal":
            a = rng.normal(0, 1, (K, T, 1))
        elif law == "zero":
            a = np.zeros((K, T, 1))
        else:
            a = rng.standard_cauchy((K, T, 1))
        z = a + rng.normal(0, math.sqrt(tau), (K, T, n))
        Q = list(range(q)); Q2 = list(range(1, q)) + [q]
        X = (vt(z[:, :, Q]) - vt(z[:, :, Q2])).sum(-1)
        sd = math.sqrt(2 * tau * T)
        for mult in [1.0, 2.0, 3.0]:
            x = mult * sd
            tails.append({"law": law, "n": n, "|Q|": q, "T": T, "tau": tau, "x_over_sqrt_2tauT": mult,
                          "share_above": float(np.mean(np.abs(X) > x)), "bound": 2 * math.exp(-x * x / (4 * tau * T)),
                          "games": K})
OUT["R6_lemma5_tails"] = tails

def caps_all(z):
    """z: (games, T, n) -> caps M_i = V - v(N \\ i), and V."""
    sp = np.clip(z, 0, None); dm = np.clip(-z, 0, None)
    Sp = sp.sum(-1, keepdims=True); Dm = dm.sum(-1, keepdims=True)
    VN = np.minimum(Sp, Dm)[..., 0].sum(-1)
    vmi = np.minimum(Sp - sp, Dm - dm).sum(1)
    return VN[:, None] - vmi, VN

partc = []
for ci, (n, T, games) in enumerate([(20, 20, 400), (20, 2000, 400), (40, 80, 400), (40, 8000, 200), (20, 268, 400)]):
    rng = np.random.default_rng([MASTER, 3, ci])
    w = 2 - np.arange(n) / (n - 1)
    hits = 0; zero = 0; done = 0
    for b in range(0, games, 50):
        z = rng.normal(0, 1, (50, T, 1)) + rng.normal(0, 1, (50, T, n))
        M, V = caps_all(z)
        p = V[:, None] * w[None, :] / w.sum()
        over = p > M + 1e-9 * np.maximum(V[:, None], 1)
        ratio = np.where(over, M / np.where(p > 0, p, 1), np.inf)
        for g in range(50):
            if not over[g].any():
                continue
            r = ratio[g]; best = r.min()
            att = np.where(r <= best + 1e-9)[0]
            hits += int(0 in att and len(att) == 1) if True else 0
            zero += int(best <= 1e-9)
        done += 50
    partc.append({"n": n, "T": T, "games": done, "neediest_attains": hits, "U1_zero": zero})
OUT["R7_partC_cells"] = partc

def partB(wname, w, theta, s_list, games, idx):
    n = len(w); T = int(round(theta * n ** 1.5)); full = (1 << n) - 1
    masks = np.array([[S >> i & 1 for i in range(n)] for S in range(1 << n)], dtype=float)
    sizes = masks.sum(1); sides = np.minimum(sizes, n - sizes)
    wn = np.array(w, float); g = wn / wn.mean() - 1
    sortedQ = np.array([True] + [masks[S][masks[S] > 0].size > 0 and (wn[masks[S] > 0].min() >= (wn[masks[S] == 0].max() if (masks[S] == 0).any() else -1)) for S in range(1, 1 << n)])
    rng = np.random.default_rng([MASTER, 4, idx])
    res = {s: 0 for s in s_list}; valid = {s: 0 for s in s_list}
    for gme in range(games):
        z = rng.normal(0, 1, (T, 1)) + rng.normal(0, 1, (T, n))
        sp = np.clip(z, 0, None); dm = np.clip(-z, 0, None)
        v = np.minimum(sp @ masks.T, dm @ masks.T).sum(0)
        V = v[full]
        p = V * wn / wn.sum(); pS = masks @ p
        M = V - v[full ^ np.arange(1 << n)]
        D = pS - M
        for s in s_list:
            ok = (sides <= s) & (np.arange(1 << n) > 0) & (np.arange(1 << n) < full) & (D > 1e-9 * V)
            if not ok.any():
                continue
            R = np.where(ok, (M - v) / np.where(ok, pS - v, 1), np.inf)
            U = R.min()
            if U >= 1 - 1e-12:
                continue
            valid[s] += 1
            att = np.where(R <= U + 1e-9 * max(U, 1e-300) + 1e-12)[0]
            res[s] += int(all(sortedQ[a] for a in att))
    return {"weights": wname, "theta": theta, "T": T, "games": games,
            "need_sorted_share": {str(s): "%d/%d" % (res[s], valid[s]) for s in s_list}}

n = 10
partb = [partB("equally spaced 1..2", list(2 - np.arange(n) / (n - 1)), 3, [1, 2, 3, 5], 200, 0),
         partB("two levels, half of weight 2", [2] * 5 + [1] * 5, 3, [1, 2, 3, 5], 200, 1),
         partB("three levels 3, 2, 1", [3, 3, 3, 2, 2, 2, 1, 1, 1, 1], 3, [1, 2, 3, 5], 200, 2)]
OUT["R8_partB_cells"] = partb

def h(t, tau):
    return 0.0 if t == 0 else t * (math.sqrt(1 + tau) - math.sqrt(1 + tau / t)) / math.sqrt(2 * math.pi)
lim = {"cases": 0, "min_Ubar_over_u": float("inf"), "violations": 0}
for tau in [1 / 16, 1.0, 4.0]:
    beta = math.sqrt(1 + tau) - 1
    for pi_, prof in enumerate(["uniform13", "two", "spaced", "uniform110"]):
        for n in [8, 12, 50, 400]:
            rng = np.random.default_rng([MASTER, 5, pi_, n])
            if prof == "uniform13": w = rng.uniform(1, 3, n)
            elif prof == "uniform110": w = rng.uniform(1, 10, n)
            elif prof == "two": w = np.array([2.0] * (n // 3) + [1.0] * (n - n // 3))
            else: w = 2 - np.arange(n) / (n - 1)
            omega = w.max() / w.min(); g = np.sort(w / w.mean() - 1)[::-1]
            vbar = h(n, tau) / n
            phi = lambda t: t * vbar - h(t, tau)
            Nt = lambda t: h(n, tau) - h(t, tau) - h(n - t, tau)
            for s in range(1, n // 2 + 1):
                terms = [1.0]
                for t in range(1, s + 1):
                    Sp = g[:t].sum(); Sm = -g[::-1][:t].sum()
                    if vbar * Sp > phi(n - t): terms.append(Nt(t) / (phi(t) + vbar * Sp))
                    if vbar * Sm > phi(t): terms.append(Nt(t) / (phi(n - t) + vbar * Sm))
                Ub = min(terms)
                us = 1 / (math.sqrt(1 + tau) * (1 + 2 * beta * (omega - 1) * s / tau))
                lim["cases"] += 1
                lim["min_Ubar_over_u"] = min(lim["min_Ubar_over_u"], Ub / us)
                lim["violations"] += int(Ub < us * (1 - 1e-12))
OUT["R9_limit_lower_bound"] = lim
OUT["seconds"] = round(time.time() - t0, 1)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "recheck.json"), "w") as f:
    json.dump(OUT, f, indent=1)
print(json.dumps(OUT, indent=1)[:200000])
