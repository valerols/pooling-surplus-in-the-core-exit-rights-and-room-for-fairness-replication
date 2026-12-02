"""Any-shape: do the threshold constants survive non-normal noise? Numerical checks.

Three checks, looking for errors in the universality claims of a working note.

A. The mirroring kernel. For a halving u of n members, W/(sigma sqrt n) with W = sum_i u_i eps_i is a sum of n/2
   iid standardized differences. P_n(kappa) = Pr(|W| <= sigma sqrt n kappa) is computed by characteristic-function
   inversion (deterministic quadrature, no randomness) for uniform, Laplace and centred exponential noise, and
   compared with the normal P(kappa) = 2 Phi(kappa) - 1, including the relative error at small kappa (the local
   regime the proofs need). What it would detect: if the per-market kernel did not converge to the normal one with a
   relative error that is uniform in kappa, the first-moment constant ln 2/(s0 J_1) could not be universal, and the
   printed ratios here would not tend to 1.

B. The first-moment integral. J_1^(n) = 2 int_0^Y ln(1/P_n(v)) dv for the same laws, against the Gaussian J_1
   computed by the same quadrature (the certified value of the paper is between 2.92 and 2.93; the paper's enclosure
   for theta_low = ln 2/(s0 J_1) is [0.593825, 0.593851] at s0 = 1/sqrt(2 pi), so J_1 in [2.9257, 2.9259]).
   What it would detect: a law-dependent limit of the first-moment exponent.

C. Existence of mirroring halvings in simulated games (estimated). n = 20, all 184,756 halvings enumerated, T =
   ceil(theta n^(3/2)) markets, standard normal shocks, types zero, noise normal / uniform / Laplace / centred
   exponential with unit variance. Shares of games with a halving that mirrors the grand coalition in every market,
   with Wilson 95 percent intervals. What it would detect: a shift of the finite-size transition with the noise law
   at fixed s0, which universality forbids in the limit.

Master seed 20261124 (check C only; checks A and B are deterministic quadrature). Seed of game g in a cell:
default_rng([20261124, law index (normal 0, uniform 1, laplace 2, cexp 3), round(10 theta), g]). (Until the independent check
 the law entered through Python's salted str hash, so the first run of check C was not reproducible.)
Runtime: about two minutes. Not a certificate: floating point throughout.
"""
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad

MASTER = 20261124

def cf_normal(t):
    return np.exp(-0.5 * t * t)

def cf_uniform(t):
    s = np.sqrt(3.0) * t
    out = np.ones_like(s)
    nz = np.abs(s) > 1e-8
    out[nz] = np.sin(s[nz]) / s[nz]
    small = ~nz
    out[small] = 1.0 - s[small] ** 2 / 6.0
    return out

def cf_laplace(t):
    return 1.0 / (1.0 + 0.5 * t * t)

def cf_exp_abs2(t):
    return 1.0 / (1.0 + t * t)

LAWS = {
    "normal": lambda t: cf_normal(t) ** 2,
    "uniform": lambda t: cf_uniform(t) ** 2,
    "laplace": lambda t: cf_laplace(t) ** 2,
    "cexp": cf_exp_abs2,
}

def P_n(kappa, n, abs2):
    """Pr(|W| <= sigma sqrt(n) kappa) for W = sum_i u_i eps_i over a halving of n members, by cf inversion.
    cf of W/(sigma sqrt n) is |phi(t/sqrt n)|^n = abs2(t/sqrt n)^(n/2). P = (2/pi) int_0^inf sin(kappa t)/t cf dt."""
    def integrand(t):
        return np.sin(kappa * t) / t * abs2(t / np.sqrt(n)) ** (n / 2.0)
    val = 0.0
    pieces = [0.0, 5.0, 20.0, 60.0, 200.0]
    for a, b in zip(pieces[:-1], pieces[1:]):
        v, _ = quad(integrand, a, b, limit=400)
        val += v
    return 2.0 / np.pi * val

def P_gauss(kappa):
    return 2.0 * ndtr(kappa) - 1.0

def check_A():
    print("=" * 76)
    print("A. mirroring kernel P_n(kappa) against the normal P(kappa): ratios P_n/P")
    kappas = [0.01, 0.05, 0.2, 0.5, 1.0, 2.0]
    for law, abs2 in LAWS.items():
        if law == "normal":
            continue
        for n in (16, 64, 256, 1024):
            ratios = [P_n(k, n, abs2) / P_gauss(k) for k in kappas]
            print(f"  {law:8s} n={n:5d}  " + "  ".join(f"{r:8.5f}" for r in ratios))
    print("  (columns: kappa = " + ", ".join(str(k) for k in kappas) + "; 1.00000 = normal value)")

def J1_n(n, abs2, Y=8.0):
    def f(v):
        p = P_n(v, n, abs2)
        p = min(max(p, 1e-300), 1.0)
        return np.log(1.0 / p)
    v1, _ = quad(f, 1e-6, 0.05, limit=200)
    v0 = f(1e-6) * 1e-6
    v2, _ = quad(f, 0.05, 1.0, limit=200)
    v3, _ = quad(f, 1.0, Y, limit=200)
    return 2.0 * (v0 + v1 + v2 + v3)

def check_B():
    print("=" * 76)
    print("B. first-moment integral J_1^(n) = 2 int ln(1/P_n), against the Gaussian J_1")
    jg = J1_n(4096, LAWS["normal"])
    print(f"  gaussian quadrature value of J_1: {jg:.5f}  (paper's certified J_1 is in [2.9257, 2.9259])")
    for law, abs2 in LAWS.items():
        if law == "normal":
            continue
        vals = [(n, J1_n(n, abs2)) for n in (16, 64, 256, 1024)]
        print(f"  {law:8s} " + "  ".join(f"J1({n})={v:.5f}" for n, v in vals))

def check_C():
    print("=" * 76)
    print("C. simulated existence of a mirroring halving, n = 20 (estimated; one point per cell)")
    n = 20
    from itertools import combinations
    members = np.arange(n)
    cuts = np.array([[1 if i in S else -1 for i in members]
                     for S in combinations(range(n), n // 2) if 0 in S], dtype=np.int8)
    rng_master = np.random.default_rng([MASTER])
    games = 400
    thetas = [0.3, 0.5, 0.7]
    noises = ["normal", "uniform", "laplace", "cexp"]
    LAW_INDEX = {"normal": 0, "uniform": 1, "laplace": 2, "cexp": 3}
    print(f"  cuts enumerated: {len(cuts)}; games per cell: {games}; Wilson 95 pct intervals")
    for law in noises:
        row = []
        for th in thetas:
            T = int(np.ceil(th * n ** 1.5))
            hits = 0
            for g in range(games):
                rng = np.random.default_rng([MASTER, LAW_INDEX[law], int(round(th * 10)), g])
                a = rng.standard_normal(T)
                if law == "normal":
                    eps = rng.standard_normal((T, n))
                elif law == "uniform":
                    eps = rng.uniform(-np.sqrt(3), np.sqrt(3), (T, n))
                elif law == "laplace":
                    eps = rng.laplace(0.0, 1 / np.sqrt(2), (T, n))
                else:
                    eps = rng.exponential(1.0, (T, n)) - 1.0
                R = n * a + eps.sum(axis=1)
                W = eps @ cuts.T
                ok = (np.abs(W) <= np.abs(R)[:, None]).all(axis=0)
                hits += bool(ok.any())
            p = hits / games
            z = 1.96
            den = 1 + z * z / games
            ctr = (p + z * z / (2 * games)) / den
            hw = z * np.sqrt(p * (1 - p) / games + z * z / (4 * games * games)) / den
            row.append(f"theta={th}: {p:.3f} [{max(0,ctr-hw):.3f},{min(1,ctr+hw):.3f}]")
        print(f"  {law:8s} " + " | ".join(row))

if __name__ == "__main__":
    check_A()
    check_B()
    check_C()
