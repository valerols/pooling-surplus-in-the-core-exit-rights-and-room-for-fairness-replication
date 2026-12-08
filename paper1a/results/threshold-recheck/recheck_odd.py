r"""recheck_odd.py: the independent numerical falsification attempt for Proposition O (odd n) of the threshold rerun.

Model: standard normal shocks a_t and noise eps_it, zero types, sigma = 1, z_it = a_t + eps_it, s0 = 1/sqrt(2 pi).
For odd n = 2m + 1 and T = floor(theta n^(3/2)), games are drawn and every cut with first side {e} cup S, S a
halving of N \ {e} (e = the last member), is tested for mirroring (|Y_t| <= |R_t| in every market) by brute force.
Reported: the share of games with such a cut (estimated, with its standard error), against the bound of the
proposition exp(-2 theta s0 J_4) sqrt(1 - 2 theta s0 J_2) (a limit, so only its direction is tested); and the
mean of D = sum_t ln(P(kappa_t)/P(kappa_t; d_t)) against the limit bound theta s0 J_4 of Step 5.
Also checked: E[N_U | F] = |U| prod_t P(kappa_t; d_t) against the brute-force count averaged over redraws of the
noise of N \ {e} with F held fixed (the conditioning of Step 2).
Seed: numpy default_rng([20261123, 11, n, k]). Estimated, not a proof.
  python3 paper1a/results/threshold-recheck/recheck_odd.py     # writes recheck_odd.json beside itself
"""
import itertools, json, math, time
from pathlib import Path
import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
S0 = 1 / math.sqrt(2 * math.pi)
P1 = ndtr(1) - ndtr(-1)
J4 = 1 + 4 * (1 / math.sqrt(2 * math.pi) + 1) / P1
J2 = 1.054


def halvings(k):
    cols = np.array(list(itertools.combinations(range(k), k // 2)))
    U = -np.ones((len(cols), k), dtype=np.int8)
    U[np.arange(len(cols))[:, None], cols] = 1
    return U


def P(k, d):
    return ndtr(k - d) - ndtr(-k - d)


def omega(k):
    return np.where(k < 1, 0.5, 2 * (k + 1) * np.exp(-(k - 1) ** 2 / 2) / math.sqrt(2 * math.pi) / P1)


def main():
    t0 = time.time()
    out = dict(rows=[], J4=J4)
    for n, theta, games in [(21, 0.2, 300), (21, 0.4, 300), (23, 0.2, 200), (23, 0.4, 200)]:
        m = (n - 1) // 2
        T = int(math.floor(theta * n ** 1.5))
        U = halvings(2 * m).astype(np.float64)
        rng = np.random.default_rng([20261123, 11, n, int(theta * 10)])
        hits = 0; Ds = []
        for g in range(games):
            a = rng.standard_normal(T)
            eps = rng.standard_normal((n, T))
            z = a[None, :] + eps
            R = z.sum(axis=0)
            Y = U @ z[:2 * m] + z[2 * m][None, :]
            ok = (np.abs(Y) <= np.abs(R)[None, :]).all(axis=1)
            hits += bool(ok.any())
            kap = np.abs(R) / math.sqrt(2 * m); d = z[2 * m] / math.sqrt(2 * m)
            Ds.append(float(np.sum(np.log(P(kap, 0.0) / P(kap, d)))))
        share = hits / games; se = math.sqrt(share * (1 - share) / games)
        bound = math.exp(-2 * theta * S0 * J4) * math.sqrt(max(0.0, 1 - 2 * theta * S0 * J2))
        Dm = float(np.mean(Ds)); Dse = float(np.std(Ds, ddof=1) / math.sqrt(games))
        row = dict(n=n, theta=theta, T=T, games=games, share_with_mirroring_cut=share, se=se,
                   limit_bound=bound, mean_D=Dm, se_D=Dse, limit_bound_D=theta * S0 * J4)
        out["rows"].append(row)
        print(row, flush=True)
    n = 13; m = 6; T = int(math.floor(0.2 * n ** 1.5))
    U = halvings(2 * m).astype(np.float64)
    rng = np.random.default_rng([20261123, 11, 13, 0])
    a = rng.standard_normal(T); epse = rng.standard_normal(T); Ssum = rng.standard_normal(T) * math.sqrt(2 * m)
    counts = []
    for rep in range(4000):
        x = rng.standard_normal((2 * m, T))
        x = x - x.mean(axis=0, keepdims=True) + Ssum[None, :] / (2 * m)
        z = np.vstack([a[None, :] + x, (a + epse)[None, :]])
        R = z.sum(axis=0)
        Y = U @ z[:2 * m] + z[2 * m][None, :]
        counts.append(int((np.abs(Y) <= np.abs(R)[None, :]).all(axis=1).sum()))
    R = (a * n + Ssum + epse); kap = np.abs(R) / math.sqrt(2 * m); d = (a + epse) / math.sqrt(2 * m)
    EN = len(U) * float(np.prod(P(kap, d)))
    c = np.array(counts, dtype=float)
    out["conditioning_check"] = dict(n=n, T=T, reps=4000, mean_count=float(c.mean()),
                                     se=float(c.std(ddof=1) / math.sqrt(len(c))), formula=EN)
    print(out["conditioning_check"], flush=True)
    out["seed"] = "numpy default_rng([20261123, 11, n, 10 theta]) and [20261123, 11, 13, 0]"
    out["status"] = "estimated (simulation), not a proof"
    out["seconds"] = time.time() - t0
    (HERE / "recheck_odd.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
