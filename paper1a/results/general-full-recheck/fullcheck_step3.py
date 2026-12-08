"""fullcheck_step3.py: Monte Carlo test of Steps 2 and 3 of the proof of Theorem 15 (thm:gen-floor) (recheck part 1 (i)).

For a coalition S of size s in one market of the model (fullcheck_models.py), the proof claims
  E Ytilde(S) >= L_t = f_0 s E[Delta^2]/4 >= L_min = f_0 sigma_0^2 (n - s)/(4n),
  E Ytilde(S)^2 <= f_1 C_4^{3/4} s^2 (E Delta^2)^{3/2}/3,
with Ytilde(S) = |Z(S)| 1{Z(S) Z(N) < 0} 1{H} for the active pair (1, 2). E Delta^2 is computed exactly from the types
and the noise variance (Lemma 30 (lem:distance), Step 1). The estimates are means over B simulated markets, with their Monte
Carlo standard errors. Master seed 20261201; cell (model, n, s, rep) uses default_rng([MASTER, 2, model index, n, s]),
the types from default_rng([MASTER, 2, 99, n]).
What it would detect: a mean below L_t by more than a few standard errors (a wrong constant in Step 2 or 3), or a
second moment above its bound.
Usage: python3 fullcheck_step3.py <output.json>
"""
import json
import sys
import time

import numpy as np

from fullcheck_common import MASTER
from fullcheck_models import C4, constants

MODELS = ["K3", "K3low", "K2prod"]


def cell(model, n, s, B=400000, ell=2.0, base=0.2, h=0.1, hb=0.02):
    shift = 0.8 if model == "K3low" else 0.0
    cst = constants(model, hb=hb, shift=shift)
    trng = np.random.default_rng([MASTER, 2, 99, n])
    beta = trng.uniform(-hb, hb, size=(n, 3))
    b = beta[:, 0] - beta[:, 1]
    seed = [MASTER, 2, MODELS.index(model), n, s]
    rng = np.random.default_rng(seed)
    tot1 = tot2 = 0.0
    sq1 = 0.0
    hold_share = 0.0
    done = 0
    while done < B:
        m = min(100000, B - done)
        G = rng.uniform(0, ell, size=(m, 3))
        G[:, 2] -= shift
        u = rng.uniform(-h, h, size=(m, n, 3))
        y = base + G[:, None, :] + beta[None, :, :] + u
        yN = y.sum(axis=1)
        if model == "K2prod":
            hold = np.ones(m, bool)
        else:
            hold = yN[:, 2] > np.minimum(yN[:, 0], yN[:, 1])
        z = y[:, :, 0] - y[:, :, 1]
        ZS = z[:, :s].sum(axis=1)
        ZN = z.sum(axis=1)
        Yt = np.abs(ZS) * (ZS * ZN < 0) * hold
        tot1 += Yt.sum(); sq1 += (Yt ** 2).sum(); tot2 += (Yt ** 4).sum()
        hold_share += hold.sum()
        done += m
    mean = tot1 / B
    m2 = sq1 / B
    se1 = np.sqrt((m2 - mean ** 2) / B)
    se2 = np.sqrt((tot2 / B - m2 ** 2) / B)
    sig2 = cst["sigma0"] ** 2
    db = b[:s].mean() - b.mean()
    EDelta2 = db ** 2 + sig2 * (n - s) / (n * s)
    Lt = cst["f0"] * s * EDelta2 / 4
    Lmin = cst["f0"] * sig2 * (n - s) / (4 * n)
    U2 = cst["f1"] * C4 ** 0.75 * s ** 2 * EDelta2 ** 1.5 / 3
    return dict(model=model, n=n, s=s, B=B, seed=seed, mean=mean, se=se1, Lt=Lt, Lmin=Lmin,
                mean_over_Lt=mean / Lt, z_vs_Lt=(mean - Lt) / se1, second=m2, se_second=se2, U2=U2,
                second_over_U2=m2 / U2, H_share=hold_share / B, f0=cst["f0"], a_f=cst["a_f"])


if __name__ == "__main__":
    t0 = time.time()
    out = []
    for model in MODELS:
        for n in (8, 20):
            for s in sorted({1, n // 2, n - 1}):
                r = cell(model, n, s)
                out.append(r)
                print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()
                                  if k not in ("seed",)}), flush=True)
    with open(sys.argv[1], "w") as f:
        json.dump(dict(script="fullcheck_step3.py", master=MASTER, seconds=round(time.time() - t0, 1), cells=out), f,
                  indent=1)
