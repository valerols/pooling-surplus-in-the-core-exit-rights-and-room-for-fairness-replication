"""Recheck recheck (Part II of a working note): Lemma 8, (10.1)-(10.2), (11.1), Step 4, the events of
Theorem S, a rerun of the author's check P3 with a seed of my own, and a small replicate of P4.

Own code. Master seed 20261208; every draw uses numpy.random.default_rng([20261208, part, cell, replicate]).
Slacks are computed from the definition of the market game at price gap one (v_t(S) = min{supply, demand} of S,
market split x*_it = z_it^+ when the grand coalition is short, u_t < 0, and z_it^- when it is long), not from (10.1),
except in G2 where (10.1) is the object and G1 has tested it. Output: games.json next to this file.
"""
import json, math, os, sys, time
import numpy as np
from scipy.special import ndtr

MASTER = 20261208
HERE = os.path.dirname(os.path.abspath(__file__))
S2P = math.sqrt(2 * math.pi)
def rng(*k): return np.random.default_rng([MASTER, *k])
def psi(y): return np.exp(-y * y / 2) / S2P - y * ndtr(-y)
def f(s, n, tau, y):
    sg = math.sqrt(tau * s * (1 - s / n)); return sg * psi(y / sg)
def wfun(n, s, tau): return math.sqrt(tau * n * s / (n - s))

def positions(g, T, n, tau):
    a = g.normal(size=T); eps = g.normal(0, math.sqrt(tau), (T, n))
    return a[:, None] + eps, a, eps

def eps_prime(a, eps, tau):
    n = eps.shape[1]; eb = eps.mean(1)
    m = (tau / n * a - eb) / math.sqrt(1 + tau / n)
    return eps - eb[:, None] + m[:, None]

def slack_def(z, members_mask):
    """iota_t(S) from the definition of the market game, S given by a boolean mask over members."""
    u = z.sum(1)
    xs = np.where(u[:, None] < 0, np.maximum(z, 0), np.maximum(-z, 0))
    zs = z[:, members_mask]
    v = np.minimum(np.maximum(zs, 0).sum(1), np.maximum(-zs, 0).sum(1))
    return xs[:, members_mask].sum(1) - v

def gain_def(z, k, Qmask_B):
    """Gamma_A of the partition {Q, B minus Q} market by market, from the definition, for the three coalitions
    A, N minus Q and N minus Q' at once (column sums through one matrix product)."""
    n = z.shape[1]
    A = np.zeros(n, bool); A[:k] = True
    Q = np.zeros(n, bool); Q[k:] = Qmask_B
    Qp = np.zeros(n, bool); Qp[k:] = ~Qmask_B
    Mk = np.column_stack([A, ~Q, ~Qp]).astype(float)
    u = z.sum(1); P = np.maximum(z, 0); Nn = np.maximum(-z, 0)
    xs = np.where(u[:, None] < 0, P, Nn)
    sl = xs @ Mk - np.minimum(P @ Mk, Nn @ Mk)
    return sl[:, 0] - sl[:, 1] - sl[:, 2]

out = {"master_seed": MASTER, "seed_rule": "numpy.random.default_rng([20261208, part, cell, replicate])",
       "numpy": np.__version__, "python": sys.version.split()[0]}
t0 = time.time()

g = rng(1, 0); n, tau, T = 7, 0.6, 300_000
z, a, eps = positions(g, T, n, tau)
u = z.sum(1); s = np.sign(u); x = np.abs(u)
ep = eps_prime(a, eps, tau)
C = np.cov(np.column_stack([ep, u]).T)
target = np.diag([tau] * n + [n * (n + tau)])
dev = np.abs(C - target); dev[-1, -1] /= n * (n + tau); dev[:-1, -1] /= math.sqrt(tau * n * (n + tau)); dev[-1, :-1] = dev[:-1, -1]
eta = s[:, None] * ep
errs = []
for trial in range(12):
    Smask = rng(1, 1, trial).random(n) < 0.5
    if Smask.sum() in (0, n): continue
    ss = Smask.sum()
    E = eta[:, Smask].sum(1) - ss / n * eta.sum(1)
    formula = np.maximum(E - (1 - ss / n) * x, 0)
    errs.append(float(np.abs(formula - slack_def(z, ~Smask)).max()))
out["G1"] = dict(n=n, tau=tau, markets=T, cov_largest_normalised_deviation=float(dev.max()),
                 sampling_scale=float(math.sqrt(2 / T)), slack_formula_largest_error=max(errs), coalitions=len(errs))
print("G1", out["G1"], round(time.time() - t0, 1), flush=True)

def one_game(g, n, k, T, tau, b1, q1, q0):
    b = n - k; q = q1 + q0; qp = b - q
    z, a, eps = positions(g, T, n, tau)
    chi = g.normal(0, math.sqrt(tau), b)
    u = z.sum(1); s = np.sign(u); x = np.abs(u)
    eta = s[:, None] * eps_prime(a, eps, tau)
    d = ndtr(-x / wfun(n, qp, tau)) - ndtr(-x / wfun(n, q, tau))
    D = float(d @ d); h = d / math.sqrt(D)
    gam = h @ eta[:, k:] / math.sqrt(tau)
    order = np.argsort(-gam[:b1])
    QB = np.zeros(b, bool); QB[order[:q1]] = True
    if q0: QB[b - q0:] = True
    GQ, GB = float(gam[QB].sum()), float(gam.sum())
    cb, cq, cqp = 1 - b / n, 1 - q / n, 1 - qp / n
    def gain_from(etaB, etaA):
        tot = etaB.sum(1) + etaA.sum(1)
        EB = etaB.sum(1) - b / n * tot; EQ = etaB[:, QB].sum(1) - q / n * tot; EQp = EB - EQ + (b - q - qp) * 0
        EQp = etaB[:, ~QB].sum(1) - qp / n * tot
        return float((np.maximum(EB - cb * x, 0) - np.maximum(EQ - cq * x, 0) - np.maximum(EQp - cqp * x, 0)).sum())
    G = gain_from(eta[:, k:], eta[:, :k])
    Gt = gain_from(eta[:, k:] + np.outer(h, chi), eta[:, :k])
    rt = math.sqrt(tau)
    muB, muQ, muQp = rt * h * cb * GB, rt * h * (GQ - q / n * GB), rt * h * (cqp * GB - GQ)
    M = float((f(b, n, tau, cb * x - muB) - f(q, n, tau, cq * x - muQ) - f(qp, n, tau, cqp * x - muQp)).sum())
    G0 = float((f(b, n, tau, cb * x) - f(q, n, tau, cq * x) - f(qp, n, tau, cqp * x)).sum())
    sq, sqp = math.sqrt(tau * q * (1 - q / n)), math.sqrt(tau * qp * (1 - qp / n))
    step4 = G0 + rt * GQ * math.sqrt(D) - 0.5 * math.sqrt(tau * T) * abs(GB) \
        - tau * (GQ - q / n * GB) ** 2 / (S2P * 2 * sq) - tau * (cqp * GB - GQ) ** 2 / (S2P * 2 * sqp)
    PB = ndtr(-x / wfun(n, b, tau)); PQ = ndtr(-x / wfun(n, q, tau)); PQp = ndtr(-x / wfun(n, qp, tau))
    first_exact = float((muB * PB - muQ * PQ - muQp * PQp).sum())
    first_formula = rt * (GQ * math.sqrt(D) + GB * float((h * (cb * PB + q / n * PQ - cqp * PQp)).sum()))
    return dict(G=G, Gt=Gt, M=M, G0=G0, step4=step4, D=D, GQ=GQ, GB=GB, gam_B1=gam[:b1], gam_Q0=gam[b - q0:] if q0 else np.zeros(0),
                first_exact=first_exact, first_formula=first_formula,
                Vsum=float(abs(((QB.astype(float) * 0 + 1) - b / n) @ chi) + abs((QB - q / n) @ chi) + abs((~QB - qp / n) @ chi)),
                hsum=float(h.sum()))

cells2 = [dict(n=40, k=20, theta=4.0, tau=1.0, b1=20, q1=4, q0=0, games=6000),
          dict(n=30, k=10, theta=2.0, tau=0.25, b1=12, q1=3, q0=2, games=6000)]
out["G2"] = []
for ci, c in enumerate(cells2):
    n, k, tau = c["n"], c["k"], c["tau"]; T = int(round(c["theta"] * n ** 1.5)); b = n - k
    q = c["q1"] + c["q0"]; qp = b - q
    R, Ms, GQs, s4viol, firstdiff, rows = [], [], [], 0, 0.0, []
    for rep in range(c["games"]):
        r_ = one_game(rng(2, ci, rep), n, k, T, tau, c["b1"], c["q1"], c["q0"])
        rows.append(r_)
        R.append(r_["Gt"] - r_["M"]); Ms.append(r_["M"]); GQs.append(r_["GQ"])
        if r_["M"] < r_["step4"] - 1e-9 * (1 + abs(r_["M"])): s4viol += 1
        firstdiff = max(firstdiff, abs(r_["first_exact"] - r_["first_formula"]))
    R, Ms, GQs = np.array(R), np.array(Ms), np.array(GQs)
    se = R.std(ddof=1) / math.sqrt(len(R))
    r = 2.0; c0 = tau / (2 * S2P)
    from scipy.stats import norm
    lam = 0.0 if c["q1"] / c["b1"] >= 0.5 else float(norm.isf(min(0.499, c["q1"] / c["b1"] + 0.1)))
    p = float(ndtr(-lam)); b1 = c["b1"]
    su = math.sqrt(n * (n + tau)); w, wp = wfun(n, q, tau), wfun(n, qp, tau)
    Id = (math.hypot(w, wp) - (w + wp) / math.sqrt(2)) / S2P
    dlo = 2 / (S2P * su) * (Id - math.sqrt(math.pi) * wp ** 3 / (32 * su ** 2))
    fail = dict(E1=0, E2=0, E3=0, E4=0, E5=0, E6=0, E7=0, E8=0)
    psil = float(psi(np.array(lam)))
    for r_ in rows:
        fail["E1"] += r_["G0"] < -c0 * T * tau * (1 - k / n) / (2 * k) - r * math.sqrt(8 / (3 * math.pi) * tau ** 1.5 * n * T)
        fail["E2"] += r_["D"] < T * dlo - r / 2 * math.sqrt(T * dlo)
        fail["E3"] += abs(r_["GB"]) > r * math.sqrt(b)
        Nl = int((r_["gam_B1"] > lam).sum()); Zl = float(np.maximum(r_["gam_B1"] - lam, 0).sum())
        fail["E4"] += abs(Nl - b1 * p) > r * math.sqrt(b1 * p * (1 - p))
        fail["E5"] += abs(Zl - b1 * psil) > r * math.sqrt(b1 / 2)
        fail["E6"] += abs(float(r_["gam_Q0"].sum())) > r * math.sqrt(c["q0"]) if c["q0"] else 0
        fail["E8"] += abs(r_["G"] - r_["Gt"]) > 1.5 * r * math.sqrt(tau * n * T)
        ghat = abs(r_["GQ"]) + abs(r_["GB"])
        fail["E7"] += r_["Gt"] < r_["M"] - r * math.sqrt(1.25 * tau * n * T + 5 * tau * max(ghat, 0) ** 2)
    out["G2"].append(dict(cell=c, T=T, residual_mean=float(R.mean()), residual_se=float(se),
                          residual_mean_in_se=float(R.mean() / se),
                          corr_residual_formula=float(np.corrcoef(R, Ms)[0, 1]),
                          corr_residual_GammaQ=float(np.corrcoef(R, GQs)[0, 1]),
                          mean_formula=float(Ms.mean()), sd_residual=float(R.std(ddof=1)),
                          step4_violations=s4viol, bracket_algebra_largest_difference=firstdiff,
                          event_failure_shares_r2={k_: v / c["games"] for k_, v in fail.items()},
                          lambda_used=lam,
                          mean_G_minus_Gt=float(np.mean([r_["G"] - r_["Gt"] for r_ in rows])),
                          rms_G_minus_Gt=float(np.sqrt(np.mean([(r_["G"] - r_["Gt"]) ** 2 for r_ in rows])))))
    print("G2", ci, {k_: v for k_, v in out["G2"][-1].items() if k_ != "cell"}, round(time.time() - t0, 1), flush=True)

cells3 = [dict(n=200, theta=4.0, tau=1.0, pi=0.2, resamples=1200), dict(n=100, theta=4.0, tau=1.0, pi=0.2, resamples=1000),
          dict(n=100, theta=16.0, tau=0.25, pi=0.3, resamples=1000)]
out["G3"] = []
for ci, c in enumerate(cells3):
    n, tau = c["n"], c["tau"]; k = n // 2; b = n - k; q = int(round(c["pi"] * b)); qp = b - q
    T = int(round(c["theta"] * n ** 1.5))
    g = rng(3, ci, 0)
    z, a, eps = positions(g, T, n, tau)
    u = z.sum(1); s = np.sign(u); x = np.abs(u)
    eta0 = s[:, None] * eps_prime(a, eps, tau)
    d = ndtr(-x / wfun(n, qp, tau)) - ndtr(-x / wfun(n, q, tau)); D = float(d @ d); h = d / math.sqrt(D)
    gam = h @ eta0[:, k:] / math.sqrt(tau)
    QB = np.zeros(b, bool); QB[np.argsort(-gam)[:q]] = True
    GQ, GB = float(gam[QB].sum()), float(gam.sum())
    rt = math.sqrt(tau); cb, cq, cqp = k / n, 1 - q / n, 1 - qp / n
    M = float((f(b, n, tau, cb * x - rt * h * cb * GB) - f(q, n, tau, cq * x - rt * h * (GQ - q / n * GB))
               - f(qp, n, tau, cqp * x - rt * h * (cqp * GB - GQ))).sum())
    G_first = float(gain_def(z, k, QB).sum())
    Gs, Gts = [], []
    for rep in range(c["resamples"]):
        g2 = rng(3, ci, 1 + rep)
        fresh = g2.normal(0, rt, (T, n))
        etaB = rt * np.outer(h, gam) + fresh[:, k:] - np.outer(h, h @ fresh[:, k:])
        chi = g2.normal(0, rt, b)
        for coupled, store in ((False, Gs), (True, Gts)):
            et = np.concatenate([fresh[:, :k], etaB + (np.outer(h, chi) if coupled else 0.0)], 1)
            ep = s[:, None] * et
            zz = u[:, None] / n + ep - ep.mean(1, keepdims=True)
            store.append(float(gain_def(zz, k, QB).sum()))
    Gs, Gts = np.array(Gs), np.array(Gts)
    out["G3"].append(dict(cell=c, T=T, q=q, exact_conditional_mean=M, sim_mean_coupled=float(Gts.mean()),
                          sim_se_coupled=float(Gts.std(ddof=1) / math.sqrt(len(Gts))),
                          deviation_in_se=float((Gts.mean() - M) / (Gts.std(ddof=1) / math.sqrt(len(Gts)))),
                          sim_mean_coupled_first_200=float(Gts[:200].mean()),
                          sim_se_coupled_first_200=float(Gts[:200].std(ddof=1) / math.sqrt(200)),
                          sim_mean_uncoupled=float(Gs.mean()), sim_se_uncoupled=float(Gs.std(ddof=1) / math.sqrt(len(Gs))),
                          sim_var_coupled=float(Gts.var(ddof=1)), rms_coupling=float(np.sqrt(np.mean((Gs - Gts) ** 2))),
                          Gamma_Q=GQ, Gamma_B=GB, D=D, gain_of_the_drawn_game=G_first))
    print("G3", ci, {k_: v for k_, v in out["G3"][-1].items() if k_ != "cell"}, round(time.time() - t0, 1), flush=True)
    json.dump(out, open(os.path.join(HERE, "games.json"), "w"), indent=1)

out["G4"] = []
for ci, (n, theta, games) in enumerate([(200, 16.0, 16), (400, 4.0, 8)]):
    tau = 1.0; k = n // 2; b = n - k; q = int(round(0.2 * b)); qp = b - q; T = int(round(theta * n ** 1.5))
    vals, fixed = [], []
    for rep in range(games):
        g = rng(4, ci, rep)
        z, a, eps = positions(g, T, n, tau)
        u = z.sum(1); s = np.sign(u); x = np.abs(u)
        eta = s[:, None] * eps_prime(a, eps, tau)
        d = ndtr(-x / wfun(n, qp, tau)) - ndtr(-x / wfun(n, q, tau)); h = d / math.sqrt(float(d @ d))
        gam = h @ eta[:, k:]
        QB = np.zeros(b, bool); QB[np.argsort(-gam)[:q]] = True
        FB = np.zeros(b, bool); FB[:q] = True
        uu = z.sum(1); P = np.maximum(z, 0); Ng = np.maximum(-z, 0); xs = np.where(uu[:, None] < 0, P, Ng)
        Pi = float(((xs.sum(1)[:, None] - xs) - np.minimum(P.sum(1)[:, None] - P, Ng.sum(1)[:, None] - Ng)).sum())
        sc = math.sqrt(theta * math.sqrt(tau))
        vals.append(float(gain_def(z, k, QB).sum()) / Pi * sc); fixed.append(float(gain_def(z, k, FB).sum()) / Pi * sc)
    vals, fixed = np.array(vals), np.array(fixed)
    out["G4"].append(dict(n=n, theta=theta, tau=tau, games=games, T=T, scaled_gain_mean=float(vals.mean()),
                          scaled_gain_se=float(vals.std(ddof=1) / math.sqrt(games)), scaled_fixed_mean=float(fixed.mean()),
                          scaled_fixed_se=float(fixed.std(ddof=1) / math.sqrt(games)), share_positive=float((vals > 0).mean())))
    print("G4", out["G4"][-1], round(time.time() - t0, 1), flush=True)
out["seconds"] = round(time.time() - t0, 1)
json.dump(out, open(os.path.join(HERE, "games.json"), "w"), indent=1)
