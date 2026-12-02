r"""plateaulower_steps.py: numerical checks of single steps of the proof of Theorem G of
a working note. They look for errors; none is a proof. Computed and estimated.

  Q1  Lemma G0: Psi' and Psi'' in closed form against central differences of Psi by quadrature; sigma Psi'' <= sqrt(2/pi);
      the Taylor bound (c) on random (b, sigma, p, delta); monotonicity (b) in sigma.
  Q2  The elementary inequality sqrt(1 + y) >= 1 + y/2 - y^2/2 on a grid of y >= -1.
  Q3  Step 3, the conditional law. For a fixed unit vector c-hat in R^T and m2 independent standard normal columns,
      with w_j = -sign<c-hat, H_j>, R = sum |<c-hat, H_j>| and N = sum_j w_j H_j + c-hat R: the sample mean of N against
      zero, its sample covariance against m2 (I - c-hat c-hat^T), the correlations of N_t, |N_t| and N_t^2 with R against
      zero, and the sample means of R and R^2 against m2 sqrt(2/pi) and (2/pi) m2^2 + (1 - 2/pi) m2. Largest |z|.
  Q4  Step 5, E|c| >= sqrt(mu) - 1/(2 sqrt(mu)) with mu = T mu_1: the simulated mean of |c| at small numbers of
      markets (where the bound is most at risk) against the bound with mu_1 by quadrature.
  Q5  Step 4 for one venture given the first stage: with the first stage (b_t, P_t) fixed, the mean over many draws of
      the second stage of sum_t psi(<w*, h_t>) against sum_t Psi_{b_t, m2 (1 - c-hat_t^2)}(P_t - c-hat_t R) averaged over the
      same R (equal in the mean by Step 3), and against the bound sum_t Psi_{b_t,m2}(P_t) - E[R]|c| + E[R^2]/sqrt(2 pi m2).

  Q6  A follow-up that was not planned before the run of plateaulower_checks.py: in its cell n = 32, tau = 1, q = 16 the mean of
      Y_w0, which is zero in theory, came out 3.4 standard errors from zero over 400 ventures. Q6 repeats that cell
      with fresh seeds and 3,000 ventures, and compares the one-market mean of f(Q) - f(A) - f(Q minus A) with
      phi(q) - 2 phi(a) over 2 x 10^7 markets.

  Q7  A follow-up to Q5 that was not planned before its first run: the four values of z of Q5 had the same sign. Q7
      repeats three of its cells with a fresh first stage and 30,000 to 200,000 draws of the second stage.

Seeds: numpy.random.default_rng([20261123, 10 + part, cell]); Q7 uses [20261123, 18, cell]; Q6 uses [20261123, 16, venture] and [20261123, 17, block].
Record: paper1a/results/plateau-finite-lower/steps.json and steps.txt.
Run: python paper1a/code/checks/plateaulower_steps.py     (about four minutes)
"""
from __future__ import annotations

import math
import sys

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

import plateaulower_common as fc
import runmeta

VERSION = "1.2"
SQ2PI = math.sqrt(2.0 * math.pi)


def Psi(b, sig, p):
    f = lambda g: max(abs(p + sig * g) - b, 0.0) * math.exp(-g * g / 2.0) / SQ2PI
    pts = sorted(set([(b - p) / sig, (-b - p) / sig]))
    pts = [t for t in pts if -12.0 < t < 12.0]
    return quad(f, -12.0, 12.0, points=pts, epsabs=1e-13, epsrel=1e-12, limit=200)[0]


def dPsi(b, sig, p):
    return ndtr((p - b) / sig) - ndtr((-p - b) / sig)


def d2Psi(b, sig, p):
    d = lambda z: math.exp(-z * z / 2.0) / SQ2PI
    return (d((p - b) / sig) + d((p + b) / sig)) / sig


def Psi_vec(b, sig, p):
    """Psi_{b, sig^2}(p) in closed form, vectorised: with z = p + sig g, E(|z| - b)^+ =
    sig [phi0(k1) + phi0(k2)] - (b - p) Phi(-k1) - (b + p) Phi(-k2), k1 = (b - p)/sig, k2 = (b + p)/sig."""
    k1, k2 = (b - p) / sig, (b + p) / sig
    d = lambda z: np.exp(-z * z / 2.0) / SQ2PI
    return sig * (d(k1) + d(k2)) - (b - p) * ndtr(-k1) - (b + p) * ndtr(-k2)


def main():
    fc.RECORD.mkdir(parents=True, exist_ok=True)
    meta = runmeta.start(__file__, VERSION, master_seed=fc.MASTER,
                         seeds="numpy.random.default_rng([20261123, 10 + part, cell])",
                         settings=dict(arithmetic="double precision", quadrature="scipy.integrate.quad"))
    out, L = {}, []
    L.append(f"plateaulower_steps.py version {VERSION}, {meta['started']}. Computed and estimated; nothing here is certified.")

    rng = np.random.default_rng([fc.MASTER, 11, 0])
    w1 = w2 = wc = 0.0
    worst_taylor, worst_mono, worst_curv, ncase = math.inf, math.inf, 0.0, 0
    for _ in range(300):
        b = float(rng.choice([0.0, rng.uniform(0, 6)]))
        sig = float(rng.uniform(0.3, 4.0))
        p = float(rng.uniform(-8, 8))
        dl = float(rng.uniform(-6, 6))
        e = 1e-3 * sig
        c0, cp, cm = Psi(b, sig, p), Psi(b, sig, p + e), Psi(b, sig, p - e)
        w1 = max(w1, abs((cp - cm) / (2 * e) - dPsi(b, sig, p)))
        w2 = max(w2, abs((cp - 2 * c0 + cm) / (e * e) - d2Psi(b, sig, p)) * sig)
        wc = max(wc, abs(c0 - float(Psi_vec(b, sig, p))))
        worst_curv = max(worst_curv, d2Psi(b, sig, p) * sig)
        rhs = c0 - dl * dPsi(b, sig, p) + dl * dl / (sig * SQ2PI)
        worst_taylor = min(worst_taylor, rhs - Psi(b, sig, p - dl))
        sig1 = sig * float(rng.uniform(0.0, 1.0))
        lower = Psi(b, sig1, p) if sig1 > 1e-6 else max(abs(p) - b, 0.0)
        worst_mono = min(worst_mono, c0 - lower)
        ncase += 1
    out["Q1"] = dict(cases=ncase, d1_err=w1, d2_err_times_sigma=w2, closed_form_err=wc, max_sigma_curv=worst_curv,
                     bound_sigma_curv=math.sqrt(2 / math.pi), min_taylor_slack=worst_taylor, min_mono_slack=worst_mono)
    L.append(f"Q1 Lemma G0, {ncase} random cases: closed-form Psi' against central differences, largest difference "
             f"{w1:.1e}; sigma Psi'' likewise, {w2:.1e}; closed-form Psi against quadrature, {wc:.1e}; largest sigma Psi'' "
             f"{worst_curv:.4f} against sqrt(2/pi) = {math.sqrt(2 / math.pi):.4f}; smallest slack of the Taylor bound (c) "
             f"{worst_taylor:.2e} and of the monotonicity (b) {worst_mono:.2e} (both must be >= 0 up to quadrature error).")

    y = np.concatenate([np.linspace(-1, 5, 600001), np.geomspace(5, 1e8, 2000)])
    slack = np.sqrt(1 + y) - (1 + y / 2 - y * y / 2)
    out["Q2"] = dict(points=int(y.size), min_slack=float(slack.min()))
    L.append(f"Q2 sqrt(1 + y) - (1 + y/2 - y^2/2) on {y.size} points of [-1, 1e8]: smallest value {slack.min():.2e} (must be >= 0).")

    rows, worst = [], 0.0
    for ci, (T, m2) in enumerate([(1, 3), (2, 1), (6, 5), (12, 2), (5, 16)]):
        rng = np.random.default_rng([fc.MASTER, 13, ci])
        M = 400000
        ch = rng.standard_normal(T)
        ch /= np.linalg.norm(ch)
        H = rng.standard_normal((M, m2, T))
        gam = H @ ch
        w = -np.sign(gam)
        R = np.abs(gam).sum(1)
        N = (w[:, :, None] * H).sum(1) + R[:, None] * ch[None, :]
        target = m2 * (np.eye(T) - np.outer(ch, ch))
        zs = [float(np.abs(N.mean(0) / (np.sqrt(np.maximum(np.diag(target), 1e-300)) / math.sqrt(M))).max())] if T > 1 else [0.0]
        C = N.T @ N / M
        se = np.sqrt((np.outer(np.diag(target), np.diag(target)) + target ** 2) / M)
        if T > 1:
            zs.append(float(np.abs((C - target) / np.maximum(se, 1e-300)).max()))
        else:
            zs.append(float(np.abs(N).max()))
        Rc = R - R.mean()
        if T > 1:
            for fn in (lambda v: v, np.abs, np.square):
                V = fn(N)
                V = V - V.mean(0)
                corr = (V * Rc[:, None]).mean(0) / (V.std(0) * R.std())
                zs.append(float(np.abs(corr).max() * math.sqrt(M)))
        ER, ER2 = m2 * math.sqrt(2 / math.pi), (2 / math.pi) * m2 ** 2 + (1 - 2 / math.pi) * m2
        zs.append(abs(R.mean() - ER) / (R.std() / math.sqrt(M)))
        zs.append(abs((R * R).mean() - ER2) / ((R * R).std() / math.sqrt(M)))
        rows.append(dict(T=T, m2=m2, draws=M, z=zs, statistics=(2 if T == 1 else T + T * (T + 1) // 2 + 3 * T + 2)))
        worst = max(worst, max(zs[2:] if T == 1 else zs))
        if T == 1:
            rows[-1]["max_abs_N_T1"] = zs[1]
    out["Q3"] = dict(cells=rows, worst_z=worst)
    L.append("Q3 Step 3, the law of (R, N) for a fixed unit vector: 5 cells (T, m2) = (1, 3), (2, 1), (6, 5), (12, 2), (5, 16), "
             f"400,000 draws each. Largest |z| over the mean of N, its covariance against m2 (I - c c^T), the correlations of "
             f"N_t, |N_t|, N_t^2 with R, and the first two moments of R: {worst:.2f}, the largest of "
             f"{sum(r['statistics'] for r in rows)} statistics (for that many independent standard normal values the largest "
             f"exceeds this with probability about {min(1.0, sum(r['statistics'] for r in rows) * math.erfc(worst / math.sqrt(2))):.2f}). "
             f"For T = 1, N must vanish: largest |N| {rows[0]['max_abs_N_T1']:.1e}.")

    rows = []
    for ci, (n, tau, q, m1, T) in enumerate([(9, 1.0, 8, 2, 20), (9, 1.0, 8, 2, 60), (5, 4.0, 4, 1, 10), (5, 4.0, 4, 1, 40),
                                              (17, 1 / 16, 16, 4, 300), (17, 1 / 16, 16, 4, 1000)]):
        rng = np.random.default_rng([fc.MASTER, 14, ci])
        m2 = q // 2 - m1
        reps = 20000
        vals = np.empty(reps)
        for r in range(reps):
            x, eta = fc.sample_reduced(rng, n, tau, q, T)
            u = n - q // 2
            b = np.abs(eta.sum(0) - 2 * u * x) / math.sqrt(2 * tau)
            P = ((eta[0:q:2] - eta[1:q:2]) / math.sqrt(2 * tau))[:m1].sum(0)
            vals[r] = np.linalg.norm(ndtr((P - b) / math.sqrt(m2)) - ndtr((-P - b) / math.sqrt(m2)))
        mu = T * fc.mu1_exact(n, tau, q, m1, m2)
        bound = math.sqrt(mu) - 0.5 / math.sqrt(mu)
        est, se = float(vals.mean()), float(vals.std(ddof=1) / math.sqrt(reps))
        rows.append(dict(n=n, tau=tau, q=q, m1=m1, T=T, mu=mu, mean_norm_c=est, se=se, bound=bound, sqrt_mu=math.sqrt(mu),
                         z_above_bound=(est - bound) / se))
    out["Q4"] = dict(cells=rows)
    L.append("Q4 Step 5, E|c| against sqrt(mu) - 1/(2 sqrt(mu)), 20,000 ventures per cell: "
             + "; ".join(f"mu = {r['mu']:.2f}: {r['mean_norm_c']:.4f} ({r['se']:.4f}) against {r['bound']:.4f} "
                         f"(sqrt(mu) = {r['sqrt_mu']:.4f})" for r in rows) + ". The estimate must lie between the bound and sqrt(mu).")

    rows = []
    for ci, (n, tau, q, m1, T) in enumerate([(9, 1.0, 8, 2, 300), (17, 1 / 16, 16, 4, 3000), (5, 4.0, 4, 1, 60), (33, 1 / 16, 16, 3, 600)]):
        rng = np.random.default_rng([fc.MASTER, 15, ci])
        a = q // 2
        m2 = a - m1
        x, eta = fc.sample_reduced(rng, n, tau, q, T)
        u = n - a
        b = np.abs(eta.sum(0) - 2 * u * x) / math.sqrt(2 * tau)
        P = ((eta[0:q:2] - eta[1:q:2]) / math.sqrt(2 * tau))[:m1].sum(0)
        c = ndtr((P - b) / math.sqrt(m2)) - ndtr((-P - b) / math.sqrt(m2))
        nc = float(np.linalg.norm(c))
        ch = c / nc
        M = 4000
        cost, pred = np.empty(M), np.empty(M)
        for r in range(M):
            H = rng.standard_normal((m2, T))
            gam = H @ ch
            wj = -np.sign(gam)
            R = float(np.abs(gam).sum())
            fin = P + wj @ H
            cost[r] = np.maximum(np.abs(fin) - b, 0.0).sum()
            sig = np.sqrt(m2 * np.maximum(1.0 - ch * ch, 1e-300))
            pred[r] = float(Psi_vec(b, sig, P - ch * R).sum())
        base = float(Psi_vec(b, math.sqrt(m2), P).sum())
        ER, ER2 = m2 * math.sqrt(2 / math.pi), (2 / math.pi) * m2 ** 2 + (1 - 2 / math.pi) * m2
        bound_cost = base - ER * nc + ER2 / math.sqrt(2 * math.pi * m2)
        d = cost - pred
        rows.append(dict(n=n, tau=tau, q=q, m1=m1, T=T, norm_c2=nc * nc, draws=M, base=base, mean_cost=float(cost.mean()),
                         se_cost=float(cost.std(ddof=1) / math.sqrt(M)), mean_pred=float(pred.mean()),
                         z_cost_minus_pred=float(d.mean() / (d.std(ddof=1) / math.sqrt(M))), bound_cost=bound_cost,
                         z_bound_minus_cost=float((bound_cost - cost.mean()) / (cost.std(ddof=1) / math.sqrt(M)))))
    out["Q5"] = dict(cells=rows)
    L.append("Q5 Step 4 with the first stage fixed, 4,000 draws of the second stage per cell. Mean cost of w* against the "
             "mean of sum_t Psi_{b_t, m2(1 - c_t^2)}(P_t - c_t R) (equal in the mean by Step 3): z = "
             + ", ".join(f"{r['z_cost_minus_pred']:+.2f}" for r in rows)
             + ". Base cost, mean cost of w* (se), and the bound of Step 4 on it: "
             + "; ".join(f"{r['base']:.2f}, {r['mean_cost']:.2f} ({r['se_cost']:.2f}), {r['bound_cost']:.2f}" for r in rows)
             + ". The mean cost must be at most the bound.")

    import plateau_common as pc
    n, tau, q = 32, 1.0, 16
    a = q // 2
    T = int(math.ceil(11.6 * fc.T_D(n, tau, q)))
    un = fc.unit(n, tau, q)
    centre = float(pc.phi_stable(q, n, tau) - 2.0 * pc.phi_stable(a, n, tau))
    A0 = fc.halfset(np.ones(a))
    ys = np.empty(3000)
    for rep in range(3000):
        rng = np.random.default_rng([fc.MASTER, 16, rep])
        x, eta = fc.sample_reduced(rng, n, tau, q, T)
        ys[rep] = (fc.pair_gain_sum(x, eta, n, A0, q) - T * centre) / math.sqrt(T) / un
    m, se = float(ys.mean()), float(ys.std(ddof=1) / math.sqrt(ys.size))
    tot = tot2 = 0.0
    M = 0
    for rep in range(40):
        rng = np.random.default_rng([fc.MASTER, 17, rep])
        x, eta = fc.sample_reduced(rng, n, tau, q, 500000)
        eQ, eA = eta.sum(0), eta[0:q:2].sum(0)
        d = np.maximum(eQ - (n - q) * x, 0) - np.maximum(eA - (n - a) * x, 0) - np.maximum(eQ - eA - (n - a) * x, 0)
        tot += float(d.sum())
        tot2 += float((d * d).sum())
        M += d.size
    mean1 = tot / M
    se1 = math.sqrt((tot2 / M - mean1 ** 2) / M)
    out["Q6"] = dict(n=n, tau=tau, q=q, T=T, ventures=3000, mean_Y_w0=m, se=se, z=m / se, markets=M, centre=centre,
                     mean_one_market=mean1, se_one_market=se1, z_one_market=(mean1 - centre) / se1,
                     note="follow-up, not planned before the run of plateaulower_checks.py")
    L.append(f"Q6 follow-up, not planned before the run of plateaulower_checks.py, whose cell n = 32, tau = 1, q = 16 had a mean of "
             f"Y_w0 at 3.4 standard errors from zero. Same cell, fresh seeds, 3,000 ventures: mean of Y_w0 {m:+.4f} "
             f"({se:.4f}), z = {m / se:+.2f}. One-market mean of f(Q) - f(A) - f(Q minus A) over {M} markets: "
             f"{mean1:.6f} ({se1:.6f}) against phi(q) - 2 phi(a) = {centre:.6f}, z = {(mean1 - centre) / se1:+.2f}.")

    rows = []
    for ci, (n, tau, q, m1, T, M) in enumerate([(17, 1 / 16, 16, 4, 3000, 30000), (9, 1.0, 8, 2, 300, 100000),
                                                 (5, 4.0, 4, 1, 60, 200000)]):
        rng = np.random.default_rng([fc.MASTER, 18, ci])
        a = q // 2
        m2 = a - m1
        x, eta = fc.sample_reduced(rng, n, tau, q, T)
        u = n - a
        b = np.abs(eta.sum(0) - 2 * u * x) / math.sqrt(2 * tau)
        P = ((eta[0:q:2] - eta[1:q:2]) / math.sqrt(2 * tau))[:m1].sum(0)
        c = ndtr((P - b) / math.sqrt(m2)) - ndtr((-P - b) / math.sqrt(m2))
        ch = c / np.linalg.norm(c)
        sig = np.sqrt(m2 * np.maximum(1.0 - ch * ch, 1e-300))
        d = np.empty(M)
        for r in range(M):
            H = rng.standard_normal((m2, T))
            gam = H @ ch
            R = float(np.abs(gam).sum())
            fin = P - np.sign(gam) @ H
            d[r] = np.maximum(np.abs(fin) - b, 0.0).sum() - float(Psi_vec(b, sig, P - ch * R).sum())
        rows.append(dict(n=n, tau=tau, q=q, m1=m1, T=T, draws=M, mean_diff=float(d.mean()),
                         se=float(d.std(ddof=1) / math.sqrt(M)), z=float(d.mean() / (d.std(ddof=1) / math.sqrt(M)))))
    out["Q7"] = dict(cells=rows, note="follow-up to Q5, not planned before its first run")
    L.append("Q7 follow-up to Q5, not planned before its first run, in which the four values of z had the same sign (the "
             "largest in absolute value was -2.26). Three of its cells with a fresh first stage and 30,000, 100,000 and "
             "200,000 draws of the second stage: z = " + ", ".join(f"{r['z']:+.2f}" for r in rows) + ".")

    out["run"] = runmeta.public(runmeta.finish(meta))
    L.append(f"Runtime {out['run']['seconds']} s.")
    runmeta.write_json(fc.RECORD / "steps.json", out)
    with open(fc.RECORD / "steps.txt", "w", newline="\n", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
