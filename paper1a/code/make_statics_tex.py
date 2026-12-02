"""Comparative statics of the fairness budget on synthetic ventures (Section 4, Proposition 14 (prop:dispersion);
Figure R3 (fig:statics)): writes ../theory/statics-data.tex and ../results/statics.json.

Ventures: the scan's smooth model, z_it = a_t + 2 het q_i + sigma eps_it with a_t, eps_it standard normal,
q_i uniform on [-1/2, 1/2], het = 0.6, n = 10 members, T = 200 markets, price gap one, needs weights 1 or 2 with
equal probability. F is computed exactly over all 2^n groups (nbcore.needs_budget_bruteforce).

1. Dispersion of needs: p_lam = x* + lam (p - x*) with x* the market split, for lam from 1 to 1.75 (every p_lam >= 0).
   Checks in every venture that F(p_lam) does not rise and lam F(p_lam) does not fall (Proposition 14 (prop:dispersion)).
2. Heterogeneity: F with needs weights as the members' own noise sigma grows from 0.1 to 4, the common shock fixed.
3. Prices: F is unchanged when every price gap is multiplied by 3 (a common rescaling of the game).

Seeds: default_rng([20261019, 11, part, sigma index, venture]). Run: python make_statics_tex.py   (about two minutes)
     python make_statics_tex.py --aggregate   (seconds: no solving; reads the per-venture budgets stored in
                                               ../results/statics.json and rewrites both outputs)

Standard errors: every plotted mean is a mean over VENTURES ventures; statics.json stores, beside the
per-venture budgets, each mean with its Monte Carlo standard error (sample standard deviation over the square root of
the ventures) and the number of ventures. In part 1 the same ventures enter every lambda (paired design).

Version 2: VENTURES = 200 ventures per point (ventures 0
to 199 of the same seed rule; the first twenty are those of version 1, which reproduce); statics.json carries the run's
documentation under "run" (runmeta.py); a printed mean goes to the decimal of the second significant digit of its
standard error, which prints with two significant digits. Run time about a minute.
At 200 ventures the target p_lam of a few ventures turns negative at the largest spreads (7 of the 200 at lam = 1.75,
5 of them also at 1.625; none of the first twenty): the model asks for nonnegative targets, so their budget is not
defined there (stored as null). The dispersion means and standard errors of part 1 are taken over the ventures whose
targets stay nonnegative at every lam (paired design kept; statics.json lists the excluded ventures, and the macro
\\stdispventures prints their number).
Version 2.1: no venture is left out of a point.
At each lam the means and standard errors of part 1 are taken over the ventures whose budget is defined at that lam
(target nonnegative), and the number of ventures with an undefined budget is written for each lam (statics.json:
dispersion_defined, dispersion_undefined; macros \\stdispundef and \\stdispdefmin). \\stdispventures is gone. The
per-venture budgets are unchanged; --aggregate rewrites both outputs from them.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[1]
MASTER, N, T, HET, VENTURES = 20261019, 10, 200, 0.6, 200
VERSION = 2
LAMS = [1.0, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75]
SIGMAS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
TOL = 1e-6


def _solver():
    from nbcore import Game, needs_budget_bruteforce
    return Game, needs_budget_bruteforce


def venture(rng, sigma):
    q = rng.uniform(-0.5, 0.5, N)
    Z = rng.standard_normal(T)[None, :] + 2 * HET * q[:, None] + sigma * rng.standard_normal((N, T))
    w = rng.choice([1.0, 2.0], N)
    return Z, w


def dispersion():
    Game, needs_budget_bruteforce = _solver()
    rows, viol = [], 0
    for v in range(VENTURES):
        rng = np.random.default_rng([MASTER, 11, 1, 0, v])
        Z, w = venture(rng, 1.0)
        game = Game(Z, g=1.0)
        xs = game.market_split()
        p = game.V * w / w.sum()
        Fs = []
        for lam in LAMS:
            pl = xs + lam * (p - xs)
            Fs.append(needs_budget_bruteforce(game, w, p=pl) if pl.min() >= 0 else float("nan"))
        Fs = np.array(Fs)
        ok = ~np.isnan(Fs)
        f, lf = Fs[ok], (np.array(LAMS) * Fs)[ok]
        viol += int(np.any(np.diff(f) > TOL) or np.any(np.diff(lf) < -TOL))
        rows.append(Fs.tolist())
    return np.array(rows), viol


def heterogeneity():
    Game, needs_budget_bruteforce = _solver()
    out = []
    for j, sigma in enumerate(SIGMAS):
        Fs = []
        for v in range(VENTURES):
            rng = np.random.default_rng([MASTER, 11, 2, j, v])
            Z, w = venture(rng, sigma)
            Fs.append(needs_budget_bruteforce(Game(Z, g=1.0), w))
        out.append(Fs)
    return np.array(out)


def prices():
    Game, needs_budget_bruteforce = _solver()
    gap = 0.0
    for v in range(5):
        rng = np.random.default_rng([MASTER, 11, 3, 0, v])
        Z, w = venture(rng, 1.0)
        gap = max(gap, abs(needs_budget_bruteforce(Game(Z, g=1.0), w) - needs_budget_bruteforce(Game(Z, g=3.0), w)))
    return gap


def sem(a, axis):
    return np.std(a, axis=axis, ddof=1) / np.sqrt(a.shape[axis])


def main():
    if "--aggregate" in sys.argv:
        return write(**{k: v for k, v in json.load(open(ROOT / "results" / "statics.json")).items()
                        if k in ("dispersion", "heterogeneity", "price_gap", "run")})
    sys.path.insert(0, str(ROOT / "code"))
    import runmeta
    meta = runmeta.start(__file__, VERSION, master_seed=MASTER,
                         seeds="venture v of part p (1 dispersion, 2 heterogeneity, 3 prices) at sigma index j: "
                               "default_rng([20261019, 11, p, j, v])",
                         repetitions=dict(ventures_per_point=VENTURES, lambdas=len(LAMS), sigmas=len(SIGMAS),
                                          price_check_ventures=5),
                         settings=dict(n=N, T=T, het=HET, solver="nbcore.needs_budget_bruteforce (all 2^n groups)",
                                       monotonicity_tolerance=TOL))
    disp, viol = dispersion()
    mF = np.nanmean(disp, axis=0)
    mLF = np.nanmean(disp * np.array(LAMS), axis=0)
    het = heterogeneity()
    gap = prices()
    print(f"1. dispersion: mean F {np.round(mF, 3)}, mean lam F {np.round(mLF, 3)}; ventures violating the "
          f"proposition: {viol} of {VENTURES}")
    print(f"2. heterogeneity: mean F by sigma {dict(zip(SIGMAS, np.round(het.mean(1), 3)))}, zero budgets "
          f"{dict(zip(SIGMAS, (het < 1e-7).sum(1).tolist()))}")
    print(f"3. prices: largest change of F when every gap is tripled {gap:.1e}")
    assert viol == 0 and gap < 1e-6 and not np.isnan(disp[:, 0]).any()
    write(disp.tolist(), het.tolist(), gap, runmeta.public(runmeta.finish(meta, dispersion_violations=viol)))


def sig2(se):
    """Decimals that print a standard error with two significant digits."""
    if not se > 0:
        return 2
    d = 1 - math.floor(math.log10(abs(se)))
    if abs(float(f"{se:.{d}f}")) >= 10.0 ** (2 - d):
        d -= 1
    return max(0, d)


def write(dispersion, heterogeneity, price_gap, run=None):
    disp, het, gap = np.array(dispersion, dtype=float), np.array(heterogeneity), price_gap
    assert disp.shape[0] == VENTURES and het.shape[1] == VENTURES
    defined = ~np.isnan(disp)
    undefined = [dict(venture=int(v), lams_with_negative_target=[LAMS[j] for j in np.flatnonzero(np.isnan(disp[v]))])
                 for v in np.flatnonzero(~defined.all(axis=1))]
    ndef = defined.sum(axis=0)
    LF = disp * np.array(LAMS)
    mF, mLF = np.nanmean(disp, axis=0), np.nanmean(LF, axis=0)
    seF = np.nanstd(disp, axis=0, ddof=1) / np.sqrt(ndef)
    seLF = np.nanstd(LF, axis=0, ddof=1) / np.sqrt(ndef)
    seH = sem(het, 1)
    rec = dict(lams=LAMS, dispersion=[[None if math.isnan(x) else x for x in row] for row in disp.tolist()],
               sigmas=SIGMAS, heterogeneity=het.tolist(), price_gap=gap,
               dispersion_defined=ndef.tolist(), dispersion_undefined=(VENTURES - ndef).tolist(),
               dispersion_ventures_undefined_somewhere=undefined,
               dispersion_rule="part 1: at each lam, means and standard errors over the ventures whose target p_lam is "
                               "nonnegative there (null: a negative target, budget not defined); no venture is left "
                               "out of a lam at which its budget is defined (version 2.1)",
               ventures=VENTURES, seeds="default_rng([20261019, 11, part, sigma index, venture])",
               dispersion_mean=mF.tolist(), dispersion_se=seF.tolist(), lam_dispersion_mean=mLF.tolist(),
               lam_dispersion_se=seLF.tolist(), heterogeneity_mean=het.mean(1).tolist(), heterogeneity_se=seH.tolist(),
               heterogeneity_zero=(het < 1e-7).sum(1).tolist(),
               se_rule="sample standard deviation over the ventures / sqrt(ventures)", run=run)
    with open(ROOT / "results" / "statics.json", "w", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
    semax = max(seF.max(), seLF.max(), seH.max())
    lamtex = lambda l: f"{l:g}"
    parts = [f"{VENTURES - k} at $\\lambda = {lamtex(l)}$" for l, k in zip(LAMS, ndef) if k < VENTURES]
    undef_text = ("none" if not parts else parts[0] if len(parts) == 1
                  else ", ".join(parts[:-1]) + " and " + parts[-1])
    co = lambda xs, ys: " ".join(f"({x:.4g},{y:.4g})" for x, y in zip(xs, ys) if not math.isnan(y))
    lines = ["% generated by make_statics_tex.py; do not edit",
             f"\\newcommand{{\\stdispF}}{{{co(LAMS, mF)}}}",
             f"\\newcommand{{\\stdispLF}}{{{co(LAMS, mLF)}}}",
             f"\\newcommand{{\\sthetF}}{{{co(SIGMAS, het.mean(1))}}}",
             f"\\newcommand{{\\sthetband}}{{{co(SIGMAS + SIGMAS[::-1], np.r_[np.quantile(het, 0.1, axis=1), np.quantile(het, 0.9, axis=1)[::-1]])}}}",
             f"\\newcommand{{\\stventures}}{{{VENTURES}}}",
             f"\\newcommand{{\\stdispundef}}{{{undef_text}}}",
             f"\\newcommand{{\\stdispdefmin}}{{{int(ndef.min())}}}",
             f"\\newcommand{{\\stn}}{{{N}}}",
             f"\\newcommand{{\\stT}}{{{T}}}",
             f"\\newcommand{{\\stFlamone}}{{{mF[0]:.{sig2(seF[0])}f}}}",
             f"\\newcommand{{\\stFlamlast}}{{{mF[-1]:.{sig2(seF[-1])}f}}}",
             f"\\newcommand{{\\stLFlamlast}}{{{mLF[-1]:.{sig2(seLF[-1])}f}}}",
             f"\\newcommand{{\\sthetFlo}}{{{het.mean(1)[0]:.{sig2(seH[0])}f}}}",
             f"\\newcommand{{\\sthetFhi}}{{{het.mean(1)[-1]:.{sig2(seH[-1])}f}}}",
             f"\\newcommand{{\\stFlamonese}}{{{seF[0]:.{sig2(seF[0])}f}}}",
             f"\\newcommand{{\\stFlamlastse}}{{{seF[-1]:.{sig2(seF[-1])}f}}}",
             f"\\newcommand{{\\stLFlamlastse}}{{{seLF[-1]:.{sig2(seLF[-1])}f}}}",
             f"\\newcommand{{\\sthetFlose}}{{{seH[0]:.{sig2(seH[0])}f}}}",
             f"\\newcommand{{\\sthetFhise}}{{{seH[-1]:.{sig2(seH[-1])}f}}}",
             f"\\newcommand{{\\stsemax}}{{{semax:.{sig2(semax)}f}}}"]
    with open(ROOT / "theory" / "statics-data.tex", "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
