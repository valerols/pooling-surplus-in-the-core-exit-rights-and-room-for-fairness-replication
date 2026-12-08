"""Independent check of the exit-cost note: Theorem 7 in simulated ventures of the model of Proposition 60 (prop:tight), with REALISED
constants. Theorem 7 is a deterministic consequence of properties (I), (II), (III) of the event. For each simulated
venture the script computes the smallest delta and eta for which (I) and (II) hold in that venture,
    delta = max_S |iota(S) / (T phi(|S|)) - 1|,   eta = max_i |e_i| / T,
and then tests parts (a), (b), (c) with these constants, for schedules G, M, a concave one, form P and the floored
forms. It also tests the two estimates of Step 5 of Corollary 8 and the identity of the floored core.

Budgets: primal linear program over all groups, checked against the dual program. n in {6, 8, 10}.
Seeds: default_rng([MASTER, 40, n, theta, tau16, rep]). Output: recheck_transfer.jsonl, recheck_transfer_summary.json.
"""
import json, math, sys, time
import numpy as np
import recheck_lib as al

OUT, SUM = "recheck_transfer.jsonl", "recheck_transfer_summary.json"


def run():
    fails, st = [], {}
    def cnt(k, v=1): st[k] = st.get(k, 0) + v
    def mx(k, v): st[k] = max(st.get(k, 0.0), float(v))
    f = open(OUT, "w")
    for tau in (1 / 16, 1.0):
        for n in (6, 8, 10):
            for theta in (30, 300):
                for rep in range(4):
                    seed = [al.MASTER, 40, n, theta, int(tau * 16), rep]
                    rng = np.random.default_rng(seed)
                    T = int(round(theta * n ** 1.5))
                    z = rng.standard_normal(T)[None, :] + math.sqrt(tau) * rng.standard_normal((n, T))
                    v, xs = al.two_sided_game(z)
                    full = (1 << n) - 1; A = al.membership(n); sz = al.sizes(n); prop = np.arange(1, full)
                    w = np.array([2.0] * (n // 2) + [1.0] * (n - n // 2)) if rep % 2 == 0 else rng.uniform(1, 3, n)
                    p = v[full] * w / w.sum()
                    q = al.limit_quantities(n, tau, w)
                    phi, hv, c0 = q["phi"], q["h"], q["c0"]
                    iota = A @ xs - v
                    delta = float(np.max(np.abs(iota[prop] / (T * phi[sz[prop]]) - 1)))
                    e = (xs - p) - T * (q["xbar"] - q["pbar"])
                    eta = float(np.max(np.abs(e)) / T)
                    side = np.minimum(sz, n - sz)
                    c = c0 / math.sqrt(1 + tau)
                    if np.max(np.abs(A[prop] @ e) / (T * side[prop])) > eta + 1e-9 or abs(e.sum()) > 1e-6 * T:
                        fails.append(f"(II) {seed}")
                    if np.any(phi[1:n] < c * np.minimum(np.arange(1, n), n - np.arange(1, n)) / n - 1e-12):
                        fails.append(f"(III) {seed}")
                    Pi = float(sum(v[full] - v[full ^ (1 << i)] for i in range(n)) - v[full])
                    L = float(np.abs(p - xs).sum())
                    if abs(Pi - T * q["Pibar"]) > delta * T * q["Pibar"] + 1e-6 or abs(L - T * q["Lbar"]) > n * eta * T + 1e-6:
                        fails.append(f"Cor8 step 5 {seed}")
                    capG = max(hv[s] - q["Pbot"][s] for s in range(1, n))
                    capM = max((hv[s] - q["Pbot"][s]) / s for s in range(1, n))
                    order = q["order"]
                    rec = dict(seed=seed, tau=tau, n=n, theta=theta, T=T, delta=delta, eta=eta, rows=[])
                    s_ = np.arange(n + 1, dtype=float)
                    for form in ("G", "M", "sqrt", "P", "G-floored", "M-floored"):
                        base = {"G": capG, "M": capM, "sqrt": capG / math.sqrt(n / 2), "P": c0, "G-floored": capG,
                                "M-floored": capM}[form]
                        base = base if base > 0 else c0
                        for mult in (0.0, 0.02, 0.1, 0.3, 0.7, 1.0, 1.5):
                            kap = mult * base
                            if form in ("G", "G-floored"): g = al.gamma_G(n, kap)
                            elif form in ("M", "M-floored"): g = al.gamma_M(n, kap)
                            elif form == "sqrt": g = kap * np.sqrt(s_)
                            else:
                                g = np.zeros(n + 1); g[n - 1] = kap
                            g = np.array(g, float); g[0] = 0; g[n] = 0
                            if form.endswith("floored"):
                                cS = T * g[sz]
                                vfl = v.copy(); vfl[prop] = np.maximum(v[prop] - cS[prop], 0.0)
                                afl, _ = al.budget_primal(vfl, p, n)
                                g[1] = 0.0
                                a2, _ = al.budget_primal(al.cost_game(v, T * g[sz], n), p, n)
                                cnt("floored_identity_cases")
                                if abs(afl - a2) > 1e-7:
                                    fails.append(f"floored identity {form} {seed} mult={mult}: {afl} {a2}")
                            cS = T * g[sz]
                            vc = al.cost_game(v, cS, n)
                            F, r = al.budget_primal(vc, p, n)
                            Fd, _ = al.budget_dual(vc, p, n)
                            mx("max_primal_dual", abs(F - Fd))
                            if abs(F - Fd) > 1e-7:
                                fails.append(f"primal-dual {form} {seed} mult={mult}: {F} {Fd}")
                            Fbar, _ = al.budget_primal(al.limit_game(n, tau, g), q["pbar"], n)
                            cnt("budgets")
                            info = False
                            if Fbar < 1 - 1e-9:
                                cg = c + n * min(g[s] / min(s, n - s) for s in range(1, n))
                                eps = Fbar * (delta + eta * n / cg) / (1 - Fbar)
                                if delta + eps <= 1:
                                    info = True; cnt("a_informative")
                                    if F < (1 - delta - eps) * Fbar - 1e-8:
                                        fails.append(f"T7a {form} {seed} mult={mult}: {F} < {(1 - delta - eps) * Fbar}")
                            for t in range(1, n):
                                den = q["Dbar"][t] + g[t] - delta * phi[t] - eta * min(t, n - t)
                                if den > 1e-12:
                                    cnt("b_cuts")
                                    ub = ((1 + delta) * q["Ebar"][t] + g[t] + g[n - t]) / den
                                    if F > ub + 1e-8:
                                        fails.append(f"T7b {form} {seed} mult={mult} t={t}: {F} > {ub}")
                            m1 = [hv[s] - q["Pbot"][s] + delta * phi[s] + eta * min(s, n - s) for s in range(1, n)]
                            m2 = [hv[s] - q["Pbot"][s] - delta * phi[s] - eta * min(s, n - s) for s in range(1, n)]
                            if all(g[s] >= m1[s - 1] for s in range(1, n)):
                                cnt("c_cap_cases")
                                if F < 1 - 1e-8: fails.append(f"T7c cap {form} {seed} mult={mult}: {F}")
                            if any(g[s] < m2[s - 1] - 1e-12 for s in range(1, n)):
                                cnt("c_below_cases")
                                if F > 1 - 1e-9: fails.append(f"T7c below {form} {seed} mult={mult}: {F}")
                            rec["rows"].append(dict(form=form, mult=mult, kappa=kap, F=F, Fbar=Fbar, a_informative=info))
                    f.write(json.dumps(rec) + "\n")
                    cnt("ventures"); mx("max_delta", delta); mx("max_eta", eta)
    f.close()
    return fails, st


if __name__ == "__main__":
    t0 = time.time()
    fails, st = run()
    summ = dict(failed_checks=len(fails), fails=fails[:40], stats=st, seconds=round(time.time() - t0, 1),
                master_seed=al.MASTER)
    json.dump(summ, open(SUM, "w"), indent=1)
    print(json.dumps(summ, indent=1))
    sys.exit(0 if not fails else 1)
