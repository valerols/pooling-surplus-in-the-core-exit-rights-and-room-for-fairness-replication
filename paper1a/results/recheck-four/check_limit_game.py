"""Recheck spot checks (23 Nov 2026) for Theorem 11 (thm:divide) / Proposition 60 (prop:tight) / Corollary 11 (cor:joint), limit game only.
Exact formulas in mpmath (50 digits); no randomness.
Checks: (1) phi_n(s) = s h(n)/n - h(s) equals c0 (1-s/n) kappa_s; (2) F_inf from Proposition 58(a) (prop:gnw(a)) vs tau/(beta MAD);
(3) d(N_hi) = h(n) MAD/2 and E(t*) = phi(t*)+phi(n-t*); (4) n E(t*)/Dbar(t*) <= tau/((beta - tau/2n) MAD);
(5) r_inf = F_inf Lbar/(2 Pibar) and n(1 - r_inf) bounded."""
from mpmath import mp, mpf, sqrt, pi
mp.dps = 50

def run(tau, weights):
    n = len(weights); B = sqrt(1 + tau); beta = B - 1
    h = lambda s: (s * B - sqrt(s * s + s * tau)) / sqrt(2 * pi) if s > 0 else mpf(0)
    c0 = tau / (2 * sqrt(2 * pi))
    kap = lambda s: 2 / (sqrt(1 + tau / s) + sqrt(1 + tau / mpf(n)))
    err1 = max(abs(s * h(n) / n - h(s) - c0 * (1 - mpf(s) / n) * kap(s)) for s in range(1, n))
    w = sorted([mpf(x) for x in weights], reverse=True); W = sum(w); wb = W / n
    MAD = sum(abs(x / wb - 1) for x in w) / n
    best = mpf(1)
    for t in range(1, n):
        Pt = h(n) * sum(w[:t]) / W
        if Pt > h(n) - h(n - t):
            best = min(best, (h(n) - h(n - t) - h(t)) / (Pt - h(t)))
    Finf = best
    tstar = sum(1 for x in w if x > wb)
    phi = lambda s: s * h(n) / n - h(s)
    d = h(n) * (sum(w[:tstar]) / W - mpf(tstar) / n)
    err3 = abs(d - h(n) * MAD / 2)
    E = h(n) - h(tstar) - h(n - tstar); err3b = abs(E - phi(tstar) - phi(n - tstar))
    Dbar = h(n) * sum(w[:tstar]) / W - h(tstar)
    lhs4 = n * E / Dbar; rhs4 = tau / ((beta - tau / (2 * n)) * MAD)
    Lbar = h(n) * MAD; Pibar = (n - 1) * h(n) - n * h(n - 1)
    rinf = Finf * Lbar / (2 * Pibar)
    return dict(n=n, err_phi=float(err1), nF=float(n * Finf), target=float(tau / (beta * MAD)),
                n_dev=float(n * (n * Finf - tau / (beta * MAD))), err_d=float(err3), err_E=float(err3b),
                ratio4=float(lhs4 / rhs4), n_one_minus_r=float(n * (1 - rinf)))

if __name__ == "__main__":
    for tau in (mpf(1) / 16, mpf(1)):
        for n in (10, 40, 160, 640):
            k = n // 2
            print(float(tau), run(tau, [2] * k + [1] * (n - k)))
        for n in (30, 300):
            ws = [1 + (i % 5) * 0.5 for i in range(n)]
            print(float(tau), 'five-level', run(tau, ws))
