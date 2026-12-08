"""Checks of the welfare-cost insertion (review).

Not a proof input. It recomputes (1) the number 1/(18 Th) for weights one and two in equal
shares, (2) the algebra of the constants c, C, C_gamma and of the thresholds with sympy, and
(3) the deterministic inequalities of Steps 2 to 4 of the proof of Proposition 4 in the limit
game (T = 1, delta = eta = 0, x* = equal split), and Step 3 of the proof of Remark 14 there,
on random weight vectors. Master seed 20261116; the seed of each draw is printed.
Run: python check_insertion.py  (numpy, scipy, sympy). About ten seconds.
"""
import math, itertools, sys
import numpy as np
import sympy as sp

MASTER = 20261116
out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

rho = sp.Rational(1, 2); wL, wH = 1, 2
wbar = rho * wH + (1 - rho) * wL
Th = rho * (wH / wbar) * sp.log(wH / wbar) + (1 - rho) * (wL / wbar) * sp.log(wL / wbar)
tau, beta = sp.symbols('tau beta', positive=True)
share_lim = tau * (1 - wL / wbar) / (2 * beta * Th)
MAD = sp.Rational(1, 3)
nF_lim = tau / (beta * MAD)
ratio = sp.simplify(share_lim / nF_lim)
say("Th =", sp.N(Th, 12), " 1/(18 Th) =", sp.N(1 / (18 * Th), 12), " ratio from formulas =", sp.N(ratio, 12))
assert abs(float(ratio) - float(1 / (18 * Th))) < 1e-12
say("MAD check:", sp.Rational(2) * rho * (1 - rho) * (wH - wL) / wbar, "nF limit 3 tau/beta:", sp.simplify(nF_lim))

om, M = sp.symbols('omega MAD', positive=True)
c0 = tau / (2 * sp.sqrt(2 * sp.pi)); a2 = beta / (4 * sp.sqrt(2 * sp.pi))
C_up = sp.simplify(2 * (tau / beta) * (1 - 1 / om) / (M**2 / (4 * om)))
c_lo = sp.simplify((tau / (2 * beta)) * M / 4 / (2 * sp.log(om)))
Cg = sp.simplify(16 * c0 * om**2 / (a2 * M**2))
say("C =", C_up, " equals 8 tau (omega-1)/(beta MAD^2):", sp.simplify(C_up - 8 * tau * (om - 1) / (beta * M**2)) == 0)
say("c =", c_lo, " equals tau MAD/(16 beta ln omega):", sp.simplify(c_lo - tau * M / (16 * beta * sp.log(om))) == 0)
say("C_gamma =", Cg, " equals 32 tau omega^2/(beta MAD^2):", sp.simplify(Cg - 32 * tau * om**2 / (beta * M**2)) == 0)
say("bracket:", sp.Rational(3, 4) * sp.Rational(5, 6) * M / 2 - 2 * M / 32, "= MAD/4")
eta = a2 * (om - 1) / (3 * om**2)
say("upper error term at eta bound / (1-1/omega):", sp.simplify(eta * om / a2 / (1 - 1 / om)), "= 1/3")
b = 128 * om * tau / (beta * M)
say("second-order term per wbar:", sp.simplify(4 * om * (tau / beta) / b), "= MAD/32")
cs, th = sp.symbols('c_star theta', positive=True)
say("delta at theta = 48/c_star:", sp.simplify(sp.sqrt(3 / (cs * (48 / cs)))))
say("b/n from Step 3 count = MAD/(2(1-1/omega)); e_0 = MAD/(2(omega-1)); ratio =",
    sp.simplify((M / (2 * (1 - 1 / om))) / (M / (2 * (om - 1)))), "(>= 1 iff omega >= 1); MAD/2 >= e_0 iff omega >= 2")

def h(s, t):
    return (s * math.sqrt(1 + t) - math.sqrt(s * s + s * t)) / math.sqrt(2 * math.pi)
fails = 0; count = 0
for draw in range(400):
    seed = [MASTER, draw]
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 40)); t_ = float(rng.choice([1 / 16, 0.25, 1.0, 4.0]))
    kind = draw % 3
    if kind == 0:
        w = rng.uniform(1, 5, n)
    elif kind == 1:
        k = int(rng.integers(1, n)); w = np.array([2.0] * k + [1.0] * (n - k))
    else:
        w = np.exp(rng.normal(0, 0.6, n))
    if np.allclose(w, w[0]):
        continue
    count += 1
    vbar = h(n, t_) / n; c0n = t_ / (2 * math.sqrt(2 * math.pi))
    phi = lambda s: s * vbar - h(s, t_)
    kap = lambda s: 2 / (math.sqrt(1 + t_ / s) + math.sqrt(1 + t_ / n))
    for s in range(1, n):
        if abs(phi(s) - c0n * (1 - s / n) * kap(s)) > 1e-12: fails += 1; say("phi identity fails", seed, s)
    ws = np.sort(w); wbar_ = w.mean(); W = w.sum()
    lhs = sum((1 - k / n) * (ws[k] - ws[k - 1]) for k in range(1, n))
    if abs(lhs - (wbar_ - ws[0])) > 1e-10: fails += 1; say("sum identity fails", seed)
    A = sum((ws[k] - ws[k - 1]) * phi(k) for k in range(1, n))
    if A > c0n * (wbar_ - ws[0]) + 1e-12: fails += 1; say("A_n bound fails", seed)
    b_ = int((w <= wbar_).sum()); tt = n - b_
    xb = np.array([h(b_, t_) / b_] * b_ + [(h(n, t_) - h(b_, t_)) / tt] * tt)
    cs_ = np.cumsum(np.sort(xb))
    for s in range(1, n):
        if cs_[s - 1] < h(s, t_) - 1e-12: fails += 1; say("x^b not in core", seed, s)
    order = np.argsort(w, kind='stable'); y = np.zeros(n)
    y[order[:b_]] = -phi(b_) / b_; y[order[b_:]] = phi(b_) / tt
    lo = w[order[:b_]].mean()
    if abs((w * y).sum() - c0n * kap(b_) * (wbar_ - lo)) > 1e-10: fails += 1; say("sum w y fails", seed)
    if (y**2).sum() > c0n**2 / b_ + 1e-14: fails += 1; say("sum y^2 fails", seed)
    Thn = np.mean((w / wbar_) * np.log(w / wbar_)); MADn = np.mean(abs(w / wbar_ - 1)); omg = w.max() / w.min()
    if not (MADn**2 / (2 * omg) - 1e-14 <= Thn <= math.log(omg) + 1e-14): fails += 1; say("Th bounds fail", seed)
    if not (b_ >= n * MADn / (2 * (1 - 1 / omg)) - 1e-9 and tt >= n * MADn / (2 * (omg - 1)) - 1e-9): fails += 1; say("sizes fail", seed)
    for q in range(1, n):
        if phi(q + 1) - phi(q) > phi(q) / q + 1e-13 or phi(q) / q > c0n / q + 1e-13: fails += 1; say("h1 fails", seed, q)
say(f"limit-game checks: {count} weight vectors, failures {fails}")
w = np.array([1.0, 1.0, 1.5, 1.5]); wb = w.mean(); MADn = np.mean(abs(w / wb - 1)); om_ = 1.5
say("omega = 1.5 example: n MAD/2 =", 4 * MADn / 2, " e_0 n =", 4 * MADn / (2 * (om_ - 1)), " actual n - t =", int((w <= wb).sum()))
open(__file__.replace('check_insertion.py', 'output.txt'), 'w').write("\n".join(out) + "\n")
sys.exit(1 if fails else 0)
