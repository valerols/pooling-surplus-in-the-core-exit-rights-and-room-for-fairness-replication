r"""threeway_cert_lib.py: interval (ball) arithmetic primitives for the certificate of the infimum in Proposition 22
(Proposition 36 (prop:threeway)). Arb through python-flint. Plan: results/certificate-families/PREREG-threeway-infimum.md; proof note:
a working note. Every function returns Arb balls that contain the true value.

The triangle T(kappa) = {x in R^2 : q_a . x <= c, a = 1, 2, 3}, c = 2 kappa/sqrt3, q_a the rows of Q (|q_a|^2 = 2/3),
has inradius r = sqrt2 kappa, side 2 sqrt6 kappa, circumradius 2 sqrt2 kappa, apex (0, 2r) and base y = -r. In the
coordinates (x, y), T = {-r <= y <= 2r, |x| <= h(y)}, h(y) = (2r - y)/sqrt3.

Primitives on a cell [kl, kr] of kappa (kappa enters as a ball containing the cell, through integrals over a fixed
domain, so the enclosures hold for every kappa in the cell):
  p3 = P(d in T) (increasing in kappa: lower bound at kl, upper at kr, each a point integral),
  alpha = E[(x^2 - 1) 1_T], M3 = E[Im z^3 1_T], M4 = E[(|z|^4 - 8|z|^2 + 8) 1_T], M5 = E[Im z^3 (|z|^2 - 8) 1_T]
  (z = x + iy, Im z^3 = 3x^2 y - y^3), and the angle functions of the Hermite majorant
  G0(th) = E[g0^2], G1(th) = E[g1^2], G2(th) = E[g2^2]/2, g_k(t) = E[He_k(s) 1{t u + s w in T}], u = (cos th, sin th),
  w = (-sin th, cos th), with their supremum (G0, G1, G2) or infimum (G0 + G1 + G2) over th, certified by values at
  points and a Lipschitz bound in th (lemma_lipschitz below).
"""
import math
from flint import arb, acb, ctx

ctx.prec = 64
PI = arb.pi()
SQ2, SQ3, SQ6 = arb(2).sqrt(), arb(3).sqrt(), arb(6).sqrt()
SQ2PI = (2 * PI).sqrt()
ASQ2, ASQ3 = acb(SQ2), acb(SQ3)
ASQ2PI = acb(SQ2PI)
Q = [(1 / SQ2, 1 / SQ6), (-1 / SQ2, 1 / SQ6), (arb(0), -2 / SQ6)]
C1 = 2 / SQ3
CORNERS = [(arb(0), 2 * SQ2), (SQ6, -SQ2), (-SQ6, -SQ2)]
E_ABS_Z = (2 / PI).sqrt()
E_ABS_Z2M1 = 4 * (-arb(1) / 2).exp() / SQ2PI


def cell_ball(kl, kr):
    return arb(kl).union(arb(kr))


def phi(x):
    return (-(x * x) / 2).exp() / ASQ2PI


def integ(f, a=0, b=1, tol=1e-9):
    return acb.integral(f, a, b, rel_tol=tol, abs_tol=tol * 1e-2, eval_limit=200000).real


def _moment_integrand(kap, which):
    """Integrand in u in [-1, 2] (y = r u) of E[f 1_T] for the five moments; kap an acb (ball)."""
    r = ASQ2 * kap

    def f(u, an):
        y = r * u
        h = r * (2 - u) / ASQ3
        X0 = (h / ASQ2).erf()
        ph = phi(h)
        X2 = X0 - 2 * h * ph
        X4 = 3 * X2 - 2 * h * h * h * ph
        w = r * phi(y)
        if which == "p3":
            v = X0
        elif which == "alpha":
            v = X2 - X0
        elif which == "M3":
            v = 3 * y * X2 - y * y * y * X0
        elif which == "M4":
            y2 = y * y
            v = X4 + 2 * y2 * X2 + y2 * y2 * X0 - 8 * (X2 + y2 * X0) + 8 * X0
        elif which == "M5":
            y2 = y * y
            v = 3 * y * (X4 + y2 * X2) - y * y2 * (X2 + y2 * X0) - 8 * (3 * y * X2 - y * y2 * X0)
        return w * v
    return f


def moment(kap, which, tol=1e-10):
    return integ(_moment_integrand(acb(kap), which), -1, 2, tol)


def _pieces(th_frac):
    """Frame at angle th = th_frac * pi/6, the corner projections and the active constraints on each piece."""
    th = PI * arb(th_frac) / 6
    ct, st = th.cos(), th.sin()
    u, w = (ct, st), (-st, ct)
    a = [q[0] * u[0] + q[1] * u[1] for q in Q]
    b = [q[0] * w[0] + q[1] * w[1] for q in Q]
    tc = sorted([P[0] * u[0] + P[1] * u[1] for P in CORNERS], key=lambda z: float(z.mid()))
    pieces = []
    for ta, tb in ((tc[0], tc[1]), (tc[1], tc[2])):
        if float(tb.mid()) - float(ta.mid()) < 1e-15:
            continue
        tm = 0.5 * (float(ta.mid()) + float(tb.mid()))
        his = [((float(C1.mid()) - float(a[i].mid()) * tm) / float(b[i].mid()), i) for i in range(3) if float(b[i].mid()) > 1e-9]
        los = [((float(C1.mid()) - float(a[i].mid()) * tm) / float(b[i].mid()), i) for i in range(3) if float(b[i].mid()) < -1e-9]
        pieces.append((ta, tb, min(his)[1], max(los)[1]))
    return a, b, pieces


def angle_G(kap, th_frac, tol=1e-9):
    """(G0, G1, G2) at angle th_frac * pi/6 for every kappa in the ball kap. Chord in the w direction at t = kap tau:
    kap [lo1(tau), hi1(tau)], with hi1, lo1 the chord of T(1)."""
    a, b, pieces = _pieces(th_frac)
    K = acb(kap)
    out = [arb(0), arb(0), arb(0)]
    for ta, tb, ih, il in pieces:
        A, B = acb(ta), acb(tb)
        ah, bh, al, bl = acb(a[ih]), acb(b[ih]), acb(a[il]), acb(b[il])
        c1 = acb(C1)
        for k in range(3):
            def f(v, an, k=k):
                tau = A + (B - A) * v
                hi = K * (c1 - ah * tau) / bh
                lo = K * (c1 - al * tau) / bl
                if k == 0:
                    g = ((hi / ASQ2).erf() - (lo / ASQ2).erf()) / 2
                    wgt = 1
                elif k == 1:
                    g = phi(lo) - phi(hi)
                    wgt = 1
                else:
                    g = lo * phi(lo) - hi * phi(hi)
                    wgt = acb(1) / 2
                return (B - A) * K * phi(K * tau) * g * g * wgt
            out[k] += integ(f, 0, 1, tol)
    return out


def _side_integrals(kl, kr):
    """Upper bounds, for every kappa in [kl, kr], of phi(r) times the integrals over a side (|tau| <= A) of
    phi(tau) w(tau) for w = |tau|, |tau|(r + |tau|), |tau|(1 + r^2 + tau^2), 1, r + |tau|, 1 + r^2 + tau^2, with
    r = sqrt2 kappa the inradius and A = sqrt6 kappa half the side. phi(r) decreases and the integrals increase in
    kappa, so phi(r) is taken at kl and the integrals at kr."""
    kl, kr = arb(kl), arb(kr)
    r = SQ2 * kr; A = SQ6 * kr
    pr = (-(SQ2 * kl) ** 2 / 2).exp() / SQ2PI
    p0 = 1 / SQ2PI; pA = (-(A * A) / 2).exp() / SQ2PI
    I1 = 2 * (p0 - pA)
    I2 = (A / SQ2).erf() - 2 * A * pA
    I3 = 2 * (2 * p0 - (A * A + 2) * pA)
    I0 = (A / SQ2).erf()
    return pr, dict(t=I1, t_rt=r * I1 + I2, t_1r2t2=(1 + r * r) * I1 + I3, one=I0, r_t=r * I0 + I1,
                    one_r2_t2=(1 + r * r) * I0 + I2)


def lipschitz_theta(kl, kr):
    """Lipschitz constants in th of G0, G1, G2 for every kappa in [kl, kr] (proof note, Lemma 10). Rotating the
    frame moves a boundary point x of T with normal speed |tau|, tau its coordinate along its side from the
    midpoint; |s| <= |x| <= r + |tau| and |s^2 - 1| <= 1 + |x|^2 on the boundary. With two boundary pieces of the
    region in (t, s, s') and three sides:
    L0 = 6 phi(r) int phi |tau|, L1 = 6 phi(r) int phi |tau| (r + |tau|) E|Z|, L2 = 3 phi(r) int phi |tau|
    (1 + r^2 + tau^2) E|Z^2 - 1|."""
    pr, I = _side_integrals(kl, kr)
    return 6 * pr * I["t"], 6 * pr * I["t_rt"] * E_ABS_Z, 3 * pr * I["t_1r2t2"] * E_ABS_Z2M1


def lipschitz_kappa(kl, kr):
    """Lipschitz constants in kappa of G0, G1, G2 on [kl, kr] (proof note, Lemma 10): the sides move outward at
    speed sqrt2 and grow, so with the side at its largest: L0 = 6 sqrt2 phi(r) int phi, L1 = 6 sqrt2 phi(r)
    int phi (r + |tau|) E|Z|, L2 = 3 sqrt2 phi(r) int phi (1 + r^2 + tau^2) E|Z^2 - 1|."""
    pr, I = _side_integrals(kl, kr)
    return 6 * SQ2 * pr * I["one"], 6 * SQ2 * pr * I["r_t"] * E_ABS_Z, 3 * SQ2 * pr * I["one_r2_t2"] * E_ABS_Z2M1


_GCACHE = {}


def G_point(k, fr):
    key = (k, fr)
    if key not in _GCACHE:
        _GCACHE[key] = angle_G(arb(k), fr, tol=1e-8)
    return _GCACHE[key]


def angle_extremes(kl, kr, tol=(4e-5, 1e-4, 1e-4, 1e-4), n0=8, max_depth=26):
    """Certified sup over (kappa, th) in [kl, kr] x R of G0, G1, G2 and inf of G0 + G1 + G2.
    th ranges over [0, pi/6] (period pi/3 and G_k(pi/3 - th) = G_k(th); proof note, Lemma 10). Values at the corners
    (kappa in {kl, kr}, th an exact dyadic fraction of pi/6) and Lipschitz bounds in th and in kappa: on
    [kl, kr] x [ta, tb] a function lies below the largest corner value plus (Lk (kr - kl) + Lt (tb - ta))/2."""
    Lt = lipschitz_theta(kl, kr); Lk = lipschitz_kappa(kl, kr)
    Lt = [float(x.upper()) for x in Lt]; Lk = [float(x.upper()) for x in Lk]
    Lt.append(sum(Lt)); Lk.append(sum(Lk))
    hk = kr - kl
    w6 = math.pi / 6 * (1 + 1e-12)

    def F(fr, j, sense):
        vals = []
        for k in (kl, kr):
            g = G_point(k, fr)
            x = g[j] if j < 3 else g[0] + g[1] + g[2]
            vals.append(float(x.upper()) if sense == "sup" else float(x.lower()))
        return max(vals) if sense == "sup" else min(vals)

    results = []
    for j, sense in ((0, "sup"), (1, "sup"), (2, "sup"), (3, "inf")):
        sg = 1 if sense == "sup" else -1
        stack = [(i / n0, (i + 1) / n0, 0) for i in range(n0)]
        best = sg * max(sg * F(i / n0, j, sense) for i in range(n0 + 1))
        settled = []
        while stack:
            fa, fb, d = stack.pop()
            ex = (Lk[j] * hk + Lt[j] * w6 * (fb - fa)) / 2 * (1 + 1e-9)
            bd = (max(F(fa, j, sense), F(fb, j, sense)) + ex) if sense == "sup" else (min(F(fa, j, sense), F(fb, j, sense)) - ex)
            if sg * (bd - best) <= tol[j] + Lk[j] * hk / 2 or d >= max_depth:
                settled.append(bd)
                continue
            fm = 0.5 * (fa + fb)
            v = F(fm, j, sense)
            best = max(best, v) if sense == "sup" else min(best, v)
            stack += [(fa, fm, d + 1), (fm, fb, d + 1)]
        val = max(settled) if sense == "sup" else min(settled)
        val = val + sg * (abs(val) * 1e-12 + 1e-300)
        results.append(val)
    return dict(G0sup=results[0], G1sup=results[1], G2sup=results[2], Gsuminf=results[3])


_BASE = {"alpha": lambda x, y: (x * x + y * y - 2) / 2, "M3": lambda x, y: 3 * x * x * y - y * y * y,
         "M4": lambda x, y: (x * x + y * y) ** 2 - 8 * (x * x + y * y) + 8,
         "M5": lambda x, y: (3 * x * x * y - y * y * y) * (x * x + y * y - 8)}


def moment_lipschitz(kl, kr, which):
    """|d/dkappa E[f 1_T]| on [kl, kr]: the derivative is sqrt2 times the integral of f phi_2 over the boundary, which
    is three times the integral over the base (f invariant under the symmetries of T); enclosed with kappa a ball."""
    K = acb(cell_ball(kl, kr)); r = ASQ2 * K; f = _BASE[which]

    def g(v, an):
        x = r * ASQ3 * (2 * v - 1)
        return 2 * r * ASQ3 * f(x, -r) * phi(x) * phi(r)
    val = 3 * SQ2 * integ(g, 0, 1, 1e-8)
    return float(abs(val).upper()) * (1 + 1e-12)


def cell_primitives(kl, kr, angles):
    """All primitives on the cell [kl, kr] as (lower, upper) floats, rounded outward."""
    out = {}
    pl = moment(arb(kl), "p3"); pu = moment(arb(kr), "p3")
    out["p3"] = (lo(pl), up(pu))
    for nm in ("alpha", "M3", "M4", "M5"):
        a = moment(arb(kl), nm); b = moment(arb(kr), nm); L = moment_lipschitz(kl, kr, nm) * (kr - kl) / 2
        out[nm] = (min(lo(a), lo(b)) - L * (1 + 1e-9), max(up(a), up(b)) + L * (1 + 1e-9))
    if angles:
        out.update(angle_extremes(kl, kr))
    return out


def lo(x):
    v = float(x.lower()); return v - abs(v) * 1e-12 - 1e-300


def up(x):
    v = float(x.upper()); return v + abs(v) * 1e-12 + 1e-300


def iv(pair):
    """An Arb ball containing the closed interval pair = (lower, upper)."""
    return arb(pair[0]).union(arb(pair[1]))
