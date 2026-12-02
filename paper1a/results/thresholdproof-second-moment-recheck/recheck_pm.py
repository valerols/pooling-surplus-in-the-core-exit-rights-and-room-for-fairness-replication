import math
from flint import arb, acb, ctx
from scipy.special import log_ndtr, ndtr
from scipy.optimize import minimize_scalar

def _tau(c):
    r = minimize_scalar(lambda t: t*t/2 + log_ndtr(c - t), bounds=(-10, 200), method='bounded')
    t = r.x
    if abs(t - c) < 0.4:
        t = c + 0.4 if t >= c else c - 0.4
    return t

def lnlow_est(m, cf):
    R2 = m*(m-1)*cf*cf
    a = 0.5*math.log(m) + (m-1)*math.log(m*cf) - math.lgamma(m) - (m-1)/2*math.log(2*math.pi) - R2/2
    b = m*(math.log(cf) - cf*cf/8 - 0.5*math.log(2*math.pi))
    q = 1 - m*(1 - float(ndtr(cf)))
    v = max(a, b, math.log(q) if q > 0 else -1e300)
    return min(v, 0.0)

def p_m(m, c, relbits=44, prec=None):
    cf = float(c)
    tau = _tau(cf)
    lnM = tau*tau/2 + float(log_ndtr(cf - tau))
    lnlow = lnlow_est(m, cf)
    cancel = max(0.0, (m*lnM - lnlow)/math.log(2))
    old = ctx.prec
    ctx.prec = prec or int(72 + cancel + relbits)
    try:
        ca = arb(c); ta = arb(tau); s2 = arb(2).sqrt(); I = acb(0, 1); sqpi = arb.pi().sqrt()
        pref = (ca*ta - ca*ca/2).exp()/2
        pos = tau > cf
        half = acb(0.5); 
        def erfcx_pos(z):
            return (z*z).hypgeom_u(half, half)/sqpi
        def integrand(x, analytic):
            z = (ta - ca + I*x)/s2
            if analytic:
                re = z.real
                if re.contains(0):
                    return acb('nan')
            if pos:
                e = erfcx_pos(z)
            else:
                e = 2*(z*z).exp() - erfcx_pos(-z)
            return (pref*(I*ca*x).exp()*e)**m
        lnB = math.log(2) + tau*tau/2 - (cf - tau)**2/2 - 0.5*math.log(2*math.pi)
        target = lnlow - relbits*math.log(2)
        def ltail(X):
            l1 = m*math.log(2) + m*lnB + (1-m)*math.log(X) - math.log(m-1)
            l2 = m*math.log(2) + m*tau*tau/2 - m*X*X/2 - math.log(m*X) if cf > tau else -1e300
            return max(l1, l2) + 0.7
        sc = max(1.0, abs(tau - cf))
        X = 2*sc
        while ltail(X) >= target: X *= 1.25
        pieces = [0.0]; w = sc/2
        while pieces[-1] < X:
            pieces.append(min(pieces[-1] + w, X))
            if pieces[-1] >= 2*sc: w *= 1.5
        npc = len(pieces) - 1
        absscale = arb(2)**int(math.floor(target/math.log(2)))
        tot = acb(0)
        for a, b in zip(pieces[:-1], pieces[1:]):
            tot += acb.integral(integrand, a, b, abs_tol=absscale/(2*npc), eval_limit=10**6)
        Xa = arb(X)
        Ba = 2*(ta*ta/2).exp()*(-(ca - ta)**2/2).exp()/(2*arb.pi()).sqrt()
        tail = arb(2)**m*(Ba**m*Xa**(1-m)/(m-1))
        if cf > tau:
            tail += arb(2)**m*(m*ta*ta/2).exp()*(-m*Xa*Xa/2).exp()/(m*Xa)
        val = 2*tot.real + arb(0, tail.upper())
        return (arb(m)/(2*arb.pi())).sqrt()*val
    finally:
        ctx.prec = old
