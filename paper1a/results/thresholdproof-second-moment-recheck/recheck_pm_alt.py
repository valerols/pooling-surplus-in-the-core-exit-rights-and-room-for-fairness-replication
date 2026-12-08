import math
from flint import arb, acb, ctx
from scipy.special import log_ndtr
from scipy.optimize import minimize_scalar

def _tau(c):
    r = minimize_scalar(lambda t: t*t/2 + log_ndtr(c - t), bounds=(-10, 50), method='bounded')
    return min(r.x, c - 2.0)

def p_m(m, c, relbits=40):
    cf = float(c)
    tau = _tau(cf)
    lnM = tau*tau/2 + float(log_ndtr(cf - tau))
    R2 = m*(m-1)*cf*cf
    lnlow = (0.5*math.log(m) + (m-1)*math.log(m*cf) - math.lgamma(m) - (m-1)/2*math.log(2*math.pi) - R2/2)
    lnlow = max(lnlow, m*(math.log(cf) - cf*cf/8 - 0.5*math.log(2*math.pi)))
    from scipy.special import ndtr
    q = 1 - m*(1 - float(ndtr(cf)))
    if q > 0: lnlow = max(lnlow, math.log(q))
    lnlow = min(lnlow, 0.0)
    cancel = max(0.0, (m*lnM - lnlow)/math.log(2))
    old = ctx.prec
    ctx.prec = int(64 + cancel + relbits)
    try:
        ca = arb(c); ta = arb(tau); s2 = arb(2).sqrt(); I = acb(0, 1)
        def integrand(x, analytic):
            t = x - I*ta
            return ((-(t*t)/2).exp() * (-(ca - I*t)/s2).erfc() / 2)**m
        lnB = math.log(2) + tau*tau/2 - (cf - tau)**2/2 - 0.5*math.log(2*math.pi)
        target = lnlow - relbits*math.log(2)
        def ltail(X):
            l1 = m*math.log(2) + m*lnB + (1-m)*math.log(X) - math.log(m-1)
            l2 = m*math.log(2) + m*tau*tau/2 - m*X*X/2 - math.log(m*X)
            return max(l1, l2) + 0.7
        X = 2.0
        while ltail(X) >= target: X += 1.0
        absscale = arb(2)**int(math.floor(target/math.log(2)))
        tot = acb(0)
        n = int(math.ceil(X))
        for k in range(n):
            a, b = float(k), float(min(k+1, X))
            tot += acb.integral(integrand, a, b, abs_tol=absscale/(2*n), eval_limit=10**6)
        Xa = arb(X)
        Ba = 2*(ta*ta/2).exp()*(-(ca - ta)**2/2).exp()/(2*arb.pi()).sqrt()
        tail = arb(2)**m*(Ba**m*Xa**(1-m)/(m-1) + (m*ta*ta/2).exp()*(-m*Xa*Xa/2).exp()/(m*Xa))
        val = 2*tot.real + arb(0, tail.upper())
        res = (arb(m)/(2*arb.pi())).sqrt()*val
        return res
    finally:
        ctx.prec = old
