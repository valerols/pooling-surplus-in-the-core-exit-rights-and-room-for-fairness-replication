"""Second independent check of a working note: small independent checks.

A. Lemma 3.1, Step 1: the constants 59/384, |z| <= x^2, and the bound
   |rho(u)| <= u^4 L(u)/12 + C_0 beta_4^(5/4) |u|^5 with an explicit C_0, on random skewed discrete laws (exact
   characteristic functions, complex double precision; computed).
B. Lemma 6.2: brute force over multisets of labelled cycles on 3 rows and 3 members (exact rationals; computed).
C. Proposition N(a): the Gaussian-tail inequality used for s = sqrt(ln n)/2, and the tilt bound
   |m_n(h)| <= 2 e^(4 C_h) sigma^2 |h| for |h| M_n <= C_h on two laws (numerical quadrature; computed).
Master seed 20261207 (numpy default_rng). Run: python3 recheck_second.py <output.json>
"""
import sys, json, itertools, math
from fractions import Fraction as F
import numpy as np
from scipy import integrate, stats

MASTER = 20261207
out = {"master_seed": MASTER}

cross = [F(1,6), F(1,48), F(1,24), F(1,72), F(1,288), F(1,144), F(1,4608), F(1,1152), F(1,1152)]
z_max = F(59,384)
C0 = sum(cross)/2 + F(1,2) * (1/(3*(1 - z_max)))
C0 = float(C0)
rng = np.random.default_rng([MASTER, 1])
worst = 0.0; worst_z = 0.0; worst_zx = 0.0; nlaws = 400
for k in range(nlaws):
    m = rng.integers(2, 8)
    pts = rng.standard_t(df=rng.uniform(4.2, 8), size=m) * rng.uniform(0.3, 3) + rng.exponential(1, size=m) * rng.uniform(0, 3)
    w = rng.dirichlet(np.ones(m))
    pts = pts - np.dot(w, pts); pts = pts / math.sqrt(np.dot(w, pts**2))
    b4 = np.dot(w, pts**4); k3 = np.dot(w, pts**3); k4 = b4 - 3
    u0 = 1/(2*b4**0.25)
    for u in np.linspace(1e-3, u0, 200):
        phi = np.dot(w, np.exp(1j*u*pts))
        zz = phi - 1; x = b4**0.25*u
        worst_z = max(worst_z, abs(zz)); worst_zx = max(worst_zx, abs(zz)/x**2)
        rho = np.log(phi) - (-u**2/2 + k3*(1j*u)**3/6 + k4*u**4/24)
        L = np.dot(w, pts**4*np.minimum(1, np.abs(u*pts)))
        excess = max(0.0, abs(rho) - u**4*L/12)
        worst = max(worst, excess/(b4**1.25*u**5))
out["A"] = {"sum_pieces_at_half": str(F(1,8)+F(1,48)+F(1,384)+F(1,192)), "below_one_fifth": F(59,384) < F(1,5),
            "explicit_C0": C0, "laws": nlaws, "u_points_per_law": 200,
            "max_excess_ratio": worst, "max_abs_z": worst_z, "max_abs_z_over_x2": worst_zx,
            "pass": bool(worst <= C0 and worst_z < 0.2 and worst_zx <= 1)}

def order(mp, q):
    return {(1,0):1, (0,1):2, (1,1):1}.get((mp,q), 0)
def varpi(mp, q):
    m = mp + 2*q; o = order(mp, q)
    return min(F(m+o, 2), F(2)), F(m+o,2) - F(max(m+o-4,0),2)
table_ok = all(varpi(a,b)[0] == varpi(a,b)[1] for a in range(0,13) for b in range(0,7) if a+2*b>0)
rows, mems = range(3), range(3)
def cycles(maxlen):
    cs = []
    for t in rows:
        for i in mems: cs.append(((t,), (i,)))
    for k in range(2, maxlen+1):
        for ts in itertools.permutations(rows, k):
            for is_ in itertools.permutations(mems, k):
                cs.append((ts, is_))
    return cs
def analyse(fam):
    mp, q, cyc_slots = {}, {}, []
    for ts, is_ in fam:
        k = len(ts)
        if k == 1:
            e = (ts[0], is_[0]); q[e] = q.get(e,0)+1; cyc_slots.append(frozenset([e]))
        else:
            sl = []
            for j in range(k):
                for e in ((ts[j], is_[j]), (ts[j], is_[(j+1)%k])):
                    mp[e] = mp.get(e,0)+1; sl.append(e)
            cyc_slots.append(frozenset(sl))
    edges = set(mp)|set(q)
    parent = {}
    def find(a):
        while parent.setdefault(a,a) != a: a = parent[a]
        return a
    for (t,i) in edges: parent[find(('r',t))] = find(('m',i))
    comps = {}
    for e in edges: comps.setdefault(find(('r',e[0])), []).append(e)
    total_gap = F(0); kinds_ok = True
    for es in comps.values():
        verts = {('r',t) for t,_ in es} | {('m',i) for _,i in es}
        w = sum(varpi(mp.get(e,0), q.get(e,0))[0] for e in es)
        gap = w - len(verts)
        total_gap += gap
        kind = None
        if len(es) == 1 and mp.get(es[0],0) == 0:
            kind = {1:'G2', 2:'G1'}.get(q[es[0]], 'G5')
        elif all(q.get(e,0)==0 for e in es) and len(es) == len(verts) and all(
                sum(1 for e in es if (('r',e[0])==v or ('m',e[1])==v)) == 2 for v in verts):
            vals = {mp[e] for e in es}
            cs = [c for c in cyc_slots if c <= set(es)]
            if vals == {1} and len(cs) == 1 and cs[0] == frozenset(es): kind = 'G4'
            if vals == {2} and len(cs) == 2 and all(c == frozenset(es) for c in cs): kind = 'G3'
        if (gap == 0) != (kind is not None): kinds_ok = False
        if gap < 0: kinds_ok = False
    return total_gap, kinds_ok, comps, q
countB = 0; failB = 0; g5 = 0; min_pos_gap = F(10)
for maxlen, pmax in ((3,3),(2,4)):
    cs = cycles(maxlen)
    for p in range(1, pmax+1):
        for fam in itertools.combinations_with_replacement(cs, p):
            gap, ok, comps, q = analyse(fam)
            countB += 1
            if not ok: failB += 1
            if gap > 0: min_pos_gap = min(min_pos_gap, gap)
            if any(v >= 3 for v in q.values()) and gap == 0: g5 += 1
out["B"] = {"table_identity_ok": table_ok, "families": countB, "failures": failB,
            "families_with_equality_and_a_G5_component": g5, "min_positive_gap": str(min_pos_gap),
            "pass": bool(table_ok and failB == 0 and min_pos_gap >= F(1,2))}

ns = [int(10**e) for e in np.arange(2, 13, 0.25)]
tail_ok = []
for n in ns:
    s = math.sqrt(math.log(n))/2
    lhs = stats.norm.sf(s); mills = stats.norm.pdf(s)*s/(1+s*s); rhs = n**(-1/8)/(4*math.sqrt(math.log(n)))
    tail_ok.append(bool(lhs >= mills >= 2*rhs))
def law_N1():
    s0 = 0.5; e2 = math.e**2
    S = lambda x: s0*(e2/x)**4*(2/math.log(x))**2.5
    dens = lambda x: (1-s0)/(2*e2) if abs(x) <= e2 else -0.5*(S(abs(x)*(1+1e-7))-S(abs(x)))/(abs(x)*1e-7)
    return dens, [-e2, e2]
def law_skew():
    d = stats.lognorm(0.6); mu = d.mean()
    return (lambda x: d.pdf(x+mu)), [-mu, 0.0]
res = []
for name, (dens, brk) in (("N1", law_N1()), ("lognormal_shifted", law_skew())):
    for M in (10.0, 50.0, 300.0):
        pts = sorted(set([-M, M] + [b for b in brk if -M < b < M]))
        def E(fun):
            return sum(integrate.quad(lambda y: fun(y)*dens(y), a, b, limit=200)[0] for a, b in zip(pts[:-1], pts[1:]))
        Z = E(lambda y: 1.0); mn = E(lambda y: y)/Z
        var_full = sum(integrate.quad(lambda y: y*y*dens(y), a, b, limit=200)[0] for a, b in
                       zip([-1e4]+pts, pts+[1e4]) if a < b)
        sigma2 = var_full
        for Ch in (0.25, 1.0, 2.0):
            h = Ch/M
            Zh = E(lambda y: math.exp(h*(y-mn))); mh = E(lambda y: (y-mn)*math.exp(h*(y-mn)))/Zh
            bound = 2*math.exp(4*Ch)*sigma2*h
            res.append({"law": name, "M": M, "C_h": Ch, "m_n(h)": mh, "bound": bound, "ok": bool(abs(mh) <= bound)})
first = next(i for i in range(len(ns)) if all(tail_ok[i:]))
out["C"] = {"n_grid": [ns[0], ns[-1], len(ns)], "tail_inequality_holds_from_n": ns[first],
            "ratio_limit_4_over_sqrt_2pi": 4/math.sqrt(2*math.pi), "tilt": res,
            "pass": bool(first < len(ns) - 1 and all(r["ok"] for r in res))}
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
print(json.dumps({k: (v.get("pass") if isinstance(v, dict) else v) for k, v in out.items()}))
print(out["A"]); print(out["B"]); print({k: v for k, v in out["C"].items() if k != "tilt"})
