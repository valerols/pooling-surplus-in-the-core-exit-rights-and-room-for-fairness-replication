"""Independent recheck for the independent check of a working note (written by the independent checker,
not derived from the author's script). Master seed 20261207 with numpy default_rng([20261207, 7, part]).
Floating point and exact rationals; nothing here is part of a proof. Parts:
 R1  Lemma 6.2: exhaustive families of 1 to 3 labelled cycles (lengths 1..3) on 3 rows x 3 members, and random
     families of 4 to 7 cycles on 4 rows x 4 members: v <= sum of weights min{(m+o)/2, 2}, gap 0 or >= 1/2, and the
     components with equality are exactly the kinds G1..G5.
 R2  Exact constants of Lemma 3.1 Step 1 and the Taylor bounds of Lemmas 3.1 and 6.1 on a grid (mpmath, 30 digits);
     the bound 0 <= H(a) <= (a^4/8) min{1,|a|} behind the ceiling phi(0)/8 of part (E); the coefficient 41 of Lemma C.
 index  The ledger of part (C) of the note: truncation count and l(eps/sigma, n) for the regular tails, local slopes in
     ln ln n, own quadrature.
 R4  Laws N1 and N2 of Proposition N(d): sigma, the limit of N1, count/k of N2.
 R5  Lemma 3.2: l(zeta, n) under the tilted truncated laws (h = -h_n, 0, h_n) against the bound
     beta_4 n^(-1/4) + (324/sigma^4) tau_4(sigma n^(1/4)/3), for a law with tau_4(x) of order (ln x)^(-2).
 R6  Lemma 4.2: Monte Carlo of n E[|Y|; |Y| > y] against the right side of the lemma at y = 16 sigma sqrt(ln n), and the
     algebra of the constants of steps (3) to (5).
"""
import itertools, json, math, sys, time
from fractions import Fraction as Fr
import numpy as np
import mpmath as mp

MASTER = 20261207
OUT = {}
t0 = time.time()

def order(mp_, q):
    return {(1, 0): 1, (0, 1): 2, (1, 1): 1}.get((mp_, q), 0)

def cycles(rows, members, kmax=3):
    cs = []
    for t in range(rows):
        for i in range(members):
            cs.append(((t,), (i,)))
    for k in range(2, kmax + 1):
        for ts in itertools.permutations(range(rows), k):
            for is_ in itertools.permutations(range(members), k):
                cs.append((ts, is_))
    return cs

def analyse(fam):
    """Return (v, sum of weights as Fraction, list of components (kind, equality))."""
    mprime, qq = {}, {}
    for ts, is_ in fam:
        k = len(ts)
        if k == 1:
            e = (ts[0], is_[0]); qq[e] = qq.get(e, 0) + 1; mprime.setdefault(e, 0)
        else:
            for j in range(k):
                for e in ((ts[j], is_[j]), (ts[j], is_[(j + 1) % k])):
                    mprime[e] = mprime.get(e, 0) + 1; qq.setdefault(e, 0)
    edges = list(mprime)
    parent = {}
    def f(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x
    for (t, i) in edges:
        a, b = f(('r', t)), f(('m', i))
        if a != b: parent[a] = b
    comps = {}
    for e in edges:
        comps.setdefault(f(('r', e[0])), []).append(e)
    v_tot, w_tot, out = 0, Fr(0), []
    for root, es in comps.items():
        verts = {('r', t) for t, _ in es} | {('m', i) for _, i in es}
        v = len(verts)
        w = Fr(0); ex = 0
        for e in es:
            m = mprime[e] + 2 * qq[e]; o = order(mprime[e], qq[e])
            w += min(Fr(m + o, 2), Fr(2)); ex += max(m + o - 4, 0)
        eq = (v == w)
        kind = None
        if len(es) == 1 and mprime[es[0]] == 0:
            qv = qq[es[0]]
            kind = {1: 'G2', 2: 'G1'}.get(qv, 'G5')
        elif all(qq[e] == 0 for e in es) and len(set(mprime[e] for e in es)) == 1 and mprime[es[0]] in (1, 2):
            degs = {}
            for t, i in es:
                degs[('r', t)] = degs.get(('r', t), 0) + 1; degs[('m', i)] = degs.get(('m', i), 0) + 1
            if all(d == 2 for d in degs.values()) and len(es) == v:
                kind = 'G4' if mprime[es[0]] == 1 else 'G3'
        out.append((kind, eq, v, w, ex))
        v_tot += v; w_tot += w
    return v_tot, w_tot, out

def r1():
    cs = cycles(3, 3)
    stats = dict(families=0, violations=0, bad_gap=0, eq_not_listed=0, listed_without_eq=0, eq_pos_excess_not_G5=0,
                 kinds={})
    def visit(fam):
        stats['families'] += 1
        v, w, comps = analyse(fam)
        if v > w: stats['violations'] += 1
        if 0 < w - v < Fr(1, 2): stats['bad_gap'] += 1
        for kind, eq, cv, cw, ex in comps:
            if 0 < cw - cv < Fr(1, 2): stats['bad_gap'] += 1
            if cv > cw: stats['violations'] += 1
            if eq and kind is None: stats['eq_not_listed'] += 1
            if kind is not None and not eq: stats['listed_without_eq'] += 1
            if eq and ex > 0 and kind != 'G5': stats['eq_pos_excess_not_G5'] += 1
            if eq: stats['kinds'][kind] = stats['kinds'].get(kind, 0) + 1
    for r in (1, 2, 3):
        for fam in itertools.product(cs, repeat=r):
            visit(fam)
    exhaustive = stats['families']
    cs4 = cycles(4, 4)
    for p in (4, 5, 6, 7):
        rng = np.random.default_rng([MASTER, 7, 1, p])
        for _ in range(15000):
            fam = []
            for _j in range(p):
                if fam and rng.random() < 0.4:
                    fam.append(fam[rng.integers(len(fam))])
                else:
                    fam.append(cs4[rng.integers(len(cs4))])
            visit(tuple(fam))
    stats['exhaustive_families'] = exhaustive
    stats['cycles_3x3'] = len(cs)
    return stats

def r2():
    res = {}
    res['z_bound'] = str(Fr(1, 8) + Fr(1, 48) + Fr(1, 384) + Fr(1, 192))
    res['z_over_x2'] = str(Fr(1, 2) + Fr(1, 12) + Fr(1, 96) + Fr(1, 48))
    mp.mp.dps = 30
    worst = {}
    xs = [mp.mpf(j) / 40 for j in range(1, 1201)]
    for o in (0, 1, 2, 4):
        w = 0
        for x in xs:
            rem = abs(mp.expj(x) - sum((1j * x) ** k / mp.factorial(k) for k in range(o + 1)))
            if o == 4:
                bound = x ** 4 / 12 * min(1, x)
            else:
                bound = 2 * x ** o / mp.factorial(o) * min(1, x)
            w = max(w, rem / bound)
        worst['order_%d' % o] = float(w)
    res['taylor_worst_ratio'] = worst
    wH = 0
    for x in xs:
        H = 1 - x ** 2 / 2 + x ** 4 / 8 - mp.e ** (-x ** 2 / 2)
        assert H >= -mp.mpf(10) ** -25
        wH = max(wH, H / (x ** 4 / 8 * min(1, x)))
    res['H_worst_ratio'] = float(wH)
    import sympy as sp
    n = sp.symbols('n', positive=True)
    from sympy.utilities.iterables import multiset_partitions
    counts = {}
    for part in multiset_partitions(list(range(6))):
        if all(len(b) >= 2 for b in part):
            key = tuple(sorted(len(b) for b in part))
            counts[key] = counts.get(key, 0) + 1
    res['sixth_moment_block_types'] = {str(k): v for k, v in counts.items()}
    res['sixth_moment_coefficient_sum'] = sum(counts.values())
    return res

class Tail:
    """Pr(|eps| > x) = s (e^2/x)^4 (2/ln x)^a for x >= e^2, uniform body on [-e^2, e^2]; s = 1/2."""
    def __init__(self, a):
        self.a = mp.mpf(a); self.s = mp.mpf(1) / 2; self.x0 = mp.e ** 2
        self.c = self.s * self.x0 ** 4 * 2 ** self.a
        body = 2 * (self.x0 ** 2 / 2 - (1 - self.s) * self.x0 ** 2 / 3)
        tail = mp.quad(lambda t: 2 * self.c * mp.e ** (-2 * t) * t ** (-self.a), [2, 4, 8, 30, mp.inf])
        self.sigma = mp.sqrt(body + tail)
    def lnS(self, lnx):
        return mp.log(self.c) - 4 * lnx - self.a * mp.log(lnx)
    def tau4(self, lnx):
        return self.c * (lnx ** (-self.a) + 4 * lnx ** (1 - self.a) / (self.a - 1))
    def l(self, ln_n):
        """E[(eps/sigma)^4 min(1, |eps|/(sigma sqrt n))] = (E[|eps|^5; |eps|<=B]/B + tau4(B))/sigma^4, B = sigma sqrt n."""
        L = mp.log(self.sigma) + ln_n / 2
        B = mp.e ** L
        body = 5 * (self.x0 ** 5 / 5 - (1 - self.s) * self.x0 ** 5 / 6)
        span = L - 2
        pts = [0] + [u for u in (1, 5, 20, 60, 200) if u < span] + [span]
        mid = 5 * self.c * mp.quad(lambda u: mp.e ** (-u) * (L - u) ** (-self.a), pts)
        minus = B ** 4 * mp.e ** self.lnS(L)
        return (body / B + mid - minus + self.tau4(L)) / self.sigma ** 4

def r3():
    mp.mp.dps = 40
    iota = mp.mpf(1) / 20
    out = []
    for q in (1, 2, 2.5, 3, 4):
        law = Tail(q + 1)
        vals = []
        for k in (4, 16, 64, 128, 256, 512, 1024):
            ln_n = k * mp.log(10)
            lnM = mp.log(law.sigma * iota) + ln_n / 2 - mp.log(ln_n) / 2
            ln_count = 2 * ln_n + mp.log(ln_n) / 2 + law.lnS(lnM)
            ll = mp.log(law.l(ln_n))
            vals.append((k, ln_n, ln_count, ll + 1.5 * mp.log(ln_n), ll + 2.5 * mp.log(ln_n)))
        slopes = []
        for a, b in zip(vals[:-1], vals[1:]):
            d = mp.log(b[1]) - mp.log(a[1])
            slopes.append(dict(between=[a[0], b[0]], count=float((b[2] - a[2]) / d), sum_d1=float((b[3] - a[3]) / d),
                               sum_d2=float((b[4] - a[4]) / d)))
        pred = dict(count=1.5 - q, sum_d1=1.5 - q, sum_d2=2.5 - q)
        last = slopes[-1]
        out.append(dict(q=q, sigma=float(law.sigma), slopes=slopes, predicted=pred,
                        last_within_0p1={k: abs(last[k] - pred[k]) <= 0.1 for k in pred}))
    return out

def r4():
    mp.mp.dps = 40
    res = {}
    n1 = Tail(2.5)
    lim = n1.s * mp.e ** 8 * 2 ** 5 / n1.sigma ** 4
    rows = []
    for k in (4, 16, 64, 512):
        ln_n = k * mp.log(10)
        lnx = mp.log(n1.sigma) + ln_n / 2 - mp.log(ln_n) / 2
        cnt = mp.e ** (2 * ln_n + mp.log(ln_n) / 2 + n1.lnS(lnx))
        rows.append(dict(log10_n=k, count_over_limit=float(cnt / lim)))
    res['N1'] = dict(sigma=float(n1.sigma), limit=float(lim), rows=rows)
    ps = {k: k * mp.e ** (-4 * 2 ** k) * mp.mpf(2) ** (-2.5 * k) for k in range(1, 12)}
    mass = sum(ps.values())
    var = (1 - mass) / 3 + sum(p * ((mp.e ** (2 ** k) + 1) ** 3 - mp.e ** (3 * 2 ** k)) / 3 for k, p in ps.items())
    sig = mp.sqrt(var)
    res['N2'] = dict(mass=float(mass), sigma=float(sig), count_over_k_limit=float(2 ** 2.5 / sig ** 4))
    cnts = []
    for k in (8, 12, 16, 20):
        lnxk = mp.mpf(2) ** k
        target = 2 * (lnxk - mp.log(sig))
        ln_n = mp.findroot(lambda y: y - mp.log(y) - target, target + mp.log(target))
        lnp = mp.log(k) - 4 * lnxk - 2.5 * k * mp.log(2)
        cnt = mp.e ** (2 * ln_n + mp.log(ln_n) / 2 + lnp)
        cnts.append(dict(k=k, count_over_k=float(cnt / k)))
    res['N2']['counts'] = cnts
    return res

def r5():
    """Law: symmetric, density c0 on [0,1] and Pr(|eps|>x) = A x^(-4) (ln(e x))^(-3) for x >= 1 (tau_4 ~ (ln x)^(-2))."""
    mp.mp.dps = 30
    A = mp.mpf(1) / 2
    S = lambda x: A * x ** (-4) * mp.log(mp.e * x) ** (-3)
    dens = lambda x: (1 - A) / 2 if abs(x) <= 1 else -mp.diff(S, abs(x)) / 2
    def mom(g, lo, hi):
        pts = [lo] + [p for p in (1, 10, 100, 1e3, 1e4, 1e5, 1e6) if lo < p < hi] + [hi]
        return mp.quad(lambda x: (g(x) + g(-x)) * dens(x), pts)
    sigma2 = mom(lambda x: x * x, 0, mp.inf); sigma = mp.sqrt(sigma2)
    tau4 = lambda x: mom(lambda y: y ** 4, x, mp.inf)
    rows = []
    for n in (10 ** 6, 10 ** 8, 10 ** 10):
        ln_n = mp.log(n)
        M = sigma / 20 * mp.sqrt(n / ln_n)
        hn = 8 * mp.sqrt(ln_n) / (sigma * mp.sqrt(n))
        P = 1 - 2 * mp.quad(lambda x: dens(x), [1, M]) - (1 - A)
        Ptr = 1 - P
        mn = 0
        worst_l, worst_b4 = 0, 0
        for h in (-hn, 0, hn):
            Z = mom(lambda x: mp.e ** (h * x), 0, M) / Ptr
            m1 = mom(lambda x: x * mp.e ** (h * x), 0, M) / Ptr / Z
            v = mom(lambda x: (x - m1) ** 2 * mp.e ** (h * x), 0, M) / Ptr / Z
            sd = mp.sqrt(v)
            E4 = mom(lambda x: ((x - m1) / sd) ** 4 * mp.e ** (h * x), 0, M) / Ptr / Z
            l = mom(lambda x: ((x - m1) / sd) ** 4 * min(1, abs((x - m1) / sd) / mp.sqrt(n)) * mp.e ** (h * x), 0, M) / Ptr / Z
            worst_l = max(worst_l, l); worst_b4 = max(worst_b4, E4)
        bound = worst_b4 * n ** mp.mpf(-0.25) + 324 / sigma ** 4 * tau4(sigma * n ** mp.mpf(0.25) / 3)
        rows.append(dict(n=n, l_n=float(worst_l), bound=float(bound), within=bool(worst_l <= bound),
                         l_n_times_ln_n_3half=float(worst_l * ln_n ** 1.5)))
    return dict(sigma=float(sigma), rows=rows)

def r6():
    """Noise: symmetric Pareto-type with Pr(|eps| > x) = x^(-4) (1 + ln x)^(-2) for x >= 1 (scaled), drawn by inversion."""
    res = {}
    rng = np.random.default_rng([MASTER, 7, 6])
    def draw(size):
        u = rng.random(size)
        lo = np.zeros(size); hi = np.full(size, 60.0)
        for _ in range(60):
            mid = (lo + hi) / 2
            val = -4 * mid - 2 * np.log1p(mid)
            go = val > np.log(u)
            lo = np.where(go, mid, lo); hi = np.where(go, hi, mid)
        return np.exp((lo + hi) / 2) * np.where(rng.random(size) < 0.5, -1.0, 1.0)
    big = draw(4_000_000)
    s2 = float(np.mean(big ** 2)); sig = math.sqrt(s2)
    m4 = float(np.mean(big ** 4))
    res['sigma_mc'] = sig; res['m4_mc'] = m4
    Cb = 1.0
    cells = []
    for n in (64, 256):
        y = 16 * sig * math.sqrt(math.log(n))
        reps = 20000
        acc = []
        for _ in range(reps // 1000):
            e = draw(1000 * n).reshape(1000, n)
            c = np.where(np.arange(n) % 2 == 0, 1.0, -1.0) / math.sqrt(n)
            Y = e @ c
            acc.append(n * np.abs(Y) * (np.abs(Y) > y))
        acc = np.concatenate(acc)
        cells.append(dict(n=n, y=y, mean=float(acc.mean()), se=float(acc.std(ddof=1) / math.sqrt(len(acc))), reps=len(acc)))
    res['cells'] = cells
    sigma, Cb, m4, n = 1.7, 2.0, 5.0, 1e6
    L = math.log(n); tau = sigma * math.sqrt(n) / (4 * Cb * math.sqrt(L))
    checks = {
        '(3) last': (2 * sigma * (n * n / 2) * m4 ** 2 / tau ** 8, sigma * m4 ** 2 * (4 * Cb) ** 8 * L ** 4 / (sigma ** 8 * n ** 2)),
        '(4) second': (n * (Cb / math.sqrt(n)) * m4 / tau ** 3 * n * m4 / tau ** 4, Cb * m4 ** 2 * (4 * Cb) ** 7 * L ** 3.5 / (sigma ** 7 * n ** 2)),
        '(5)': (math.sqrt(n) * m4 / tau ** 3, m4 * (4 * Cb) ** 3 * L ** 1.5 / (sigma ** 3 * n)),
        'H': (2 * Cb * tau / math.sqrt(n), sigma / (2 * math.sqrt(L))),
    }
    res['constant_algebra_rel_err'] = {k: abs(a / b - 1) for k, (a, b) in checks.items()}
    return res

if __name__ == '__main__':
    parts = sys.argv[1:] or ['R1', 'R2', 'Index', 'R4', 'R5', 'R6']
    for p in parts:
        t = time.time()
        OUT[p] = globals()[p.lower()]()
        OUT[p + '_seconds'] = round(time.time() - t, 1)
        print(p, json.dumps(OUT[p], default=str)[:1500], flush=True)
    OUT['run'] = dict(master_seed=MASTER, seeds='numpy default_rng([20261207, 7, part, ...])', python=sys.version.split()[0],
                      numpy=np.__version__, mpmath=mp.__version__, seconds=round(time.time() - t0, 1))
    with open(sys.argv[0].replace('.py', '') + ('_' + '_'.join(parts) if sys.argv[1:] else '') + '.json', 'w') as fh:
        json.dump(OUT, fh, indent=1, default=str)
