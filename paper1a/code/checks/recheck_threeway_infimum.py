r"""recheck_threeway_infimum.py: replays the cover of certify_threeway_infimum.py and checks every accepted leaf again with
comparisons made in Arb itself, without converting bounds to floating point. Part of the record
results/threeway-infimum-certificate/ (proof note a working note, Section "From the
computation to the proof").

Why. The driver decides each leaf with float() conversions of Arb bounds. Rounding to nearest is monotone, so a strict
test float(a) > float(b) implies a > b, but a test float(a) >= float(b) only implies a >= b - 1 ulp, and the choice of
the node above (s1, s2) and of the larger of two squared bounds goes through floats as well. Here every accepting test
is redone with Arb's certain comparisons, and so are (N1) and (N2) from the balls saved in run/local.json (a >= b is True only when it holds for every point of both balls), maxima
and minima are taken with exact unions of balls, and the node index is checked with node_g(i) >= s exactly.

For each top box the traversal is the driver's own (box_eval decides where to split), so the leaves are the same. For
every leaf the driver accepts, the strict test must accept it with the same type. Output:
results/threeway-infimum-certificate/recheck.json. Deterministic, no seed. About 3 minutes on 4 processes.
Run (from paper1a/code):  python checks/recheck_threeway_infimum.py [PROCESSES]
"""
import json, math, os, sys, time
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import certify_threeway_infimum as D
from flint import arb

OUT = D.REC / "recheck.json"


def hi(x):
    return arb(x.upper())


def lo(x):
    return arb(x.lower())


def amax(*xs):
    """An exact point >= every point of every ball."""
    u = xs[0]
    for x in xs[1:]:
        u = u.union(x)
    return hi(u)


def amin(*xs):
    u = xs[0]
    for x in xs[1:]:
        u = u.union(x)
    return lo(u)


def lin_range(coef, const, xl, xh):
    """Exact lower and upper points of an affine form on a box: each term contributes the min and max of its two ends."""
    l, h = const, const
    for v in range(4):
        p, q = coef[v] * xl[v], coef[v] * xh[v]
        l = l + amin(p, q)
        h = h + amax(p, q)
    return lo(l), hi(h)


def strict(box, code, T, J31l, LN3h, m0, r0):
    """True when the leaf `box`, accepted by the driver with type `code`, passes the same test in exact Arb."""
    third = D.THIRD
    xl = [third * n / 2 ** d for d, n in box]; xh = [third * (n + 1) / 2 ** d for d, n in box]
    ent = [lin_range([arb(c) for c in cf], arb(c0) * third, xl, xh) for cf, c0 in D.AF]
    if code == "E":
        return any(h < 0 for l, h in ent)
    if code == "S":
        return any(l > ent[0][1] for l, h in ent[1:])
    if code == "R":
        for p in D.PERMS:
            coef = [arb(0)] * 4; const = arb(0)
            for a_ in range(3):
                cf, c0 = D.AF[3 * a_ + p[a_]]
                coef = [coef[v] + cf[v] for v in range(4)]; const += c0 * third
            l, h = lin_range(coef, const, xl, xh)
            if l >= 1 - m0:
                return True
        return False
    if code == "U":
        dev = arb(0)
        for l, h in ent:
            dev += amax((l - arb(1) / 9) ** 2, (h - arb(1) / 9) ** 2)
        return 9 * dev <= r0 * r0
    assert code == "C"
    tstar = 1 / (9 * arb(1).exp())
    Iterm = arb(0)
    for l, h in ent:
        l = l if l > 0 else arb(0)
        if l <= tstar and h >= tstar:
            Iterm += -hi(tstar)
        elif l.overlaps(tstar) or h.overlaps(tstar):
            Iterm += -hi(tstar)
        else:
            fl = D.flog(l) if l > 0 else arb(0)
            Iterm += amin(fl, D.flog(h))
    xc = [(a_ + b_) / 2 for a_, b_ in zip(xl, xh)]
    ec = [sum((arb(cf[v]) * xc[v] for v in range(4)), arb(c0) * third) for cf, c0 in D.AF]
    Ilow = lo(Iterm)
    if all(e > 0 for e in ec):
        Ic = sum((D.flog(e) for e in ec), arb(0))
        lg = [(9 * e).log() for e in ec]
        corr = arb(0)
        for v in range(4):
            gv = sum((lg[e] * D.AF[e][0][v] for e in range(9)), arb(0))
            corr += abs(gv) * (xh[v] - xl[v]) / 2
        Itan = lo(Ic - corr)
        if Itan > Ilow:
            Ilow = Itan
    if Ilow < 0:
        Ilow = arb(0)
    rng = [lin_range(cf, c0, xl, xh) for cf, c0 in D.KF]
    sqmax = lambda lh: amax(lh[0] ** 2, lh[1] ** 2)
    sqmin = lambda lh: arb(0) if (lh[0] <= 0 and lh[1] >= 0) or lh[0].overlaps(arb(0)) or lh[1].overlaps(arb(0)) else amin(lh[0] ** 2, lh[1] ** 2)
    aM = hi((sqmax(rng[0]) + sqmax(rng[1])).sqrt()); bM = hi((sqmax(rng[2]) + sqmax(rng[3])).sqrt())
    am = lo((sqmin(rng[0]) + sqmin(rng[1])).sqrt()); bm = lo((sqmin(rng[2]) + sqmin(rng[3])).sqrt())
    s1 = hi(aM + bM)
    s2 = amax(aM - bm, bM - am, arb(0))
    s1 = arb(1) if s1 >= 1 else s1
    s2 = s1 if s2 >= s1 else s2
    i1, i2 = node_index(s1), node_index(s2)
    i2 = max(i2, i1)
    J = T[(i1, i2)]
    if J <= 0:
        return True
    return Ilow * J31l >= LN3h * arb(J)


def node_index(s):
    """The largest i with node_g(i) >= s, decided in exact Arb."""
    i = min(D.NG, max(0, int(math.floor(D.NG * math.sqrt(max(0.0, 1 - float(s.upper())))))) + 1)
    while i > 0 and not (D.node_g(i) >= s):
        i -= 1
    return i


def _task(top):
    T, J31l, LN3h, m0, r0 = D._COVER
    bad = []; counts = {}
    stack = [top]
    while stack:
        box = stack.pop()
        code, ratio = D.box_eval(box, T, J31l, LN3h, m0, r0)
        if code is not None:
            counts[code] = counts.get(code, 0) + 1
            if not strict(box, code, T, J31l, LN3h, m0, r0):
                bad.append((code, box))
            continue
        ds = [d for d, n in box]
        v = min(range(4), key=lambda j: ds[j])
        if ds[v] >= D.MAXD:
            counts["stuck"] = counts.get("stuck", 0) + 1
            continue
        d, n = box[v]
        for k in (0, 1):
            nb = list(box); nb[v] = (d + 1, 2 * n + k); stack.append(tuple(nb))
    return dict(top=top, counts=counts, failed=bad[:20], nfailed=len(bad))


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()
    t0 = time.time()
    with Pool(nproc, initializer=D._init_cover) as pool:
        res = pool.map(_task, D.top_boxes(), chunksize=1)
    counts = {}
    for r in res:
        for k, v in r["counts"].items():
            counts[k] = counts.get(k, 0) + v
    nfail = sum(r["nfailed"] for r in res)
    summ = json.load(open(D.ROOT / "results" / "threeway_infimum_certified.json"))
    loc = json.load(open(D.RUN / "local.json"))
    N1 = bool(arb(loc["N1_lhs"]) >= arb(loc["N1_rhs"]))
    N2 = bool(arb(loc["N2_lhs"]) <= arb(loc["N2_J31_lower"]))
    out = dict(N1_exact=N1, N2_exact=N2, leaves=counts, same_counts_as_run=(counts == {k: v for k, v in summ["counts"].items() if v or k != "stuck"}),
               strict_failures=nfail, failures=[f for r in res for f in r["failed"]][:50],
               seconds=round(time.time() - t0, 1))
    D.dump(OUT, out)
    print(json.dumps({k: out[k] for k in ("N1_exact", "N2_exact", "leaves", "same_counts_as_run", "strict_failures", "seconds")}))
    return 0 if nfail == 0 and out["same_counts_as_run"] and N1 and N2 else 1


if __name__ == "__main__":
    sys.exit(main())
