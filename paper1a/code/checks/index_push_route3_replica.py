"""index_push_route3_replica.py: route 3 of the index final push. Exact checks of the replica-section construction.

Claims checked (all exact; the proofs are in a working note, Section 3):
 (a) equal treatment: for k >= 2 every point of C(v^k) pays the copies of a type equally (checked by exact LPs on the
     2-fold replicas of the branch's three- and four-member ventures);
 (b) for a venture with rational data and F in (0, 1), the line through an optimal anchor r* and p has a rational
     direction d; n - 2 integer type profiles m_1..m_{n-2} in {0..k}^n with m_j . d = 0 and rank {1, m_1, ..} = n - 1
     exist, and the section sigma = C(v) cap line(r*, p) equals {x in C(v): m_j . x = m_j . r* for all j};
 (c) F_1(sigma, p) = F(v, p): the section through the optimal anchor carries the full budget;
 (d) in the four-member venture of the branch (Proposition 6), where Proposition 8 showed that no collinear subcore on
     the same members exists, the construction gives k and the profiles explicitly, and the exact game of sigma^k on
     N^k has values >= v^k on every profile (so its core is a subcore of C(v^k)).
Run from the Research root:  python3 paper1a/code/checks/index_push_route3_replica.py [n_list]
Master seed 20261108 (stream 3). Deterministic, not resumable.
"""
import os, sys, time, random, json
from fractions import Fraction as Fr
from itertools import product
from math import gcd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from index_push_lib import *  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "..", "..", "results", "index-final-push", "cache")
fails = []


def lcm(a, b):
    return a * b // gcd(a, b)


def integer_profiles(d, n):
    """n - 2 integer vectors m_j >= 0 with m_j . d = 0, independent together with the all-ones vector.
    Returns (profiles, k) with k = max entry (at least 2)."""
    basis = nullspace([list(d), [Fr(1)] * n], n)
    assert len(basis) == n - 2, (len(basis), n)
    profs = []
    for y in basis:
        den = 1
        for t in y:
            den = lcm(den, t.denominator)
        z = [int(t * den) for t in y]
        g = 0
        for t in z:
            g = gcd(g, abs(t))
        z = [t // g for t in z]
        shift = -min(z)
        profs.append([t + shift for t in z])
    k = max(max(mj) for mj in profs)
    k = max(k, 2)
    return profs, k


def section(ven, r, p):
    """Endpoints of sigma = C(v) cap line(r, p), exactly, as parameters t with x(t) = r + t (p - r)."""
    n = ven.n
    d = [p[i] - r[i] for i in range(n)]
    tlo, thi = None, None
    for S in ven.groups:
        a = vsum(d, S); b = vsum(r, S) - ven.v[S]
        if a > 0:
            bound = -b / a
            tlo = bound if tlo is None else max(tlo, bound)
        elif a < 0:
            bound = -b / a
            thi = bound if thi is None else min(thi, bound)
        else:
            assert b >= 0
    return tlo, thi


def replica_worth(ven, m):
    """v^k(T) for a coalition T with type profile m (tuple of counts): best integer packing by coalitions of N."""
    n = ven.n
    coals = [(S, ven.val(S)) for S in ven.groups] + [(ven.N, ven.V)]
    if not hasattr(ven, "_rep_memo"):
        ven._rep_memo = {}
    memo = ven._rep_memo

    def best(mm):
        if all(c == 0 for c in mm):
            return Fr(0)
        if mm in memo:
            return memo[mm]
        res = Fr(0)
        for S, val in coals:
            if all(mm[i] >= 1 for i in S):
                nxt = tuple(mm[i] - (1 if i in S else 0) for i in range(n))
                res = max(res, val + best(nxt))
        memo[mm] = res
        return res
    return best(tuple(m))


def check_equal_treatment(ven, k):
    """Max over C(v^k) of y_(i,1) - y_(i,2) is 0 for every type i (exact LP)."""
    n = ven.n
    members = [(i, j) for i in range(n) for j in range(k)]
    idx = {mem: a for a, mem in enumerate(members)}
    M = len(members)
    A_ub, b_ub = [], []
    worth_cache = {}
    for mask in range(1, 2 ** M - 1):
        T = [members[a] for a in range(M) if mask >> a & 1]
        prof = tuple(sum(1 for (i, j) in T if i == t) for t in range(n))
        if prof not in worth_cache:
            worth_cache[prof] = replica_worth(ven, prof)
        row = [Fr(0)] * M
        for mem in T:
            row[idx[mem]] = Fr(-1)
        A_ub.append(row); b_ub.append(-worth_cache[prof])
    A_eq = [[Fr(1)] * M]; b_eq = [k * ven.V]
    ok = True
    for i in range(n):
        c = [Fr(0)] * M
        c[idx[(i, 0)]] = Fr(1); c[idx[(i, 1)]] = Fr(-1)
        st, val, _ = lp_exact(c, A_ub, b_ub, A_eq, b_eq)
        ok &= (st == 'optimal' and val == 0)
    return ok


def run_instance(ven, p, label=None, verbose=False):
    n = ven.n
    Fv, r = F_lp(ven, p)
    if not (0 < Fv < 1):
        return None
    d = [p[i] - r[i] for i in range(n)]
    profs, k = integer_profiles(d, n)
    rk = rank([[Fr(1)] * n] + [[Fr(t) for t in mj] for mj in profs])
    tlo, thi = section(ven, r, p)
    ok_sec = tlo is not None and thi is not None and tlo <= 0 and thi >= Fv
    f1 = F1(tlo, thi, Fr(1))
    ok_f1 = (f1 == Fv)
    ok_pin = True
    if n <= 4:
        ineqs = [([Fr(1) if i in S else Fr(0) for i in range(n)], ven.v[S]) for S in ven.groups]
        eqs = [([Fr(1)] * n, ven.V)] + [([Fr(t) for t in mj], sum(Fr(mj[i]) * r[i] for i in range(n))) for mj in profs]
        verts = polytope_vertices(n, ineqs, eqs)
        ends = sorted({tuple(r[i] + t * d[i] for i in range(n)) for t in (tlo, thi)})
        ok_pin = (verts == ends)
    res = dict(n=n, F=str(Fv), k=k, profiles=profs, rank_ok=(rk == n - 1), section_ok=ok_sec, f1_ok=ok_f1, pin_ok=ok_pin,
               tlo=str(tlo), thi=str(thi))
    if verbose:
        print(label, res)
    return res


def main():
    t0 = time.time()
    ven3, p3 = branch_three(); ven4, p4 = branch_four()
    args = sys.argv[1:]
    if "eq" in args:
        check("equal treatment holds on the 2-fold replica of the three-member example (6 members, exact LPs)",
              check_equal_treatment(ven3, 2), fails)
        check("equal treatment holds on the 2-fold replica of the four-member venture (8 members, exact LPs)",
              check_equal_treatment(ven4, 2), fails)
        print(f"  ({time.time()-t0:.1f}s)")
        print("RESULT", json.dumps(dict(fails=fails)))
        print("all checks passed" if not fails else "SOME CHECKS FAILED")
        return
    res4 = run_instance(ven4, p4, "four-member", verbose=True)
    check("four-member venture: profiles m_j . d = 0, rank n-1, section carries F = 10/17, pinned polytope = sigma",
          res4["rank_ok"] and res4["section_ok"] and res4["f1_ok"] and res4["pin_ok"], fails)
    Fv, r = F_lp(ven4, p4)
    d = [p4[i] - r[i] for i in range(4)]
    profs, k = integer_profiles(d, 4)
    tlo, thi = section(ven4, r, p4)
    ends = [tuple(r[i] + t * d[i] for i in range(4)) for t in (tlo, thi)]
    ok = True; worst = None
    for m in product(range(k + 1), repeat=4):
        if all(c == 0 for c in m) or all(c == k for c in m):
            continue
        vprime = min(sum(Fr(m[i]) * e[i] for i in range(4)) for e in ends)
        vk = replica_worth(ven4, m)
        ok &= (vprime >= vk)
        gap = vprime - vk
        worst = gap if worst is None else min(worst, gap)
    check(f"four-member venture, k = {k}: exact game of sigma^k >= v^k on all {(k+1)**4 - 2} profiles (min gap {worst})", ok, fails)
    for mj in profs:
        c1 = min(sum(Fr(mj[i]) * e[i] for i in range(4)) for e in ends)
        c2 = min(sum(Fr(k - mj[i]) * e[i] for i in range(4)) for e in ends)
        check(f"profile {mj}: lower bound {c1} and complement bound {c2} sum to k V = {k}", c1 + c2 == k * ven4.V, fails)
    print(f"  ({time.time()-t0:.1f}s)")
    ns = [int(a) for a in args if a.isdigit()]
    counts = {3: 500, 4: 500, 5: 150, 6: 60}
    summary = {}
    for n in ns:
        rng = random.Random(20261108 * 1000 + 300 + n)
        tested = skipped = bad = 0; ks = []
        t1 = time.time()
        for it in range(counts[n]):
            ven = random_venture(rng, n); p = random_target(rng, ven)
            res = run_instance(ven, p)
            if res is None:
                skipped += 1; continue
            tested += 1; ks.append(res["k"])
            if not (res["rank_ok"] and res["section_ok"] and res["f1_ok"] and res["pin_ok"]):
                bad += 1; print("FAILURE", res)
        summary[n] = dict(tested=tested, skipped_F_0_or_1=skipped, failures=bad, k_max=max(ks) if ks else None,
                          k_median=sorted(ks)[len(ks) // 2] if ks else None, seconds=round(time.time() - t1, 1))
        check(f"n = {n}: construction verified on {tested} random ventures with 0 < F < 1 ({skipped} skipped), k up to {summary[n]['k_max']}", bad == 0, fails)
    print("RESULT", json.dumps(dict(summary=summary, four_member=res4, fails=fails), default=str))
    print("all checks passed" if not fails else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
