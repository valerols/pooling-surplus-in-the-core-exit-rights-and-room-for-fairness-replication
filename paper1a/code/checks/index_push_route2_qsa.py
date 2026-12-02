"""index_push_route2_qsa.py: route 2 of the index final push. Quasi-superadditivity of the budget and the decomposition test.

QSA:  F(v + w, p + q) >= min(F(v, p), F(w, q)) for ventures v, w on the same members (proved in the note; tested here).
Sharper forms tested for counterexamples (exact):
  (S1) F(v + w, p + q) >= max(F(v, p), F(w, q));
  (S2) F(v + w, p + q) >= (V F(v, p) + W F(w, q)) / (V + W)   (worth-weighted average);
  (S3) equality F(v + w, p + q) = min(...) : frequency only.
Decomposition test: can (v, p) be written as (u_A, q_A) + (u_B, q_B) with q_A in C(u_A) (a stable-target piece, room 1
by N3+) and u_B a two-bloc venture on a bloc Q (core {x >= 0 : x(Q) in [a, B - b]}, room F_1 by N5 and member
splitting) whose room is at least F(v, p)? For fixed Q and orientation this is an exact LP feasibility problem in
(a, b, B, q_B). If it were always feasible, QSA would deliver the lower bound. The note proves it fails in the
four-member venture; the script confirms that and reports the frequency on random ventures.
Run from the Research root:  python3 paper1a/code/checks/index_push_route2_qsa.py
Master seed 20261108 (stream 2). Exact arithmetic.
"""
import os, sys, time, random, json
from fractions import Fraction as Fr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from index_push_lib import *  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "..", "..", "results", "index-final-push", "cache")
fails = []


def add(ven, wen):
    v = {S: ven.v[S] + wen.v[S] for S in ven.groups}
    return Venture(ven.n, v, ven.V + wen.V)


def Fx(ven, p):
    return F_dual(ven, p, CACHE) if ven.n <= 5 else F_lp_certified(ven, p)[0]


def decomposable(ven, p, t):
    """Exact LP feasibility: a stable-target piece plus a two-bloc piece of room >= t, for some bloc Q and
    orientation. Returns (feasible, Q, case) or (False, None, None)."""
    n = ven.n
    nv = 3 + n

    def row(a=0, b=0, B=0, q=None):
        r = [Fr(a), Fr(b), Fr(B)] + ([Fr(0)] * n if q is None else [Fr(t_) for t_ in q])
        return r
    for Q in ven.groups:
        Qc = ven.N - Q
        indQ = [1 if i in Q else 0 for i in range(n)]
        base_ub, base_b = [], []
        for S in ven.groups:
            if Q <= S:
                base_ub.append(row(a=1)); base_b.append(ven.v[S])
            if Qc <= S:
                base_ub.append(row(b=1)); base_b.append(ven.v[S])
        base_ub.append(row(B=1)); base_b.append(ven.V)
        base_ub.append(row(a=1, b=1, B=-1)); base_b.append(Fr(0))
        for i in range(n):
            e = [0] * n; e[i] = 1
            base_ub.append(row(q=e)); base_b.append(p[i])
        for S in ven.groups:
            ind = [1 if i in S else 0 for i in range(n)]
            uB_a = -1 if Q <= S else 0
            uB_b = -1 if Qc <= S else 0
            base_ub.append(row(a=uB_a, b=uB_b, q=ind)); base_b.append(vsum(p, S) - ven.v[S])
        A_eq = [row(B=-1, q=[1] * n)]; b_eq = [Fr(0)]
        for case in ("above", "below"):
            A_ub = [r[:] for r in base_ub]; b_ub = base_b[:]
            if case == "above":
                A_ub.append(row(b=-1, B=1, q=[-x for x in indQ])); b_ub.append(Fr(0))
                A_ub.append(row(a=1 - t, b=1, B=-1, q=[t * x for x in indQ])); b_ub.append(Fr(0))
            else:
                A_ub.append(row(a=-1, q=indQ)); b_ub.append(Fr(0))
                A_ub.append(row(a=1, b=1 - t, B=-(1 - t), q=[-t * x for x in indQ])); b_ub.append(Fr(0))
            st, _, _ = lp_exact([Fr(0)] * nv, A_ub, b_ub, A_eq, b_eq)
            if st == 'optimal':
                return True, sorted(Q), case
    return False, None, None


def main():
    t0 = time.time()
    rng = random.Random(20261108 * 1000 + 200)
    counts = {3: 500, 4: 400, 5: 120}
    viol = 0; s1_counter = None; s2_counter = None; eq_cases = 0; tested = 0
    for n, cnt in counts.items():
        for k in range(cnt):
            v = random_venture(rng, n); p = random_target(rng, v)
            w = random_venture(rng, n); q = random_target(rng, w)
            Fv, Fw = Fx(v, p), Fx(w, q)
            Fs = Fx(add(v, w), tuple(a + b for a, b in zip(p, q)))
            tested += 1
            if Fs < min(Fv, Fw):
                viol += 1; print("QSA VIOLATION", n, Fv, Fw, Fs)
            if Fs == min(Fv, Fw):
                eq_cases += 1
            if Fs < max(Fv, Fw) and s1_counter is None:
                s1_counter = dict(n=n, Fv=str(Fv), Fw=str(Fw), Fsum=str(Fs))
            avg = (v.V * Fv + w.V * Fw) / (v.V + w.V)
            if Fs < avg and s2_counter is None:
                s2_counter = dict(n=n, Fv=str(Fv), Fw=str(Fw), Fsum=str(Fs), avg=str(avg))
    check(f"QSA holds on {tested} random pairs (n = 3, 4, 5); equality with the min in {eq_cases} of them", viol == 0, fails)
    check("(S1) F(sum) >= max fails: exact counterexample found " + json.dumps(s1_counter), s1_counter is not None, fails)
    check("(S2) F(sum) >= worth-weighted average fails: exact counterexample found " + json.dumps(s2_counter), s2_counter is not None, fails)
    ven4, p4 = branch_four(); ven3, p3 = branch_three()
    F44 = Fx(add(ven4, ven4), tuple(2 * x for x in p4))
    check(f"four-member venture added to itself: F = {F44} = 10/17 (scale invariance, QSA tight)", F44 == Fr(10, 17), fails)
    print(f"  ({time.time()-t0:.1f}s)")
    dec4, Q4, c4 = decomposable(ven4, p4, Fr(10, 17))
    check("four-member venture: no decomposition into a stable-target piece and a two-bloc piece of room >= 10/17 (exact LPs over all 14 blocs)", not dec4, fails)
    dec3, Q3, c3 = decomposable(ven3, p3, Fr(1, 2))
    print(f"three-member example decomposable at room 1/2: {dec3} {Q3} {c3}")
    rng = random.Random(20261108 * 1000 + 201)
    summary = {}
    for n, cnt in {3: 300, 4: 200, 5: 60}.items():
        t1 = time.time(); used = 0; dec = 0; ex = None
        for k in range(cnt):
            v = random_venture(rng, n); p = random_target(rng, v)
            Fv = Fx(v, p)
            if not (0 < Fv < 1):
                continue
            used += 1
            ok, Q, case = decomposable(v, p, Fv)
            dec += ok
            if not ok and ex is None:
                ex = dict(k=k, F=str(Fv))
        summary[n] = dict(used=used, decomposable=dec, not_decomposable=used - dec, first_failure=ex, seconds=round(time.time() - t1, 1))
        print(n, summary[n])
    check("decomposition fails on a positive share of random ventures at every n", all(s["not_decomposable"] > 0 for s in summary.values()), fails)
    print("RESULT", json.dumps(dict(qsa_tested=tested, qsa_violations=viol, eq_cases=eq_cases, S1=s1_counter, S2=s2_counter,
                                    four_member_decomposable=dec4, decomposition=summary, fails=fails), default=str))
    print("all checks passed" if not fails else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
