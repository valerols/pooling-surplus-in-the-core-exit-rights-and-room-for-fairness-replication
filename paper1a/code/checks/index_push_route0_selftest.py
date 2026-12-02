"""index_push_route0_selftest.py: cross-checks of the exact tools in index_push_lib on the branch's examples and on random
ventures. Run from the Research root:  python3 paper1a/code/checks/index_push_route0_selftest.py
Master seed 20261108. Exact arithmetic; the float HiGHS path is only a guide that is certified exactly."""
import os, sys, time, random
from fractions import Fraction as Fr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from index_push_lib import *  # noqa

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "index-final-push", "cache")
fails = []
t0 = time.time()
for n in (3, 4, 5):
    colls = minimal_balanced(n, CACHE)
    print(f"minimal balanced collections, n={n}: {len(colls)} ({time.time()-t0:.1f}s)")
check("counts of minimal balanced collections are 5, 41, 1291", [len(minimal_balanced(n, CACHE)) for n in (3, 4, 5)] == [5, 41, 1291], fails)

ven3, p3 = branch_three(); ven4, p4 = branch_four(); ven1, p1 = branch_onedim()
check("three-member example: F_dual = 1/2", F_dual(ven3, p3, CACHE) == Fr(1, 2), fails)
check("three-member example: F_lp = 1/2", F_lp(ven3, p3)[0] == Fr(1, 2), fails)
check("four-member venture: F_dual = 10/17", F_dual(ven4, p4, CACHE) == Fr(10, 17), fails)
a4, r4 = F_lp(ven4, p4)
check("four-member venture: F_lp = 10/17 with the unique anchor (3/7, 6/35, 6/35, 8/35)",
      a4 == Fr(10, 17) and r4 == (Fr(3, 7), Fr(6, 35), Fr(6, 35), Fr(8, 35)), fails)
check("four-member venture: U~ = 2/3", U_tilde(ven4, p4) == Fr(2, 3), fails)
check("three-member example: U~ = 1/2 = F", U_tilde(ven3, p3) == Fr(1, 2), fails)
check("one-dimensional example: F = 5/7", F_dual(ven1, p1, CACHE) == Fr(5, 7) and F_lp(ven1, p1)[0] == Fr(5, 7), fails)
check("four-member venture has 4 core vertices", len(core_vertices(ven4)) == 4, fails)

rng = random.Random(20261108 * 1000 + 0)
agree = 0; total = 0; t0 = time.time()
for n in (3, 4, 5):
    for k in range(60 if n < 5 else 25):
        ven = random_venture(rng, n); p = random_target(rng, ven)
        fd = F_dual(ven, p, CACHE); fl, r = F_lp(ven, p)
        total += 1; agree += (fd == fl)
        if fd != fl:
            print("MISMATCH", n, fd, fl)
        if fl < 1:
            mix = tuple((1 - fl) * ri + fl * pi for ri, pi in zip(r, p))
            if not (ven.in_core(r) and ven.in_core(mix)):
                print("BAD ANCHOR", n); agree -= 1
check(f"duality formula and exact simplex agree on {total} random ventures (n = 3, 4, 5), anchors verified", agree == total, fails)
print(f"  ({time.time()-t0:.1f}s)")

t0 = time.time(); ok = True
for k in range(6):
    ven = random_venture(rng, 6); p = random_target(rng, ven)
    fc, rc = F_lp_certified(ven, p)
    fl, rl = F_lp(ven, p)
    ok &= (fc == fl)
    mix = tuple((1 - fc) * ri + fc * pi for ri, pi in zip(rc, p))
    ok &= ven.in_core(rc) and ven.in_core(mix)
check("n = 6: certified HiGHS value equals the exact simplex value on 6 random ventures, anchors verified", ok, fails)
print(f"  ({time.time()-t0:.1f}s)")
print("RESULT", {"fails": fails})
print("all checks passed" if not fails else "SOME CHECKS FAILED")
