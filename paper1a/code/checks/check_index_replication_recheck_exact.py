"""Index replication independent check (note section 21): exact checks of the specific corrections found by the independent check.

Exact rational arithmetic only (fractions.Fraction). No solver, no floating point.
Run from paper1a:  python code/checks/check_index_replication_recheck_exact.py
Runtime: about a second.

1. I_low violates REP<= at a two-member venture. With v({1}) = 3/10, v({2}) = 1/10, V = 1 and p = (1/5, 4/5), F =
   6/7, so I_low(v,p) = F = 6/7 (n = 2). The 2-fold replica has 4 members, so I_low(v^2, p^2) = 1{p^2 in C(v^2)},
   and p^2 lies outside C(v^2).
2. Lemma R1 nonnegativity uses the singleton decomposition, not c = 0: v^k(T) >= sum_i m_i v({i}) >= 0.
"""
import os
import sys
from fractions import Fraction as Fr
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_index_exact import F_duality, check, g, in_core  # noqa: E402
from check_index_depth_exact import replica_worth  # noqa: E402  (runs that script's checks on import)

v2 = {g(1): Fr(3, 10), g(2): Fr(1, 10)}
V2 = Fr(1)
p2 = [Fr(1, 5), Fr(4, 5)]
F2, _ = F_duality(v2, p2, 2, V2)
check("two-member venture: F = 6/7, so I_low(v,p) = 6/7 (n = 2: I_low = F)", F2 == Fr(6, 7))
v2full = dict(v2); v2full[frozenset({0, 1})] = V2
types = [0, 0, 1, 1]
vrep = {}
for k in range(1, 4):
    for T in combinations(range(4), k):
        m = [sum(1 for i in T if types[i] == t) for t in range(2)]
        vrep[frozenset(T)] = replica_worth(v2full, m)
prep = [p2[t] for t in types]
check("2-fold replica: p^2 is not in C(v^2), so I_low(v^2,p^2) = 0 < 6/7 = I_low(v,p): REP<= fails for I_low",
      not in_core(prep, vrep, 4, 2 * V2))
check("Lemma R1: replica worth >= singleton decomposition for every T (nonnegativity)",
      all(vrep[T] >= sum(v2.get(frozenset({types[i]}), Fr(0)) for i in T) >= 0 for T in vrep))
print("all checks passed")
