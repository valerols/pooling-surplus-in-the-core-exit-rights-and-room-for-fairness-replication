"""index_coverage_lumpsum.py: exact check that uniform coverage (Lam) depends on lump-sum bookkeeping and the claims
budget F does not. Supports the note "why not uniform coverage in the application" of
a working note, claim (i): Lemma G (G6) and Proposition 12 (prop:invariance).

For a venture v with target p and a lump sum a in R^N, Proposition 12 (prop:invariance) puts u(S) = v(S) + a(S) and q = p + a.
The script takes the street example (apps-street.tex) and the two-member example of Lemma G (G6), adds a lump sum
to one member at a time, and reports F and Lam before and after. Exact rational arithmetic (fractions.Fraction),
no random draws. Run from paper1a/:  python3 code/checks/index_coverage_lumpsum.py
"""
import os, sys
from fractions import Fraction as Fr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from index_menu_lib import Venture, proper_groups, budget, uniform_coverage, street, check  # noqa

NPASS = 0


def ok(cond, msg):
    global NPASS
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        sys.exit(1)
    NPASS += 1


def shift(ven, p, a):
    """Prop:invariance with kappa = 1: u(S) = v(S) + a(S), q = p + a, grand worth V + a(N)."""
    u = {S: ven.v[S] + sum(a[i] for i in S) for S in ven.groups}
    return Venture(ven.n, u, ven.V + sum(a)), tuple(p[i] + a[i] for i in range(ven.n))


def two_member():
    """Lemma G (G6): V = 1, v = (1/4, 1/2), p = (3/4, 1/4)."""
    v = {frozenset({0}): Fr(1, 4), frozenset({1}): Fr(1, 2)}
    return Venture(2, v, 1), (Fr(3, 4), Fr(1, 4))


def fmt(t):
    return "(" + ", ".join(str(x) for x in t) + ")"


def run(label, names, ven, p, sums):
    F0, L0 = budget(ven, p), uniform_coverage(ven, p)
    print(f"\n{label}: V = {ven.V}, p = {fmt(p)}: F = {F0}, Lam = {L0}")
    ok(F0 <= L0, f"{label}: F <= Lam before the lump sum (Lemma G (G2))")
    moved = 0
    for i in range(ven.n):
        for s in sums:
            a = [Fr(0)] * ven.n; a[i] = Fr(s)
            u, q = shift(ven, p, a)
            F1_, L1 = budget(u, q), uniform_coverage(u, q)
            print(f"  lump sum {s} to {names[i]}: target {fmt(q)}, V = {u.V}: F = {F1_}, Lam = {L1}"
                  + ("" if L1 == L0 else "   <- Lam moved"))
            ok(F1_ == F0, f"{label}, {names[i]}, a = {s}: F unchanged (prop:invariance)")
            ok(F1_ <= L1, f"{label}, {names[i]}, a = {s}: F <= Lam after")
            moved += (L1 != L0)
    return F0, L0, moved


if __name__ == "__main__":
    ven, p = street()
    F0, L0, m = run("street", ["Ana", "Bogdan", "Carmen"], ven, p, [1, 3, 9])
    ok((F0, L0) == (Fr(2, 3), Fr(2, 3)), "street: F = Lam = 2/3 (record index-menu, menu_values.jsonl line 1)")
    ok(m > 0, f"street: Lam moves under {m} of 9 lump sums, F under none")
    ven, p = two_member()
    F0, L0, m = run("two members (Lemma G (G6))", ["member 1", "member 2"], ven, p, [1])
    ok((F0, L0) == (Fr(1, 2), Fr(2, 3)), "two members: F = 1/2, Lam = 2/3")
    u, q = shift(ven, p, [Fr(1), Fr(0)])
    ok(uniform_coverage(u, q) == Fr(6, 7), "two members, a = (1, 0): Lam = 6/7 as in Lemma G (G6)")
    print(f"\n{NPASS} PASS, 0 FAIL; all checks passed")
