r"""recheck_shapes_lattice.py -- independent check of the any-shape note: Proposition 10.2 (lattice noise) by enumeration, and the
overlap identity of the odd count (2o).

Purpose (a check that looks for errors, not part of any proof).

 (L1) Proposition 10.2(a), the deterministic step. For lattice noise eps = a_0 + h_0 k, a market is critical when
      |R| < delta_J/2 and |a| <= delta_J/(2J + 2). The proof says that in a critical market a cut with
      D = |S| - |N \ S|, |D| <= J, can mirror the grand coalition only if D a_0/h_0 is an integer -y_D and K = sum_i k_i
      has the parity of y_D. The check enumerates, for small n, every lattice noise vector, a grid of critical values of
      R (with a = (R - E)/n), and every cut with |D| <= J, and tests mirroring from the definition (Lemma 28 (lem:slack): both sides
      have zero slack, Z(S) R >= 0 and Z(N \ S) R >= 0), in exact rational arithmetic. It counts violations of the claim
      (a mirroring cut where the proof says none can mirror) and, for non-vacuity, the critical configurations with the
      allowed parity in which some cut does mirror. Laws: eps = +-1 (a_0 = -1, h_0 = 2); eps in {-1, 2} with
      probabilities 2/3, 1/3 (a_0 = -1, h_0 = 3, a lattice with an offset); eps in {-2, 1} with probabilities 1/3, 2/3.
      Even and odd n.
 (L2) Proposition 10.2(b), the deterministic step: for n a multiple of three, a market with |R| < h_0/4 and K not a
      multiple of three leaves no partition into three equal parts whose complements all have zero slack. Enumeration of
      all partitions (n = 6, 9) and of all noise vectors, exact arithmetic; violations and non-vacuity as in (L1).
 (L3) The count (2o), odd n = 2m + 1: for two cuts with sum u = 1 and the frames (u - 1/n)/sqrt(n - 1/n), the overlap
      matrix mu of the joint types and the cross covariance K = V^T V' satisfy mu - nu (x) nu = e [[1, -1], [-1, 1]]
      with e = K (n - 1/n)/(4 n) exactly, so |mu - nu (x) nu| <= |K|/4 entrywise (the hypothesis of Lemma 4.3 with
      C_mu = 1/4 and no additive 4/n; flag 4 of the independent check prompt). Exact rational arithmetic over all l.

Method. Exhaustive enumeration with Python fractions (exact; the counts are certified). No random draws (no seed).
Run: python recheck_shapes_lattice.py [--out DIR]. Runtime about a minute.
"""
import argparse
import itertools
import json
import math
import os
from fractions import Fraction as Fr

LAWS = {"pm1": (Fr(-1), Fr(2)), "m1_2": (Fr(-1), Fr(3)), "m2_1": (Fr(-2), Fr(3))}


def delta_J(a0, h0, J):
    best = None
    for D in range(-J, J + 1):
        base = D * a0
        y0 = math.floor(-base / h0)
        for y in range(y0 - 2, y0 + 3):
            v = abs(base + h0 * y)
            if v != 0 and (best is None or v < best):
                best = v
    return best / 2


def mirrors(Zs, Zc, R):
    return Zs * R >= 0 and Zc * R >= 0


def check_L1(law, n, J):
    a0, h0 = LAWS[law]
    dJ = delta_J(a0, h0, J)
    alpha = dJ / (2 * J + 2)
    Rs = [dJ / 2 * Fr(j, 6) for j in (-5, -3, -1, 1, 3, 5)]
    cuts = []
    for S in itertools.chain.from_iterable(itertools.combinations(range(n), s) for s in range(n + 1)):
        D = 2 * len(S) - n
        if abs(D) <= J and 0 < len(S) < n:
            cuts.append((set(S), D))
    viol = 0
    nonvac = 0
    configs = 0
    allowed_configs = 0
    for k in itertools.product((0, 1), repeat=n):
        eps = [a0 + h0 * ki for ki in k]
        E = sum(eps)
        K = sum(k)
        for R in Rs:
            a = (R - E) / n
            if abs(a) > alpha:
                continue
            configs += 1
            any_mirror = False
            allowed_any = False
            for S, D in cuts:
                Zs = len(S) * a + sum(eps[i] for i in S)
                Zc = (n - len(S)) * a + sum(eps[i] for i in range(n) if i not in S)
                m = mirrors(Zs, Zc, R)
                yD = -D * a0 / h0
                allowed = (yD.denominator == 1) and ((int(yD) - K) % 2 == 0)
                if allowed:
                    allowed_any = True
                if m and not allowed:
                    viol += 1
                if m:
                    any_mirror = True
            if allowed_any:
                allowed_configs += 1
                if any_mirror:
                    nonvac += 1
    return {"law": law, "n": n, "J": J, "delta_J": str(dJ), "alpha": str(alpha), "critical_configs": configs,
            "violations": viol, "configs_with_an_allowed_cut": allowed_configs, "of_which_some_cut_mirrors": nonvac}


def check_L2(law, n):
    a0, h0 = LAWS[law]
    q = n // 3
    parts = []
    for S1 in itertools.combinations(range(n), q):
        rest = [i for i in range(n) if i not in S1]
        for S2 in itertools.combinations(rest, q):
            if min(S1) > min(S2):
                continue
            S3 = tuple(i for i in rest if i not in S2)
            if min(S2) > min(S3):
                continue
            parts.append((S1, S2, S3))
    Rs = [h0 / 4 * Fr(j, 6) for j in (-5, -3, -1, 1, 3, 5)]
    a_vals = [Fr(0)]
    viol = nonvac = configs = mult3 = 0
    for k in itertools.product((0, 1), repeat=n):
        eps = [a0 + h0 * ki for ki in k]
        E = sum(eps)
        K = sum(k)
        for R in Rs:
            for a in a_vals:
                b = (R - E) / n - a
                z = [a + b + e for e in eps]
                configs += 1
                some = False
                for P in parts:
                    ok = True
                    for Sa in P:
                        Zc = sum(z[i] for i in range(n) if i not in Sa)
                        if Zc * R < 0:
                            ok = False
                            break
                    if ok:
                        some = True
                        break
                if K % 3 != 0 and some:
                    viol += 1
                if K % 3 == 0:
                    mult3 += 1
                    if some:
                        nonvac += 1
    return {"law": law, "n": n, "partitions": len(parts), "configs": configs, "violations": viol,
            "configs_K_multiple_of_3": mult3, "of_which_some_partition_has_zero_slack": nonvac}


def check_L3(n):
    m = (n - 1) // 2
    nu_p, nu_m = Fr(m + 1, n), Fr(m, n)
    worst = Fr(0)
    rows = []
    for l in range(1, m + 2):
        cnt = {"pp": l, "pm": m + 1 - l, "mp": m + 1 - l, "mm": l - 1}
        mu = {k: Fr(v, n) for k, v in cnt.items()}
        uu = (cnt["pp"] + cnt["mm"] - cnt["pm"] - cnt["mp"])
        K = (Fr(uu) - Fr(1, n)) / (n - Fr(1, n))
        e = mu["pp"] - nu_p * nu_p
        ok = (mu["pm"] - nu_p * nu_m == -e) and (mu["mp"] - nu_m * nu_p == -e) and (mu["mm"] - nu_m * nu_m == e)
        ident = (e == K * (n - Fr(1, n)) / (4 * n))
        if not (ok and ident):
            rows.append({"l": l, "fails": True})
        if K != 0:
            worst = max(worst, abs(e) / abs(K))
    return {"n": n, "identity_holds_for_all_l": not rows, "max_|mu - nu nu|/|K|": str(worst), "failures": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "..", "results", "anyshape-recheck"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rec = {"script": "checks/recheck_shapes_lattice.py", "seed": None, "note": "exhaustive enumeration, exact arithmetic",
           "L1": [], "L2": [], "L3": []}
    for law in LAWS:
        for n, J in ((6, 0), (8, 0), (10, 0), (6, 2), (7, 1), (9, 1), (11, 1), (9, 3)):
            r = check_L1(law, n, J)
            rec["L1"].append(r)
            print("L1", r)
    for law in LAWS:
        for n in (6, 9):
            r = check_L2(law, n)
            rec["L2"].append(r)
            print("L2", r)
    for n in (5, 7, 21, 101, 1001):
        r = check_L3(n)
        rec["L3"].append(r)
        print("L3", r)
    path = os.path.join(args.out, "lattice_checks.json")
    with open(path, "w", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
    print("written", path)


if __name__ == "__main__":
    main()
