r"""check_records.py (independent check of a working note): every number of Tables 1 and 2 and of the text,
rechecked against the records, and the totals recomputed from the stored enclosures.

Independent of the note's scripts: reads only the jsonl records and the note's markdown. The totals are recomputed
in Arb ball arithmetic (python-flint) from the stored decimal upper ends of M - 1 (an upper end of M - 1 gives an
upper bound of M^T because M > 0 and t -> t^T is increasing), with exact binomial coefficients and exact binomial
weights 2^-n binom(n, k). No random numbers are drawn.

Usage: python check_records.py   (writes check_records.txt beside this script)
"""
import json
import math
import re
from decimal import Decimal
from fractions import Fraction
from math import comb
from pathlib import Path

from flint import arb, ctx, fmpq

ctx.prec = 200
HERE = Path(__file__).resolve().parent
RES = HERE.parent
REC = RES / "tightness-pivot-sharpened"
NOTE = RES.parent / "theory" / "notes" / "a working note"
out = []


def say(s=""):
    out.append(s)
    print(s)


def A(x):
    x = Fraction(x)
    return arb(fmpq(x.numerator, x.denominator))


def D(s):
    """Exact rational of a decimal string"""
    return Fraction(Decimal(s))


def powT(m1_up, T):
    return (1 + A(D(m1_up))) ** T


def trunc4(q):
    return math.floor(q * 10 ** 4) / 10 ** 4


def ceil6(x):
    return math.ceil(x * 1e6) / 1e6


fixed = [json.loads(l) for l in (REC / "fixed.jsonl").read_text().splitlines() if l.strip()]
rand = [json.loads(l) for l in (REC / "random.jsonl").read_text().splitlines() if l.strip()]
before = {}
for l in (RES / "tightness-pivot-certified" / "enclosures.jsonl").read_text().splitlines():
    if l.strip():
        r = json.loads(l)
        g, rho = Fraction(r["gamma"]), Fraction(r["rho"])
        before[(r["n"], r["T"], str(Fraction(r["tau"])))] = (trunc4(float(g / (1 + g * rho))), float(Fraction(Decimal(r["q_groups_upper"]))), r["certified"])

lines = NOTE.read_text().splitlines()
t1, t2 = {}, {}
for l in lines:
    c = [x.strip() for x in l.strip().strip("|").split("|")]
    if len(c) == 9 and c[0] in ("1/16", "1") and c[1].isdigit() and "," in c[2]:
        t1[(int(c[1]), int(c[2].replace(",", "")), c[0])] = c
    if len(c) == 9 and c[0] in ("1/16", "1") and c[1].isdigit() and " to " in c[2]:
        t2[(int(c[1]), c[0])] = c
say(f"parsed {len(t1)} rows of Table 1 and {len(t2)} rows of Table 2 from the note")

say("\nTable 1 (fixed k = floor(n/2)): recomputed total from stored enclosures, against record and note")
mism = []
worst_gap = Fraction(0)
higher = lower = 0
for r in fixed:
    key = (r["n"], r["T"], r["tau"])
    note = t1[key]
    if r.get("floor") is None:
        ok = note[3] == "none" and note[6] == "none"
        say(f"  {key}: no floor in record; note row {'agrees' if ok else 'DISAGREES'}; before {before.get(key)}")
        if not ok:
            mism.append(key)
        continue
    n, T, k = r["n"], r["T"], r["k"]
    assert k == n // 2
    js = sorted(int(j) for j in r["groups"])
    assert js == list(range(2, n)), (key, js)
    qg = arb(0)
    for j in js:
        d = r["groups"][str(j)]
        term = comb(n, j) * powT(d["M_minus_1"][1], T)
        tu = float(D(d["term_upper"]))
        worst_gap = max(worst_gap, Fraction(abs(float(term.upper()) - tu) / tu))
        qg += term
    th = Fraction(r["theta"])
    qr = powT(r["two_M_minus_1"][1], T)
    qk = k * powT(r["member_M_minus_1"][1], T) if th > 0 else arb(0)
    if th == 0:
        assert "member_M_minus_1" not in r
    tot = qg + qr + qk
    tot_up = float(tot.upper())
    rec_tot = float(D(r["total_upper"]))
    gam, rho = Fraction(r["gamma"]), Fraction(r["rho"])
    fl = gam / (1 + gam * rho)
    assert Fraction(r["floor"]) == fl
    assert all(r["groups"][str(j)]["lam"] >= 0 for j in js) and r["lam_rho"] >= 0
    assert 0 < gam <= 1 and 0 <= th <= 1 and rho > 0
    rel = abs(tot_up - rec_tot) / rec_tot
    cert = (tot <= A(Fraction(1, 20))) is True
    nrow = note
    checks = dict(gamma=f"{float(gam):.3f}" == nrow[3],
                  theta=(str(th) if th not in (0, 1) else str(int(th))) == nrow[4],
                  rho=f"{float(rho):.4f}" == nrow[5],
                  floor=f"{trunc4(float(fl)):.4f}" == nrow[6],
                  total=f"{ceil6(rec_tot):.6f}" == nrow[7] and f"{ceil6(tot_up):.6f}" == nrow[7],
                  before=(nrow[8] == "none" and key not in before) or (key in before and f"{before[key][0]:.4f}" == nrow[8]))
    printed = float(nrow[6])
    gap = fl - Fraction(nrow[6])
    assert gap >= 0, key
    if key in before:
        if printed > before[key][0]:
            higher += 1
        elif printed < before[key][0]:
            lower += 1
    bad = [c for c, v in checks.items() if not v]
    if bad or not cert:
        mism.append((key, bad, cert))
    say(f"  {key}: total recomputed <= {tot_up:.9f} (record {rec_tot:.9f}, rel. diff {rel:.1e}), <= 1/20: {cert}; "
        f"floor {float(fl):.6f} printed {nrow[6]}; note row checks {'all agree' if not bad else bad}")
say(f"  largest relative difference of a recomputed group term from its stored term_upper: {float(worst_gap):.1e}")
say(f"  rows with a disagreement or a total above 1/20: {mism if mism else 'none'}")
say(f"  printed floor against 'before': higher in {higher}, lower in {lower}")
tots = [float(D(r['total_upper'])) for r in fixed if r.get('floor') is not None]
say(f"  certified totals between {ceil6(min(tots)):.6f} and {ceil6(max(tots)):.6f} (rounded up); cells with a floor: {len(tots)}")
bg = [v[1] for v in before.values()]
say(f"  'before' (certification record): {len(before)} cells, groups' certified share between {min(bg):.4f} and {max(bg):.4f}")
for tau in ("1/16", "1"):
    say(f"  Section 1, T = 8760, tau = {tau}: now " + ", ".join(t1[(n, 8760, tau)][6] for n in (10, 15, 20, 25, 30, 40))
        + "; before " + ", ".join(t1[(n, 8760, tau)][8] for n in (10, 15, 20, 25, 30, 40)))

say("\nTable 2 (weights uniform on {1, 2}, T = 8760): KK, weights, totals, floors")


def central(n, cut=Fraction(22, 1000)):
    best = None
    for k0 in range(2, n // 2 + 1):
        pout = 1 - sum(Fraction(comb(n, k), 2 ** n) for k in range(k0, n - k0 + 1))
        if pout <= cut:
            best = (k0, pout)
    return best


mism2 = []
diffs = []
for r in rand:
    n, T = r["n"], r["T"]
    key = (n, r["tau"])
    note = t2[key]
    k0, pout = central(n)
    KK = list(range(k0, n - k0 + 1))
    assert [KK[0], KK[-1]] == r["KK"] and Fraction(r["p_out"]) == pout, key
    qg = arb(0)
    js = sorted(int(j) for j in r["groups"])
    assert js == list(range(2, n))
    for j in js:
        qg += comb(n, j) * powT(r["groups"][str(j)]["M_minus_1"][1], T)
    tot = A(pout) + qg
    floors = {}
    thl = []
    gam = Fraction(r["gamma"])
    assert [d["k"] for d in r["per_k"]] == KK
    for d in r["per_k"]:
        k = d["k"]
        assert Fraction(d["pmf"]) == Fraction(comb(n, k), 2 ** n)
        th, rho = Fraction(d["theta"]), Fraction(d["rho"])
        qr = powT(d["two_M_minus_1"][1], T)
        qk = k * powT(d["member_M_minus_1"][1], T) if th > 0 else arb(0)
        tot += A(Fraction(comb(n, k), 2 ** n)) * (qr + qk)
        fl = gam / (1 + gam * rho)
        assert Fraction(d["floor"]) == fl
        floors[k] = fl
        if th < 1:
            thl.append(f"{k} ({th})")
    tot_up = float(tot.upper())
    rec_tot = float(D(r["total_upper"]))
    uf = min(floors.values())
    kmid = n // 2
    fk = f"{trunc4(float(floors[KK[0]])):.4f}, {trunc4(float(floors[kmid])):.4f}, {trunc4(float(floors[KK[-1]])):.4f}"
    cert = (tot <= A(Fraction(1, 20))) is True
    checks = dict(KK=note[2] == f"{KK[0]} to {KK[-1]}", pout=note[3] == f"{float(pout):.5f}", gamma=note[4] == f"{float(gam):.3f}",
                  total=note[5] == f"{ceil6(rec_tot):.6f}" == f"{ceil6(tot_up):.6f}", uf=note[6] == f"{trunc4(float(uf)):.4f}",
                  fk=note[7] == fk, theta=note[8] == (", ".join(thl) if thl else "none"))
    bad = [c for c, v in checks.items() if not v]
    argmin = [k for k in KK if floors[k] == uf]
    diffs.append((trunc4(float(floors[kmid])) - trunc4(float(uf)), key))
    if bad or not cert:
        mism2.append((key, bad, cert))
    say(f"  {key}: KK {KK[0]}..{KK[-1]}, Pr out {float(pout):.6f}; total recomputed <= {tot_up:.9f} (record {rec_tot:.9f}); "
        f"<= 1/20: {cert}; uniform floor {trunc4(float(uf)):.4f} at k = {argmin}; f(k): {fk}; theta<1: {thl}; "
        f"note row {'all agree' if not bad else bad}")
say(f"  rows with a disagreement or a total above 1/20: {mism2 if mism2 else 'none'}")
diffs.sort()
say(f"  floor at floor(n/2) minus uniform floor (truncated values): smallest {diffs[0][0]:.4f} at {diffs[0][1]}, "
    f"largest {diffs[-1][0]:.4f} at {diffs[-1][1]}; all: {[(round(d, 4), k) for d, k in diffs]}")
say(f"  Pr(k in {{1, n - 1}}) at n = 10: {2 * 10 / 1024:.5f}")

(HERE / "check_records.txt").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")

lams = []
for r in fixed + rand:
    for d in r.get("groups", {}).values():
        lams.append(("group", d["lam"]))
    for d in ([r] if "lam_rho" in r else []) + r.get("per_k", []):
        lams.append(("rho", d["lam_rho"]))
        if "lam_K" in d and d["lam_K"] is not None:
            lams.append(("member", d["lam_K"]))
say(f"\nChernoff parameters in the two records: {len(lams)}, smallest {min(l for _, l in lams):.4f} "
    f"(group {min(l for t, l in lams if t == 'group'):.4f}, rho {min(l for t, l in lams if t == 'rho'):.4f}, "
    f"member {min(l for t, l in lams if t == 'member'):.4f})")
(HERE / "check_records.txt").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
