"""Independent check: recheck every number of Section 5 of a working note against its record.

Reads the note's table (Section 5) and results/tightness-pivot-certified/enclosures.jsonl, and the stored table
results/tightness-pivot-certificate/table_tau*.jsonl. Exact arithmetic (Fraction, Decimal) where rounding matters.
No random numbers. Usage: python recheck_note_numbers.py  (from anywhere)."""
import json, math, re
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction as F
from pathlib import Path

P = Path(__file__).resolve().parents[2]
note = (P / "a working note").read_text(encoding="utf-8")
enc = [json.loads(l) for l in (P / "results/tightness-pivot-certified/enclosures.jsonl").read_text().splitlines() if l.strip()]
tab = {}
for f in ("table_tau0.0625.jsonl", "table_tau1.jsonl"):
    for l in (P / "results/tightness-pivot-certificate" / f).read_text().splitlines():
        if l.strip():
            r = json.loads(l); tab[(r["n"], r["T"], F(r["tau"]))] = r
rows = re.findall(r"^\| (1/16|1) \| (\d+) \| ([\d,]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$", note, re.M)
print("rows in the note's table:", len(rows))
E = {(e["n"], e["T"], F(e["tau"])): e for e in enc}
issues = []
def dec_up(x, nd):
    return Decimal(x).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_CEILING)
for tau, n, T, g, rho, fl, cert, rec in rows:
    key = (int(n), int(T.replace(",", "")), F(tau)); e = E[key]; r = tab[key]
    gam, rh = F(e["gamma"]), F(e["rho"])
    if F(r["full"]["gamma"]) != gam or F(r["rho"]) != rh: issues.append((key, "gamma/rho not the stored floats"))
    if f"{float(gam):.3f}" != g: issues.append((key, "gamma", g))
    if f"{float(rh):.4f}" != rho: issues.append((key, "rho", rho, float(rh)))
    floor = gam / (1 + gam * rh)
    tr = F(math.floor(floor * 10**4), 10**4)
    if f"{float(tr):.4f}" != fl: issues.append((key, "floor", fl, float(floor)))
    if str(dec_up(e["total_upper"], 6)) != cert: issues.append((key, "certified", cert, e["total_upper"]))
    ft = Decimal(repr(r["full"]["fail_total"]))
    near = str(ft.quantize(Decimal("0.000001")))
    upr = str(ft.quantize(Decimal("0.000001"), rounding=ROUND_CEILING))
    if rec not in (near, upr): issues.append((key, "record", rec, r["full"]["fail_total"]))
    if rec != near: issues.append((key, "record value printed rounded up, not to nearest", rec, near))
    if not Decimal(e["total_upper"]) <= ft: issues.append((key, "certified total above record total"))
    if e["record_total"] != r["full"]["fail_total"]: issues.append((key, "record_total copy differs"))
    parts = r["full"]["fail_groups"] + 0.002 + r["full"]["fail_members"]
    if abs(parts - r["full"]["fail_total"]) > 1e-15: issues.append((key, "record total != groups + 0.002 + members", parts))
print("issues:", issues if issues else "none")
tots = [Decimal(e["total_upper"]) for e in enc]
print("smallest/largest certified total (rounded up to 6 decimals):", dec_up(str(min(tots)), 6), dec_up(str(max(tots)), 6))
w = max(Decimal(d["M_minus_1"][1]) - Decimal(d["M_minus_1"][0]) for e in enc
        for d in list(e["groups"].values()) + [e["two"], e["member_K"], e["member_Kc"]])
print("largest width of a moment enclosure:", f"{w:.3e}")
dg = max(abs(Decimal(d["T_logM_upper"]) - Decimal(repr(d["record_T_logM"]))) for e in enc for d in e["groups"].values())
dm = max(abs(Decimal(e[k]["T_logM_upper"]) - Decimal(repr(e[k]["record_expo"]))) for e in enc for k in ("member_K", "member_Kc"))
dt = max(abs(Decimal(e["two"]["T_logM_upper"]) - Decimal(repr(e["two"]["record_rho_expo"]))) for e in enc)
print(f"largest |T log M upper - record|: groups {dg:.3e}, members {dm:.3e}, two-sided {dt:.3e}")
mt = max(Decimal(e[k]["tails"]) for e in enc for k in ("two", "member_K", "member_Kc"))
mg = max(Decimal(d["tails"]) for e in enc for d in e["groups"].values())
print(f"largest tail bound: auxiliary moments {mt:.4e}, group moments {mg:.4e}")
print("cells certified:", sum(e["certified"] for e in enc), "of", len(enc))
print("cells in the stored table:", len(tab), "with a floor:", sum(1 for r in tab.values() if r["full"].get("ok")))
