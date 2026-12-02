r"""jointregime_stored.py: the pre-registered comparison of the cut-and-cover formula with the stored simulations.

Registered in paper1a/results/joint-regime/PREREGISTRATION.md before the first run on a stored venture.
Every stored venture (verify_tightness_light_{pilot,core,ext}.jsonl) is regenerated from its own seed
[20261012, 14, n, theta, rep]. Per venture: the check of the regeneration, F_hat for the heavy class, the ratio of
the cut alone, the cover deficits, m = sqrt(T) (r_inf - r_stored) and the linear term lin of Theorem 3.

Truth sources: the stored budgets (exact separation, tolerance 1e-7 V), closed forms for the limit game, linear
programs for the cover minima. No random draw other than the regeneration.

Run:  python jointregime_stored.py [workers] [--dry]      (--dry: fresh seeds rep >= 1000, timing only, no stored value read)
Output (record folder): stored_ventures.jsonl (appended as ventures finish; a restart skips what is done),
stored.txt, stored.json.
"""
from __future__ import annotations

import json
import math
import sys
import time
from multiprocessing import Pool

import numpy as np

import jointregime_common as c

MAXQ = 26
EPS = 1e-5


def one(rec):
    n, theta, rep = rec["n"], rec["theta"], rec["rep"]
    t0 = time.perf_counter()
    Z, w, T = c.sim_draw(n, theta, rep)
    out = dict(n=n, theta=theta, rep=rep, file=rec.get("_file"), T=T)
    k = int((w == 2.0).sum())
    out["k"] = k
    parts = c.venture_parts(Z, w)
    if "F" in rec:
        ok = (list(map(float, w)) == list(map(float, rec["weights"]))
              and abs(parts["V"] - rec["V"]) <= 1e-9 * abs(rec["V"])
              and abs(parts["Pi"] - rec["Pi"]) <= 1e-9 * abs(rec["Pi"])
              and abs(parts["L"] - rec["L"]) <= 1e-9 * abs(rec["L"]))
        out["regenerated"] = bool(ok)
        if not ok:
            return out
    if max(k, n - k) > MAXQ:
        out["skipped"] = "class larger than 26"
        return out
    fo = c.formula(Z, w, parts=parts)
    lp = c.limit_profile(n, k, c.TAU_SIM)
    s = math.sqrt(T)
    Lr = parts["L"] / (2.0 * parts["Pi"])
    lin = 0.0
    if 0 < k < n and lp["F_inf"] < 1.0:
        A = lp["L"] / (2.0 * lp["Pi"] * (lp["dH"] + lp["cH"]))
        lin = A * ((1.0 - lp["F_inf"]) * fo["delta_L"] + fo["delta_H"]) / s
    out.update(F_hat=fo["F_hat"], F_cut=fo["F_cut"], delta_L=fo["delta_L"], delta_H=fo["delta_H"], r_inf=lp["r_inf"],
               F_inf=lp["F_inf"], lin=lin, m_hat=s * (lp["r_inf"] - fo["F_hat"] * Lr),
               m_cut=s * (lp["r_inf"] - fo["F_cut"] * Lr), central=bool(1 <= k <= n - 3))
    if "F" in rec:
        out.update(F=rec["F"], e=fo["F_hat"] - rec["F"], m=s * (lp["r_inf"] - rec["r"]))
    out["seconds"] = time.perf_counter() - t0
    return out


def mean_se(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan")
    return float(x.mean()), (float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("nan"))


def report(rows):
    lines = [f"jointregime_stored.py, {c.utc_now()}", ""]
    done = [r for r in rows if "e" in r]
    bad = [r for r in rows if r.get("regenerated") is False]
    skipped = [r for r in rows if "skipped" in r]
    lines.append(f"Ventures: {len(rows)} read, {len(done)} computed, {len(bad)} not regenerated, {len(skipped)} skipped "
                 f"(a class larger than {MAXQ}).")
    for r in bad + skipped:
        lines.append(f"  not computed: n={r['n']} theta={r['theta']} rep={r['rep']} k={r['k']} "
                     f"({'regeneration differs' if r in bad else r['skipped']})")
    viol = [r for r in done if r["e"] < -EPS]
    lines += ["", f"P1 (bound): smallest e = {min(r['e'] for r in done):.3e}; ventures with e < -1e-5: {len(viol)}. "
              + ("Verdict: the bound holds in every venture." if not viol else "Verdict: VIOLATED.")]
    for r in viol:
        lines.append(f"  violation: n={r['n']} theta={r['theta']} rep={r['rep']} k={r['k']} e={r['e']:.3e}")
    cells = sorted({(r["n"], r["theta"]) for r in done})
    lines += ["", "P2 and P3 by cell. D = mean of (m - lin) on the central ventures.",
              "| n | theta | T | ventures | exact, all | central | exact, central | mean m central (se) | mean lin central (se) "
              "| lin/m | D (se) | P3 | mean m, non-central (count) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out_cells = []
    for n, th in cells:
        rs = [r for r in done if r["n"] == n and r["theta"] == th]
        ce = [r for r in rs if r["central"]]
        nc = [r for r in rs if not r["central"]]
        ex = sum(abs(r["e"]) <= EPS for r in rs)
        exc = sum(abs(r["e"]) <= EPS for r in ce)
        mm, ms = mean_se([r["m"] for r in ce])
        lm, ls = mean_se([r["lin"] for r in ce])
        D, Ds = mean_se([r["m"] - r["lin"] for r in ce])
        verdict = "n/a"
        if th >= 100 and len(ce) > 1:
            verdict = "pass" if (abs(D) <= 3 * Ds or abs(D) <= 0.10 * abs(mm)) else "fail"
        ncm = mean_se([r["m"] for r in nc])[0] if nc else float("nan")
        out_cells.append(dict(n=n, theta=th, T=rs[0]["T"], ventures=len(rs), exact=ex, central=len(ce), exact_central=exc,
                              m=mm, m_se=ms, lin=lm, lin_se=ls, D=D, D_se=Ds, P3=verdict, noncentral=len(nc),
                              m_noncentral=ncm))
        lines.append(f"| {n} | {th} | {rs[0]['T']} | {len(rs)} | {ex} | {len(ce)} | {exc} | {mm:.2f} ({ms:.2f}) | "
                     f"{lm:.2f} ({ls:.2f}) | {lm / mm:.3f} | {D:+.2f} ({Ds:.2f}) | {verdict} | "
                     f"{ncm:.2f} ({len(nc)}) |")
    lines += ["", "P2 verdicts (central ventures, theta >= 100 pooled):"]
    p2 = {}
    for n in sorted({r["n"] for r in done}):
        ce = [r for r in done if r["n"] == n and r["theta"] >= 100 and r["central"]]
        if not ce:
            continue
        sh = sum(abs(r["e"]) <= EPS for r in ce) / len(ce)
        v = "inside" if sh >= 0.90 else ("partly" if sh >= 0.50 else "outside")
        worst = max(r["e"] for r in ce)
        p2[n] = dict(share=sh, ventures=len(ce), verdict=v, largest_e=worst)
        lines.append(f"  n={n}: {sum(abs(r['e']) <= EPS for r in ce)} of {len(ce)} exact, share {sh:.3f}: {v}. "
                     f"Largest e = {worst:.3e}")
    fails = [cc for cc in out_cells if cc["P3"] == "fail"]
    v3 = ("the law reproduces the stored plateau" if len(fails) <= 1 else
          ("partly" if len(fails) <= 3 else "does not reproduce"))
    lines += ["", f"P3 verdict: {len(fails)} failing cells of {sum(cc['P3'] != 'n/a' for cc in out_cells)} with theta >= 100: "
              f"{v3}."]
    lines += ["", "P4 (descriptive), central ventures with theta >= 100, by n:",
              "| n | ventures | corr(m, lin) | sd of m | sd of m - lin | mean of sqrt(T)(r_inf - r_cut) (se) "
              "| mean of m - m_hat (se) |", "|---|---|---|---|---|---|---|"]
    p4 = {}
    for n in sorted({r["n"] for r in done}):
        ce = [r for r in done if r["n"] == n and r["theta"] >= 100 and r["central"]]
        if len(ce) < 3:
            continue
        m = np.array([r["m"] for r in ce])
        li = np.array([r["lin"] for r in ce])
        mc, mcs = mean_se([r["m_cut"] for r in ce])
        dh, dhs = mean_se([r["m"] - r["m_hat"] for r in ce])
        co = float(np.corrcoef(m, li)[0, 1])
        p4[n] = dict(ventures=len(ce), corr=co, sd_m=float(m.std(ddof=1)), sd_resid=float((m - li).std(ddof=1)),
                     m_cut=mc, m_cut_se=mcs, m_minus_mhat=dh, m_minus_mhat_se=dhs)
        lines.append(f"| {n} | {len(ce)} | {co:.3f} | {m.std(ddof=1):.2f} | {(m - li).std(ddof=1):.2f} | "
                     f"{mc:+.2f} ({mcs:.2f}) | {dh:+.3f} ({dhs:.3f}) |")
    lines += ["", "Exactness by distance of k from n (theta >= 100): n - k, ventures, exact"]
    for n in sorted({r["n"] for r in done}):
        rs = [r for r in done if r["n"] == n and r["theta"] >= 100]
        parts = []
        for gap in (1, 2, 3, 4):
            g = [r for r in rs if n - r["k"] == gap]
            if g:
                parts.append(f"n-k={gap}: {sum(abs(r['e']) <= EPS for r in g)}/{len(g)}")
        g = [r for r in rs if r["k"] == 0 or r["k"] == n]
        lines.append(f"  n={n}: " + ", ".join(parts) + (f", equal weights: {len(g)}" if g else ""))
    return lines, dict(cells=out_cells, P1_violations=len(viol), P2=p2, P3_fails=len(fails), P3_verdict=v3, P4=p4,
                       computed=len(done), not_regenerated=len(bad), skipped=len(skipped))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    workers = int(args[0]) if args else 4
    c.RECORD.mkdir(parents=True, exist_ok=True)
    if "--dry" in sys.argv:
        tasks = [dict(n=n, theta=th, rep=1000 + i) for n, th in ((15, 100), (20, 100), (25, 100), (30, 100))
                 for i in range(2)]
        with Pool(workers) as pool:
            for r in pool.imap_unordered(one, tasks):
                print(r["n"], r["theta"], r["k"], f"{r.get('seconds', 0):.1f}s", flush=True)
        return
    path = c.RECORD / "stored_ventures.jsonl"
    have = {}
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                have[(r["file"], r["n"], r["theta"], r["rep"])] = r
    recs = c.stored_records()
    todo = [r for r in recs if (r["_file"], r["n"], r["theta"], r["rep"]) not in have]
    todo.sort(key=lambda r: (r["n"], r["theta"]))
    if todo:
        with Pool(workers) as pool, open(path, "a", encoding="utf-8", newline="\n") as fh:
            for i, r in enumerate(pool.imap_unordered(one, todo)):
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                have[(r["file"], r["n"], r["theta"], r["rep"])] = r
                if (i + 1) % 50 == 0:
                    print(f"{i + 1} of {len(todo)} done", flush=True)
    rows = sorted(have.values(), key=lambda r: (r["n"], r["theta"], r["file"], r["rep"]))
    lines, summary = report(rows)
    with open(c.RECORD / "stored.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    c.write_json(c.RECORD / "stored.json", summary)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
