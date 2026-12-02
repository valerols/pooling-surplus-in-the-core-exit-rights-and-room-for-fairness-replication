r"""realized_energy_exact.py: realized_energy.py with the exact co-partition counts in place of the Stirling count.

realized_energy.py normalises the realized ratio by n ln k, the exponential (Stirling) approximation of the number of
equal k-way partitions; outlier_check.py likewise uses e^{n H(x)} for the number of cuts of shares x. Here
    rho_k^exact = sum_t ln(1/p_k(|y_t|)) / ln N_k(n),
    N_k(n) = n! / ((q+1)!^r q!^(k-r) r! (k-r)!),  n = k q + r,
the exact number of unordered partitions of the n members into k groups of sizes as equal as possible, so the expected
number of such co-partitions given the margins is exactly exp(ln N_k (1 - rho_k^exact)), equal to one at rho = 1. p_k is
the equal-shares agreement probability of realized_energy.py (same Monte Carlo tables, seeds [20261106, 600 + k],
2,000,000 draws); for k not dividing n the shares are within 1/n of 1/k, as before. The outlier file gets the exact
ln E[count] at the witness's shares, ln binom(n, m) (halved for m = n/2) - sum_t ln(1/p_x(|y_t|)), next to the recorded
Stirling value. Old outputs are not touched; new ones: results/realized_energy_exact.json,
results/realized_energy_outliers_exact.json. Deterministic; not resumable (seconds).
  python checks/realized_energy_exact.py --census ../results/threshold_census.jsonl --outliers ../results/realized_energy_outliers.json --out ../results/realized_energy_exact.json --out-outliers ../results/realized_energy_outliers_exact.json
"""
import argparse, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from threshold_census import draw
from realized_energy import table
from outlier_check import lninv_px

BINS = [0, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.7, 2.2, 99]


def ln_count(n, k):
    q, r = divmod(n, k)
    return (math.lgamma(n + 1) - r * math.lgamma(q + 2) - (k - r) * math.lgamma(q + 1)
            - math.lgamma(r + 1) - math.lgamma(k - r + 1))


def tab(R, key):
    res = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        B = [x for x in R if lo <= x[key] < hi]
        if B: res.append(dict(lo=lo, hi=hi, count=len(B), P_F0=float(np.mean([x["F_zero"] for x in B])),
                              other=int(sum(x["witness"] == "other" for x in B))))
    return res


def crossing(R, key, level):
    """Rho where P(F = 0) falls through `level`: isotonic (decreasing) fit on 40 quantile bins, linear interpolation."""
    R = sorted(R, key=lambda x: x[key]); chunks = np.array_split(np.arange(len(R)), 40)
    xs = [float(np.mean([R[i][key] for i in c])) for c in chunks]; ps = [float(np.mean([R[i]["F_zero"] for i in c])) for c in chunks]
    ps = list(np.minimum.accumulate(ps))
    for j in range(1, len(xs)):
        if ps[j - 1] >= level > ps[j]:
            return xs[j - 1] + (ps[j - 1] - level) / (ps[j - 1] - ps[j]) * (xs[j] - xs[j - 1])
    return None


def main():
    ap = argparse.ArgumentParser()
    for f in ("--census", "--outliers", "--out", "--out-outliers"): ap.add_argument(f)
    a = ap.parse_args()
    K = range(2, 9); L = {k: table(k) for k in K}
    rec = []
    for r in (json.loads(l) for l in open(a.census) if l.strip()):
        n = r["n"]; Z, T = draw(n, r["theta"], r["rep"]); y = Z.sum(0) / np.sqrt(n)
        s = {k: float(L[k](y).sum()) for k in K}
        rs = {k: s[k] / (n * math.log(k)) for k in K}; re = {k: s[k] / ln_count(n, k) for k in K}
        ks, ke = min(rs, key=rs.get), min(re, key=re.get)
        rec.append(dict(n=n, theta=r["theta"], rep=r["rep"], F_zero=r["F_zero"], witness=r["witness"],
                        rho_min_stirling=rs[ks], k_min_stirling=ks, rho_min_exact=re[ke], k_min_exact=ke))
    out = dict(bins=BINS, count_convention="exact: ln N_k(n), unordered nearly-equal partitions",
               pooled_exact=tab(rec, "rho_min_exact"), pooled_stirling=tab(rec, "rho_min_stirling"),
               by_n_exact={}, by_n_stirling={}, crossings={},
               ln_count_ratio={str(n): {str(k): ln_count(n, k) / (n * math.log(k)) for k in K} for n in sorted({x["n"] for x in rec})})
    for n in sorted({x["n"] for x in rec}):
        R = [x for x in rec if x["n"] == n]
        out["by_n_exact"][str(n)] = tab(R, "rho_min_exact"); out["by_n_stirling"][str(n)] = tab(R, "rho_min_stirling")
    for name, R in [("pooled", rec)] + [(f"n={n}", [x for x in rec if x["n"] == n]) for n in sorted({x["n"] for x in rec})]:
        out["crossings"][name] = {conv: {str(l): crossing(R, f"rho_min_{conv}", l) for l in (0.5, 0.1)}
                                  for conv in ("stirling", "exact")}
    out["zero_budgets_rho_ge_1.2"] = dict(stirling=sum(1 for x in rec if x["F_zero"] and x["rho_min_stirling"] >= 1.2),
                                         exact=sum(1 for x in rec if x["F_zero"] and x["rho_min_exact"] >= 1.2))
    json.dump(out, open(a.out, "w"), indent=1)
    O = json.load(open(a.outliers)); cache = {}
    for o in O:
        n = o["n"]; Z, T = draw(n, o["theta"], o["rep"]); y = Z.sum(0) / np.sqrt(n)
        m = int(round(o["shares"][0] * n)); m = min(m, n - m)
        if (n, m) not in cache: cache[(n, m)] = lninv_px([m / n, 1 - m / n])
        lb = math.lgamma(n + 1) - math.lgamma(m + 1) - math.lgamma(n - m + 1) - (math.log(2) if 2 * m == n else 0.0)
        o["expected_log_count_exact"] = lb - float(cache[(n, m)](y).sum())
        o["expected_count_exact"] = math.exp(o["expected_log_count_exact"])
    json.dump(O, open(a.out_outliers, "w"), indent=1)
    print("rho_min bin       stirling: count P(F=0)    exact: count P(F=0)")
    st = {(b["lo"]): b for b in out["pooled_stirling"]}
    for b in out["pooled_exact"]:
        s = st.get(b["lo"], dict(count=0, P_F0=float("nan")))
        print(f"[{b['lo']:4.2f}, {b['hi']:5.2f})   {s['count']:6d} {s['P_F0']:.3f}      {b['count']:6d} {b['P_F0']:.3f}")
    print("crossings P(F=0) = 0.5 / 0.1:", json.dumps(out["crossings"]))
    print("zero budgets at rho_min >= 1.2:", out["zero_budgets_rho_ge_1.2"])
    print("outliers ln E (Stirling / exact):", "; ".join(f"{o['expected_log_count_at_shares']:.3f} / {o['expected_log_count_exact']:.3f}" for o in O))


if __name__ == "__main__":
    sys.exit(main())
