r"""realized_energy.py: does a zero budget in the census switch on where the venture's REALIZED margins allow a
co-partition? For each venture of results/threshold_census.jsonl, regenerate its markets from the seed and compute
    rho_k = sum_t ln(1/p_k(|y_t|)) / (n ln k),  y_t = sum_i z_it / sqrt(n),  k = 2..8 (equal parts; p_k as in
    copartition_constants.py, Monte Carlo seed [20261106, 600 + k], 2,000,000 draws),
the realized (quenched) first-moment ratio: the expected number of k-way co-partitions given the margins is about
exp(n ln k (1 - rho_k)). Then P(F = 0) by bins of rho_min = min_k rho_k, pooled and by n.
  python checks/realized_energy.py --census ../results/threshold_census.jsonl --out ../results/realized_energy.json
"""
import argparse, json, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from threshold_census import draw


def table(k, N=2_000_000):
    G = np.random.default_rng([20261106, 600 + k]).standard_normal((N, k))
    M = np.sort((G - G.mean(1, keepdims=True)).max(1) / ((k - 1) / np.sqrt(k)))
    grid = np.linspace(1e-4, 14, 140001); p = np.searchsorted(M, grid, side="right") / N
    y0 = grid[np.argmax(p > 2e-4)]; m = (grid >= y0) & (grid <= 3 * y0)
    C = np.exp(np.mean(np.log(p[m]) - (k - 1) * np.log(grid[m])))
    lnv = np.where(grid >= y0, -np.log(np.clip(p, 1e-300, 1)), -(np.log(C) + (k - 1) * np.log(grid)))
    return lambda y: np.interp(np.abs(y), grid, lnv, left=-(np.log(C) + (k - 1) * np.log(1e-4)), right=0.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--census"); ap.add_argument("--out"); a = ap.parse_args()
    K = range(2, 9); L = {k: table(k) for k in K}
    rows = [json.loads(l) for l in open(a.census) if l.strip()]
    rec = []
    for r in rows:
        Z, T = draw(r["n"], r["theta"], r["rep"]); y = Z.sum(0) / np.sqrt(r["n"])
        rho = {k: float(L[k](y).sum() / (r["n"] * np.log(k))) for k in K}
        kmin = min(rho, key=rho.get)
        rec.append(dict(n=r["n"], theta=r["theta"], rep=r["rep"], F_zero=r["F_zero"], witness=r["witness"], rho=rho,
                        rho_min=rho[kmin], k_min=kmin))
    bins = [0, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.7, 2.2, 99]
    out = dict(bins=bins, pooled=[], by_n={})
    def tab(R):
        res = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            B = [x for x in R if lo <= x["rho_min"] < hi]
            if B: res.append(dict(lo=lo, hi=hi, count=len(B), P_F0=float(np.mean([x["F_zero"] for x in B])),
                                  other=int(sum(x["witness"] == "other" for x in B))))
        return res
    out["pooled"] = tab(rec)
    for n in sorted({x["n"] for x in rec}): out["by_n"][str(n)] = tab([x for x in rec if x["n"] == n])
    W = [x for x in rec if x["F_zero"] and x["witness"] != "other"]
    kw = lambda x: 2 if x["witness"] == "cut" else int(x["witness"].split("-")[1])
    out["witness_k_vs_kmin"] = dict(agree=sum(kw(x) == x["k_min"] for x in W), total=len(W))
    json.dump(out, open(a.out, "w"), indent=1)
    print("rho_min bin       count  P(F=0)  other")
    for b in out["pooled"]: print(f"[{b['lo']:4.2f}, {b['hi']:5.2f})  {b['count']:6d}  {b['P_F0']:.3f}  {b['other']:5d}")
    for n in ("10", "20"):
        print(f"n = {n}: " + ", ".join(f"[{b['lo']},{b['hi']}): {b['P_F0']:.2f} ({b['count']})" for b in out["by_n"][n]))
    print("witness k equals the k minimising rho:", out["witness_k_vs_kmin"])


if __name__ == "__main__":
    sys.exit(main())
