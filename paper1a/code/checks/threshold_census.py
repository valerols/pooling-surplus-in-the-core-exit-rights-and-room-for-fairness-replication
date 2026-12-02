r"""threshold_census.py: census of the witnesses of a zero budget near the core-thickening threshold (Paper 1A,
Section 4.3, Proposition 27 (prop:bracket), Proposition 36 (prop:threeway)).

Model of Proposition 27 (prop:bracket): Assumption gauss with all types equal, standard normal shocks a_t and noise eps_it,
z_it = a_t + eps_it, T = round(theta n^{3/2}) markets, price gap one, no storage.

For each venture:
 * Z = the proper groups with zero slack at the market split: s_t * sum_{i in S} z_it >= 0 in every market,
   s_t = sgn sum_i z_it (Theorem 3(b) (thm:trade(b))). Enumerated exactly over all 2^n - 2 proper groups.
 * F = 0 for the needs target (almost surely) iff some balanced collection of groups in Z exists (Theorem 2(b) (thm:duality(b)) at the
   market split, which lies in the core). Decided exactly by the linear program: lambda >= 0, sum lambda_S 1_S = 1_N.
 * Order: mirroring cut check, then the linear program (decides F = 0), then, only if F = 0, the co-partition search.
   Witness type, simplest first: "cut" (S and N \ S both in Z, a mirroring cut); "copart-k" (the complements of the k
   blocks of a partition of N all lie in Z, k = 3..KMAX, found by exhaustive depth-first search); "other" (the program is
   feasible but no co-partition with k <= KMAX exists: a non-partition balanced collection; the vertex the solver returns
   is recorded); "none" (F > 0).
Seeds: numpy default_rng([20261106, n, round(1000 theta), rep]). Deterministic given the seed. Resumable: one JSON row
per venture, appended when it finishes; a restart skips finished (n, theta, rep).

  python threshold_census.py --n 10,12,14,16,18 --theta 0.3,...,2.0 --reps 100 --out census.jsonl
  python threshold_census.py --check 30          # cross-check F = 0 against nbcore.needs_budget at n = 8, 10
  python threshold_census.py --summary --out census.jsonl
  python threshold_census.py --report --out census.jsonl --report-out report.md
"""
import argparse, json, os, sys, time
import numpy as np
from scipy.optimize import linprog

SEED = 20261106
KMAX = 8
NODE_CAP = 2_000_000


def draw(n, theta, rep):
    rng = np.random.default_rng([SEED, n, int(round(1000 * theta)), rep])
    T = int(round(theta * n ** 1.5))
    a = rng.normal(0.0, 1.0, T)
    Z = a[None, :] + rng.normal(0.0, 1.0, (n, T))
    return Z, T


def zero_slack_mask(Z):
    """Boolean array over all 2^n masks (bit i = member i): zero slack at the market split in every market."""
    n, T = Z.shape
    N = 1 << n
    ok = np.ones(N, dtype=bool)
    sums = np.empty(N)
    for t in range(T):
        sums[0] = 0.0
        for i in range(n):
            sums[1 << i:1 << (i + 1)] = sums[:1 << i] + Z[i, t]
        s = np.sign(sums[N - 1])
        ok &= s * sums >= -1e-12
    ok[0] = ok[N - 1] = False
    return ok


def find_copartition(cof, full, kmax=KMAX):
    """Smallest k >= 2 such that N is partitioned into k sets of the co-family cof (masks). Returns (k, blocks, truncated)."""
    cof = np.asarray(cof, dtype=np.int64)
    nodes = [0]; truncated = [False]
    def dfs(rem, depth, k, chosen):
        if rem == 0:
            return chosen if depth == k else None
        if depth == k:
            return None
        nodes[0] += 1
        if nodes[0] > NODE_CAP:
            truncated[0] = True; return None
        low = rem & -rem
        cand = cof[((cof & low) != 0) & ((cof & ~rem) == 0)]
        if depth == k - 1:
            return chosen + [rem] if np.any(cand == rem) else None
        for A in cand:
            A = int(A)
            if A == rem:
                continue
            r = dfs(rem & ~A, depth + 1, k, chosen + [A])
            if r is not None:
                return r
        return None
    for k in range(2, kmax + 1):
        nodes[0] = 0
        r = dfs(full, 0, k, [])
        if r is not None:
            return k, r, truncated[0]
    return None, None, truncated[0]


def cone_lp(masks, n):
    """Is 1_N a nonnegative combination of the indicators of the masks? Returns (feasible, support, weights)."""
    m = len(masks)
    A = ((masks[None, :] >> np.arange(n)[:, None]) & 1).astype(float)
    res = linprog(np.ones(m), A_eq=A, b_eq=np.ones(n), bounds=(0, None), method="highs",
                  options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
    if res.status != 0:
        return False, None, None
    sup = np.flatnonzero(res.x > 1e-9)
    return True, masks[sup], res.x[sup]


def one(n, theta, rep):
    t0 = time.time()
    Z, T = draw(n, theta, rep)
    ok = zero_slack_mask(Z)
    full = (1 << n) - 1
    zs = np.flatnonzero(ok).astype(np.int64)
    pop = np.array([bin(int(m)).count("1") for m in zs]) if len(zs) else np.array([], int)
    row = dict(n=n, theta=theta, rep=rep, T=T, seed=[SEED, n, int(round(1000 * theta)), rep], n_zero_slack=int(len(zs)),
               zero_slack_by_size={int(s): int(c) for s, c in zip(*np.unique(pop, return_counts=True))} if len(zs) else {})
    halving = (pop == n // 2)
    cut = ok & ok[::-1]
    row["mirror_cuts"] = int(cut.sum() // 2)
    row["mirror_halvings"] = int((cut[zs] & halving).sum() // 2) if len(zs) else 0
    if row["mirror_cuts"] > 0:
        row.update(F_zero=True, witness="cut", k=2)
    else:
        feas, sup, wts = cone_lp(zs, n) if len(zs) else (False, None, None)
        if not feas:
            row.update(F_zero=False, witness="none", k=None)
        else:
            cof = full ^ zs
            k, blocks, trunc = find_copartition(cof, full)
            row["copart_search_truncated"] = trunc
            if k is not None:
                row.update(F_zero=True, witness=f"copart-{k}", k=k, blocks=[int(b) for b in blocks])
            else:
                row.update(F_zero=True, witness="other", k=None, lp_support=[int(s) for s in sup],
                           lp_weights=[float(w) for w in wts], lp_sizes=[bin(int(s)).count("1") for s in sup])
    row["seconds"] = time.time() - t0
    return row


def run(a):
    ns = [int(x) for x in a.n.split(",")]; ths = [float(x) for x in a.theta.split(",")]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            if l.strip():
                r = json.loads(l); done.add((r["n"], r["theta"], r["rep"]))
    with open(a.out, "a") as f:
        for n in ns:
            for th in ths:
                for rep in range(a.reps):
                    if (n, th, rep) in done:
                        continue
                    r = one(n, th, rep)
                    f.write(json.dumps(r) + "\n"); f.flush()
    return 0


def check(a):
    """F = 0 by the census rule against the exact budget of nbcore.needs_budget (small n)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from nbcore import Game, needs_budget
    bad = 0; tot = 0
    for n in (8, 10):
        for th in (0.4, 0.8, 1.2, 1.8):
            for rep in range(a.check):
                Z, T = draw(n, th, rep)
                r = one(n, th, rep)
                w = np.random.default_rng([SEED, 7, n, rep]).choice([1.0, 2.0], n)
                F = needs_budget(Game(Z, g=1.0), w).F
                agree = (F < 1e-7) == r["F_zero"]
                tot += 1; bad += (not agree)
                if not agree:
                    print("MISMATCH", n, th, rep, F, r["witness"])
    print(f"check: {tot - bad}/{tot} agree (F < 1e-7 iff a balanced collection of zero-slack groups exists)")
    return 0 if bad == 0 else 1


def summary(a):
    rows = [json.loads(l) for l in open(a.out) if l.strip()]
    cells = {}
    for r in rows: cells.setdefault((r["n"], r["theta"]), []).append(r)
    print("n theta reps  P(F=0)  cut  copart3 copart4 copart5+ other | med|Z| med#halvings")
    for (n, th), R in sorted(cells.items()):
        w = [r["witness"] for r in R]
        c = lambda pred: sum(1 for x in w if pred(x))
        print(f"{n:2d} {th:4.2f} {len(R):4d}  {np.mean([r['F_zero'] for r in R]):.2f}  {c(lambda x: x=='cut'):4d} {c(lambda x: x=='copart-3'):7d} "
              f"{c(lambda x: x=='copart-4'):7d} {c(lambda x: x.startswith('copart') and int(x.split('-')[1])>=5):8d} {c(lambda x: x=='other'):5d} | "
              f"{np.median([r['n_zero_slack'] for r in R]):7.0f} {np.median([r['mirror_halvings'] for r in R]):6.0f}")


def report(a):
    """Read-only report: P(F = 0) table, theta_1/2(n) with bootstrap intervals and extrapolation, witness census.
    Bootstrap: 2000 resamples of ventures within each cell, seed numpy default_rng([20261106, 99])."""
    import collections
    rows = [json.loads(l) for l in open(a.out) if l.strip()]
    cells = collections.defaultdict(list)
    for r in rows: cells[(r["n"], r["theta"])].append(r)
    ns = sorted({r["n"] for r in rows}); ths = np.array(sorted({r["theta"] for r in rows}))
    rng = np.random.default_rng([SEED, 99]); B = 2000
    def half(P):
        for i in range(len(ths) - 1):
            if P[i] >= 0.5 > P[i + 1]:
                return ths[i] + (P[i] - 0.5) / (P[i] - P[i + 1]) * (ths[i + 1] - ths[i])
        return np.nan
    L = ["# Threshold census (threshold_census.py --report)", "",
         f"{len(rows)} ventures; n = {ns}; theta = {ths.tolist()}; equal types, standard normal shocks and noise.", "",
         "## P(F = 0)", "", "| n | " + " | ".join(f"{t:.2f}" for t in ths) + " |", "|---|" + "---:|" * len(ths)]
    P = {}; boots = {}
    for n in ns:
        F = [np.array([r["F_zero"] for r in cells[(n, t)]], float) for t in ths]
        P[n] = np.array([f.mean() for f in F])
        L.append(f"| {n} | " + " | ".join(f"{x:.2f}" for x in P[n]) + " |")
        boots[n] = np.array([half(np.array([f[rng.integers(0, len(f), len(f))].mean() for f in F])) for _ in range(B)])
    L += ["", "## theta where P(F = 0) = 1/2 (linear interpolation), 90% bootstrap interval", "",
          "| n | theta_1/2 | 90% interval |", "|---:|---:|---|"]
    est = {}
    for n in ns:
        est[n] = half(P[n]); b = boots[n][~np.isnan(boots[n])]
        L.append(f"| {n} | {est[n]:.3f} | [{np.quantile(b, .05):.3f}, {np.quantile(b, .95):.3f}] |")
    for name, f in (("n^-1/2", lambda n: n ** -0.5), ("1/n", lambda n: 1 / n)):
        X = np.array([f(n) for n in ns]); Y = np.array([est[n] for n in ns])
        c = np.polyfit(X, Y, 1)
        bb = []
        for k in range(B):
            Yb = np.array([boots[n][k] for n in ns])
            if not np.isnan(Yb).any(): bb.append(np.polyfit(X, Yb, 1)[1])
        L.append(f"- Extrapolation theta_1/2(n) = theta_inf + b {name}: theta_inf = {c[1]:.3f}, 90% interval "
                 f"[{np.quantile(bb, .05):.3f}, {np.quantile(bb, .95):.3f}], b = {c[0]:.2f}")
    L += ["", "**These extrapolations are inflated by margin fluctuations.** At n <= 20 a venture has only some 20-30 markets near"
          " balance, so its realized margins vary a lot, and zero budgets at nominal theta above 0.82 come from ventures"
          " whose realized margins are favourable. The realized-energy diagnostic (results/realized-energy/) shows that"
          " P(F = 0) follows each venture's realized first-moment ratio of co-partitions, not theta. Read theta_1/2(n)"
          " as a finite-size statistic, not as an estimate of the threshold; the working conjecture is theta_c about 0.818,"
          " the largest co-partition constant (results/copartition-unequal/), not proved."]
    F0 = [r for r in rows if r["F_zero"]]
    W = collections.Counter(r["witness"] for r in F0)
    L += ["", "## Witnesses of a zero budget (smallest co-partition; 'other' = no co-partition with k <= 8)", "",
          f"{len(F0)} zero-budget ventures: " + ", ".join(f"{k} {v}" for k, v in sorted(W.items())) +
          f". Co-partitions (cut = k = 2) in {sum(v for k, v in W.items() if k != 'other') / len(F0):.4f} of them. "
          f"Searches truncated at {NODE_CAP} nodes: {sum(1 for r in F0 if r.get('copart_search_truncated'))}.", "",
          "| n | F = 0 | cut | copart-3 | copart-4 | copart-5+ | other |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for n in ns:
        R = [r for r in F0 if r["n"] == n]; c = collections.Counter(r["witness"] for r in R)
        L.append(f"| {n} | {len(R)} | {c['cut']} | {c['copart-3']} | {c['copart-4']} | "
                 f"{sum(v for k, v in c.items() if k.startswith('copart') and int(k.split('-')[1]) >= 5)} | {c['other']} |")
    L += ["", "| theta band (n >= 14) | F = 0 | cut | copart-3 | copart-4 | copart-5+ | other |", "|---|---:|---:|---:|---:|---:|---:|"]
    for lo, hi in ((0.3, 0.55), (0.55, 0.85), (0.85, 1.15), (1.15, 2.1)):
        R = [r for r in F0 if lo <= r["theta"] < hi and r["n"] >= 14]; c = collections.Counter(r["witness"] for r in R)
        sh = lambda v: f"{v / len(R):.2f}"
        L.append(f"| [{lo}, {hi}) | {len(R)} | {sh(c['cut'])} | {sh(c['copart-3'])} | {sh(c['copart-4'])} | "
                 f"{sh(sum(v for k, v in c.items() if k.startswith('copart') and int(k.split('-')[1]) >= 5))} | {sh(c['other'])} |")
    sh_n = {n: (sum(1 for r in F0 if r["n"] == n and r["witness"] == "other"), sum(1 for r in F0 if r["n"] == n)) for n in ns}
    L += ["", "**Caveat: the share of non-partition witnesses rises with n.** "
          + ", ".join(f"n = {n}: {o} of {t} ({o / t:.1%})" for n, (o, t) in sh_n.items())
          + ". Co-partitions dominate at every n here, but this census cannot rule out that non-partition balanced"
          " collections become important at larger n, so it is evidence for partition (partitions suffice) at n <= 20 only."]
    L += ["", "Non-partition witnesses (vertex of the linear program):", ""]
    for r in F0:
        if r["witness"] == "other":
            L.append(f"- n {r['n']}, theta {r['theta']}, rep {r['rep']}: {len(r['lp_support'])} groups, sizes {sorted(r['lp_sizes'])}, "
                     f"weights {sorted(set(round(x, 3) for x in r['lp_weights']))}, truncated search {bool(r.get('copart_search_truncated'))}")
    L += ["", "## Mirroring cuts below theta_low = 0.59", "", "| theta | n | share with a mirroring halving | share with any mirroring cut |", "|---:|---:|---:|---:|"]
    for t in (0.3, 0.5):
        for n in ns:
            R = cells[(n, t)]
            L.append(f"| {t} | {n} | {np.mean([r['mirror_halvings'] > 0 for r in R]):.2f} | {np.mean([r['mirror_cuts'] > 0 for r in R]):.2f} |")
    text = "\n".join(L) + "\n"
    open(a.report_out, "w").write(text); print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="10,12,14,16"); ap.add_argument("--theta", default="0.3,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.4,1.6,2.0")
    ap.add_argument("--reps", type=int, default=100); ap.add_argument("--out", default="census.jsonl")
    ap.add_argument("--check", type=int, default=0); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--report", action="store_true"); ap.add_argument("--report-out", default="threshold_census_report.md")
    a = ap.parse_args()
    sys.exit(check(a) if a.check else report(a) if a.report else summary(a) if a.summary else run(a))
