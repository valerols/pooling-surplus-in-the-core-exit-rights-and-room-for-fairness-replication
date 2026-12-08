r"""pivotfloor_sharpen.py: the sharpened pivot floor, searched in floating point and then
certified by ball arithmetic.

Theorem S of the note: for a fixed set K of k members (2 <= k <= n - 2) of needs weight two among members of weight
one, gamma in (0, 1], theta in [0, 1] and rho > 0, with probability at least 1 - (q_groups + q_rho + q_K),

    r = F L/(2 Pi) >= gamma/(1 + gamma rho),
    q_groups = sum_{j=2}^{n-1} binom(n, j) M_{j,j}(lam_j, gamma)^T    (as in Theorem 8; exact moment at j = 2, Lemma S4),
    q_rho    = the T-th power of the two-sided moment of rho g(K) - pi(K') - (1 - theta) pi(K)   (Lemma S3),
    q_K      = k Mmem(lam_K; 1 - 2/W, -2/W, theta gamma)^T  if theta > 0, and 0 if theta = 0.

No condition is put on the members outside K. Theorem R: with needs weights drawn independently of the positions and
uniformly from {1, 2}, and k the realised number of weight-two members, r >= f(k) for k in a set KK with probability
at least 1 - [Pr(k not in KK) + q_groups + sum_{k in KK} Pr(k) (q_rho(k) + q_K(k))].

Two tables, each searched in floating point (pivotfloor_fast.py; nothing of the search is trusted) and then certified
(pivotfloor_certify.py: Arb, rigorous integration, explicit tails):

  fixed   k = floor(n/2), level 0.05, for n = 10, 15, 20, 25, 30, 40, T = 2000, 4000, 8760, tau = 1/16 and 1.
          Budget: groups 0.044, rho 0.005, members of K 0.001. gamma is the largest multiple of 0.001 whose
          floating-point q_groups is at most 0.98 x 0.044, with the Chernoff parameter of each size minimised;
          theta the largest of 1, 0.75, 0.5, 0.25, 0 with floating-point q_K at most 0.98 x 0.001; rho the smallest
          multiple of 0.0001 with floating-point q_rho at most 0.98 x 0.005.
  random  weights uniform on {1, 2}, level 0.05, T = 8760 (or the T given), the same n and tau. KK = {k0, ..., n - k0}
          with k0 >= 2 the largest value for which Pr(k not in KK) <= 0.022. With rest = 0.05 - Pr(k not in KK):
          groups 0.5 rest, and each k in KK gets the conditional budget c_k = min{0.25, 0.5 rest/(|KK| Pr(k))} for
          q_rho(k) + q_K(k): theta the largest of the grid with q_K <= 0.98 c_k/2 (theta = 0 costs nothing), rho the
          smallest multiple of 0.0001 with q_rho <= 0.98 (c_k - q_K budget used).

These rules were fixed before the runs (a working note). They are not optimal, and the
note says so. A cell is certified when the upper end of the enclosure of its total is at most 0.05.

Usage:  python pivotfloor_sharpen.py fixed  [--cells n:T:tau ...] [--procs P]
        python pivotfloor_sharpen.py random [--cells n:T:tau ...] [--procs P]
Records: results/tightness-pivot-sharpened/fixed.jsonl, random.jsonl (resumable: finished cells are skipped), with
runmeta sidecars, and fixed_summary.txt, random_summary.txt. No random numbers are drawn.
"""
from __future__ import annotations

import json
import math
import sys
import time
from fractions import Fraction
from math import comb
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import pivotfloor_certify as C                      # noqa: E402
import pivotfloor_fast as Ff                        # noqa: E402
from flint import arb, ctx                    # noqa: E402

VERSION = 1
REC = HERE.parents[1] / "results" / "tightness-pivot-sharpened"
NS = (10, 15, 20, 25, 30, 40)
TS = (2000, 4000, 8760)
TAUS = (Fraction(1, 16), Fraction(1))
DELTA = Fraction(5, 100)
SAFETY = 0.98
THETAS = (Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(1, 4), Fraction(0))
FIXED_BUDGET = dict(groups=0.044, rho=0.005, members=0.001)
EXCLUDE = 0.022
COND_CAP = 0.25


def groups_float(n, T, tau, gam):
    q, lams = 0.0, {}
    for j in range(2, n):
        v, lam = Ff.min_lam(lambda L: Ff.logM_group_1d(n, tau, j, L, gam), tau)
        lams[j] = lam
        q += comb(n, j) * math.exp(min(T * v, 50.0))
    return q, lams


def gamma_search(n, T, tau, budget):
    """The largest multiple of 0.001 in (0, 1] whose floating-point q_groups is at most SAFETY x budget."""
    lo, hi = 0, 1001
    best = None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        q, lams = groups_float(n, T, tau, mid / 1000)
        if q <= SAFETY * budget:
            lo, best = mid, (q, lams)
        else:
            hi = mid
    return (Fraction(lo, 1000), best[1], best[0]) if lo > 0 else (Fraction(0), {}, 0.0)


def member_float(n, T, tau, k, gam, th):
    W = n + k
    v, lam = Ff.min_lam(lambda L: Ff.logM_member_1d(n, tau, L, 1 - 2 / W, -2 / W, float(th * gam)), tau)
    return k * math.exp(min(T * v, 50.0)), lam


def two_float(n, T, tau, k, th, rho, m=1):
    W = n + k
    aK = 2 * k / W
    v, lam = Ff.min_lam(lambda L: Ff.logM_two(n, tau, k, L, rho * (1 - aK), -rho * aK, 1.0, bK=float(1 - th), m=m), tau,
                        xatol=5e-3)
    return T * v, lam


def rho_search(n, T, tau, k, th, budget):
    """The smallest multiple of 0.0001 whose floating-point q_rho is at most SAFETY x budget (None if above 50)."""
    target = math.log(SAFETY * budget)
    ok = lambda i: two_float(n, T, tau, k, th, i / 10000)[0] <= target
    hi = 1000
    while not ok(hi):
        hi *= 2
        if hi > 500000:
            return None, None
    lo = hi // 2 if hi > 1000 else 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return Fraction(hi, 10000), two_float(n, T, tau, k, th, hi / 10000)[1]


def certify_groups(n, T, tau, gam, lams):
    q = arb(0)
    out = {}
    for j, lam in lams.items():
        M, _ = C.M_group(n, tau, j, Fraction(lam), gam, exact2=True)
        term = comb(n, j) * (T * M.log()).exp()
        q += term
        out[str(j)] = dict(lam=lam, M_minus_1=[C.lo(M - 1), C.up(M - 1)], term_upper=C.up(term))
    return q, out


def certify_k(n, T, tau, k, gam, th, rho, lam_rho, lam_K):
    W = n + k
    aK = Fraction(2 * k, W)
    Mt, _ = C.M_two(n, tau, k, Fraction(lam_rho), rho * (1 - aK), -rho * aK, Fraction(1), bK=1 - th, m=1)
    q_rho = (T * Mt.log()).exp()
    d = dict(k=k, theta=str(th), rho=str(rho), lam_rho=lam_rho, two_M_minus_1=[C.lo(Mt - 1), C.up(Mt - 1)],
             q_rho_upper=C.up(q_rho), floor=str(gam / (1 + gam * rho)), floor_float=float(gam / (1 + gam * rho)))
    q_K = arb(0)
    if th > 0:
        MK, _ = C.M_member(n, tau, Fraction(lam_K), 1 - Fraction(2, W), -Fraction(2, W), th * gam)
        q_K = k * (T * MK.log()).exp()
        d.update(lam_K=lam_K, member_M_minus_1=[C.lo(MK - 1), C.up(MK - 1)])
    d["q_K_upper"] = C.up(q_K)
    return q_rho, q_K, d


def choose_k(n, T, tauf, k, gam, budget_K, budget_total):
    """theta, rho and the Chernoff parameters for one k: theta the largest of the grid with q_K within budget_K,
    then rho with q_rho within what is left of budget_total."""
    for th in THETAS:
        if th == 0:
            qK, lamK = 0.0, None
            break
        qK, lamK = member_float(n, T, tauf, k, gam, th)
        if qK <= SAFETY * budget_K:
            break
    rho, lam_rho = rho_search(n, T, tauf, k, th, budget_total - (budget_K if th > 0 else 0.0))
    return th, rho, lam_rho, lamK


def cell_fixed(args):
    n, T, tau = args
    ctx.prec = C.PREC
    t0 = time.time()
    tauf, k = float(tau), n // 2
    out = dict(n=n, T=T, tau=str(tau), k=k, budget=FIXED_BUDGET)
    gam, lams, qf = gamma_search(n, T, tauf, FIXED_BUDGET["groups"])
    out.update(gamma=str(gam), gamma_float=float(gam), q_groups_float=qf)
    if gam == 0:
        out.update(floor=None, certified=False, note="no gamma on the grid meets the groups' budget",
                   seconds=round(time.time() - t0, 1))
        return out
    th, rho, lam_rho, lamK = choose_k(n, T, tauf, k, gam, FIXED_BUDGET["members"],
                                      FIXED_BUDGET["rho"] + FIXED_BUDGET["members"])
    if rho is None:
        out.update(floor=None, certified=False, note="no rho below 50 meets its budget", seconds=round(time.time() - t0, 1))
        return out
    qg, groups = certify_groups(n, T, tau, gam, lams)
    q_rho, q_K, d = certify_k(n, T, tau, k, gam, th, rho, lam_rho, lamK)
    total = qg + q_rho + q_K
    out.update(d, groups=groups, q_groups_upper=C.up(qg), total_upper=C.up(total),
               certified=bool((total <= C.A(DELTA)) is True), seconds=round(time.time() - t0, 1))
    return out


def binom_pmf(n, k):
    return Fraction(comb(n, k), 2 ** n)


def central_set(n):
    k0 = 2
    while 2 * (k0 + 1) <= n and 2 * sum(binom_pmf(n, i) for i in range(k0 + 1)) <= Fraction(EXCLUDE).limit_denominator(10 ** 6):
        k0 += 1
    return list(range(k0, n - k0 + 1))


def cell_random(args):
    n, T, tau = args
    ctx.prec = C.PREC
    t0 = time.time()
    tauf = float(tau)
    KK = central_set(n)
    p_out = 1 - sum(binom_pmf(n, k) for k in KK)
    rest = float(DELTA - p_out)
    out = dict(n=n, T=T, tau=str(tau), KK=[KK[0], KK[-1]], p_out=str(p_out), p_out_float=float(p_out),
               budget=dict(groups=0.5 * rest, mixture=0.5 * rest, cap=COND_CAP))
    gam, lams, qf = gamma_search(n, T, tauf, 0.5 * rest)
    out.update(gamma=str(gam), gamma_float=float(gam), q_groups_float=qf)
    if gam == 0:
        out.update(certified=False, note="no gamma on the grid meets the groups' budget", seconds=round(time.time() - t0, 1))
        return out
    qg, groups = certify_groups(n, T, tau, gam, lams)
    total = C.A(p_out) + qg
    per_k, floors, ok = [], [], True
    for k in KK:
        ck = min(COND_CAP, 0.5 * rest / (len(KK) * float(binom_pmf(n, k))))
        th, rho, lam_rho, lamK = choose_k(n, T, tauf, k, gam, ck / 2, ck)
        if rho is None:
            per_k.append(dict(k=k, floor=None, note="no rho below 50 meets its budget", cond_budget=ck))
            ok = False
            total += C.A(binom_pmf(n, k))
            continue
        q_rho, q_K, d = certify_k(n, T, tau, k, gam, th, rho, lam_rho, lamK)
        d.update(cond_budget=ck, pmf=str(binom_pmf(n, k)))
        per_k.append(d)
        floors.append(Fraction(d["floor"]))
        total += C.A(binom_pmf(n, k)) * (q_rho + q_K)
    out.update(groups=groups, q_groups_upper=C.up(qg), per_k=per_k, total_upper=C.up(total),
               uniform_floor=str(min(floors)) if floors and ok else None,
               uniform_floor_float=float(min(floors)) if floors and ok else None,
               certified=bool(ok and (total <= C.A(DELTA)) is True), seconds=round(time.time() - t0, 1))
    return out


def trunc(x, d=4):
    return math.floor(float(x) * 10 ** d) / 10 ** d


def summary(mode, rows, path):
    L = []
    if mode == "fixed":
        L += ["Sharpened pivot floor (Theorem S), k = floor(n/2), level 0.05: tau, n, T, gamma, theta, rho, the floor",
              "gamma/(1 + gamma rho) truncated to four decimals, the certified upper bound of the failure probability",
              "(rounded up), certified.", ""]
        for r in rows:
            if r.get("floor") is None:
                L.append(f"{r['tau']:>5} {r['n']:>3} {r['T']:>5}  none ({r.get('note')})")
                continue
            L.append(f"{r['tau']:>5} {r['n']:>3} {r['T']:>5}  gamma {r['gamma_float']:.3f}  theta {r['theta']:>4}  "
                     f"rho {float(Fraction(r['rho'])):.4f}  floor {trunc(Fraction(r['floor'])):.4f}  total <= "
                     f"{math.ceil(float(r['total_upper']) * 1e6) / 1e6:.6f}  certified {r['certified']}")
    else:
        L += ["Pivot floor with needs weights uniform on {1, 2} (Theorem R), level 0.05: per cell the set KK, gamma, the",
              "certified upper bound of the total failure probability, the uniform floor over KK, then per k: theta, rho,",
              "floor (truncated), certified bounds of q_rho and q_K.", ""]
        for r in rows:
            if "per_k" not in r:
                L.append(f"{r['tau']:>5} {r['n']:>3} {r['T']:>5}  none ({r.get('note')})")
                continue
            uf = r["uniform_floor"]
            L.append(f"{r['tau']:>5} {r['n']:>3} {r['T']:>5}  KK {r['KK'][0]}..{r['KK'][1]} (Pr out {r['p_out_float']:.5f})  "
                     f"gamma {r['gamma_float']:.3f}  total <= {math.ceil(float(r['total_upper']) * 1e6) / 1e6:.6f}  "
                     f"uniform floor {trunc(Fraction(uf)) if uf else 'none'}  certified {r['certified']}")
            for d in r["per_k"]:
                if d.get("floor") is None:
                    L.append(f"        k {d['k']:>2}  none")
                else:
                    L.append(f"        k {d['k']:>2}  theta {d['theta']:>4}  rho {float(Fraction(d['rho'])):.4f}  floor "
                             f"{trunc(Fraction(d['floor'])):.4f}  q_rho <= {float(d['q_rho_upper']):.2e}  q_K <= "
                             f"{float(d['q_K_upper']):.2e}  (conditional budget {d['cond_budget']:.4f})")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


def main(argv):
    import runmeta
    mode = argv[1]
    assert mode in ("fixed", "random")
    procs = int(argv[argv.index("--procs") + 1]) if "--procs" in argv else 3
    if "--cells" in argv:
        cells = []
        for a in argv[argv.index("--cells") + 1:]:
            if a.startswith("--"):
                break
            n, T, tau = a.split(":")
            cells.append((int(n), int(T), Fraction(tau)))
    elif mode == "fixed":
        cells = [(n, T, tau) for tau in TAUS for n in NS for T in TS]
    else:
        cells = [(n, 8760, tau) for tau in TAUS for n in NS]
    REC.mkdir(parents=True, exist_ok=True)
    path = REC / f"{mode}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["n"], r["T"], r["tau"])] = r
    todo = [c for c in cells if (c[0], c[1], str(c[2])) not in done]
    meta = runmeta.start(__file__, VERSION, master_seed=None, seeds="no random numbers are drawn",
                         repetitions=dict(cells_requested=len(cells), cells_already_in_record=len(cells) - len(todo),
                                          cells_planned=len(todo)),
                         settings=dict(mode=mode, level=str(DELTA), safety=SAFETY, thetas=[str(t) for t in THETAS],
                                       fixed_budget=FIXED_BUDGET, exclude=EXCLUDE, cond_cap=COND_CAP,
                                       precision_bits=C.PREC, processes=procs))
    fn = cell_fixed if mode == "fixed" else cell_random
    n_done = 0
    with runmeta.Heartbeat(len(todo)) as hb, Pool(procs) as pool, open(path, "a", encoding="utf-8", newline="\n") as fh:
        for res in pool.imap_unordered(fn, todo):
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            done[(res["n"], res["T"], res["tau"])] = res
            n_done += 1
            hb.tick()
            print(f"{mode} n={res['n']} T={res['T']} tau={res['tau']}: gamma={res.get('gamma_float')} "
                  f"floor={res.get('floor_float', res.get('uniform_floor_float'))} total<={str(res.get('total_upper'))[:9]} "
                  f"certified={res.get('certified')} [{res['seconds']} s]", flush=True)
    rows = sorted(done.values(), key=lambda r: (Fraction(r["tau"]), r["n"], r["T"]))
    summary(mode, rows, REC / f"{mode}_summary.txt")
    meta = runmeta.finish(meta, completed=n_done, failed=len(todo) - n_done,
                          certified_in_record=sum(bool(r.get("certified")) for r in rows), cells_in_record=len(rows))
    side = Path(str(path) + ".run.json")
    sessions = json.loads(side.read_text())["sessions"] if side.exists() else []
    sessions.append(meta)
    side.write_text(json.dumps(dict(sessions=sessions), indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv)
