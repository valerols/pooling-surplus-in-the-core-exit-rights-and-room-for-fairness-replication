r"""jointregime_common.py: shared functions of the study of the joint regime.

The model is that of Lemma 76 (lem:fixedn): n members of one type,
positions z_it = a_t + eps_it with standard normal shocks a_t and normal noises eps_it of variance tau, all
independent, price gap one, no storage, needs weights w, target p = V w/W, market split x*.

Objects (no computation runs at import):
  h, cbar                 the limit game h(s) and the limit isolation cost cbar(s) = s h(n)/n - h(s);
  pivot_costs             for a venture Z (n x T) and a group Q, the pivot costs f(A) = x*(N minus A) - v(N minus A)
                          = sum_t (zeta_t(A) - |Z_t(N)|)^+ of every subset A of Q, with zeta = sign(Z_t(N)) z;
  cover_min               M_Q(f) = min over fractional partitions pi of Q of sum_A pi_A f(A), by the linear program
                          max z(Q) subject to z(A) <= f(A) for every nonempty A in Q (HiGHS, dual simplex);
  formula                 the cut-and-cover expression of the note for one venture:
                          F_hat = min{1, (M_L + M_H)/(d(H) + M_L)}, with its parts;
  true_budget_small       the budget by the linear program over all 2^n groups (lib.game_small), n <= 12;
  limit_profile           F_inf, r_inf, L-bar, Pi-bar of the limit game for two weight values (cut {H, N minus H}).

Seeds: every random stream is numpy.random.default_rng([MASTER, tag, ...]) with MASTER = 20261117. Tags are listed in
each script. Truth sources: closed forms (h, the limit game), linear programs (cover_min, the budget), stored records
(verify_tightness_light_*.jsonl, regenerated from their own seeds [20261012, 14, n, theta, rep]).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULTS = REPO / "paper1a" / "results"
RECORD = RESULTS / "joint-regime"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MASTER = 20261117
SIM_SEED, SIM_TAG, SIM_SIGMA = 20261012, 14, 0.25
TAU_SIM = SIM_SIGMA ** 2


def h(s, tau):
    """h(s) = E min{Z+(S), Z-(S)} for a group of s members (Lemma 77(a) (lem:gn(a)))."""
    s = np.asarray(s, dtype=float)
    return (s * math.sqrt(1.0 + tau) - np.sqrt(s * s + s * tau)) / math.sqrt(2.0 * math.pi)


def cbar(s, n, tau):
    """Limit isolation cost per market of a group of s members: s h(n)/n - h(s)."""
    return np.asarray(s, dtype=float) * h(n, tau) / n - h(s, tau)


def limit_profile(n, k, tau, w_hi=2.0, w_lo=1.0):
    """The limit game with k heavy members: F_inf (cut {H, N minus H}, capped at one), L-bar, Pi-bar, r_inf, and
    the per-market quantities d(H), cbar(k), cbar(n-k)."""
    W = k * w_hi + (n - k) * w_lo
    hn = float(h(n, tau))
    dH = hn * k * (w_hi / W - 1.0 / n)
    cH = float(cbar(k, n, tau)) if k > 0 else 0.0
    cL = float(cbar(n - k, n, tau)) if k < n else 0.0
    Lbar = hn * (k * abs(w_hi / W - 1.0 / n) + (n - k) * abs(w_lo / W - 1.0 / n))
    Pibar = (n - 1) * hn - n * float(h(n - 1, tau))
    if 0 < k < n and dH > cL:
        F = (cH + cL) / (dH + cH)
    else:
        F = 1.0
    return dict(n=n, k=k, tau=tau, F_inf=F, L=Lbar, Pi=Pibar, r_inf=F * Lbar / (2.0 * Pibar), dH=dH, cH=cH, cL=cL)


def pivot_costs(Z, Q, budget=2.0e7):
    """f(A) for every subset A of Q (bitmask over the positions of Q, f[0] = 0), summed over the markets of Z (n x T).
    f(A) = sum_t (zeta_t(A) - |U_t|)^+, U_t = Z_t(N), zeta_it = sign(U_t) z_it. Only markets in which the positive
    parts of zeta over Q exceed |U_t| can contribute; the others are skipped."""
    Q = list(Q)
    q = len(Q)
    U = Z.sum(0)
    sg = np.where(U >= 0, 1.0, -1.0)
    zeta = Z[Q, :] * sg[None, :]
    absU = np.abs(U)
    act = np.maximum(zeta, 0.0).sum(0) > absU
    zeta = zeta[:, act]
    absU = absU[act]
    f = np.zeros(1 << q)
    if zeta.shape[1] == 0:
        return f
    chunk = max(1, int(budget // (1 << q)))
    if chunk >= 8:
        for a in range(0, zeta.shape[1], chunk):
            zc = zeta[:, a:a + chunk]
            S = np.zeros((1 << q, zc.shape[1]))
            for j in range(q):
                S[1 << j:1 << (j + 1), :] = S[:1 << j, :] + zc[j][None, :]
            S -= absU[a:a + chunk][None, :]
            np.maximum(S, 0.0, out=S)
            f += S.sum(1)
        return f
    ql = q // 2 + 1
    qh = q - ql
    f2 = f.reshape(1 << qh, 1 << ql)
    buf = np.empty_like(f2)
    for t in range(zeta.shape[1]):
        lo = subset_sums(zeta[:ql, t]) - absU[t]
        hi = subset_sums(zeta[ql:, t])
        np.add.outer(hi, lo, out=buf)
        np.maximum(buf, 0.0, out=buf)
        f2 += buf
    return f


_MEMBER = {}


def member_matrix(q):
    if q not in _MEMBER:
        m = np.arange(1 << q)
        _MEMBER[q] = ((m[:, None] >> np.arange(q)[None, :]) & 1).astype(float)
    return _MEMBER[q]


def subset_sums(z):
    """z(A) for every subset A of the positions of z (bitmask order)."""
    q = len(z)
    out = np.zeros(1 << q)
    for j in range(q):
        out[1 << j:1 << (j + 1)] = out[:1 << j] + z[j]
    return out


FULL_LP_MAX_Q = 13


def cover_min(f, q, want_weights=False, tol=1e-10):
    """M_Q(f) = max{z(Q) : z(A) <= f(A) for every nonempty A in Q} = min over fractional partitions of sum pi_A f(A).
    For q <= FULL_LP_MAX_Q one linear program with all 2^q - 1 rows. Above it, constraint generation: rows are added
    (the most violated ones, found by evaluating z(A) - f(A) on all subsets) until no row is violated by more than
    tol * max(1, max f). Returns (M, z), or (M, z, pi) with pi the weights of an optimal fractional partition
    (bitmask order, pi[0] = 0)."""
    if q == 0:
        return (0.0, np.zeros(0), np.zeros(1)) if want_weights else (0.0, np.zeros(0))
    if q == 1:
        return (float(f[1]), np.array([f[1]]), np.array([0.0, 1.0])) if want_weights else (float(f[1]), np.array([f[1]]))
    from scipy.optimize import linprog
    full = (1 << q) - 1
    if q <= FULL_LP_MAX_Q:
        rows = np.arange(1, full + 1)
    else:
        m = np.arange(1, full + 1)
        size = np.zeros(full + 1, dtype=np.int16)
        for j in range(q):
            size[1 << j:1 << (j + 1)] = size[:1 << j] + 1
        sz = size[1:]
        rows = m[(sz <= 2) | (sz >= q - 1)]
    scale = max(1.0, float(np.max(np.abs(f))))
    bits = np.arange(q)
    while True:
        A = ((rows[:, None] >> bits[None, :]) & 1).astype(float)
        res = linprog(-np.ones(q), A_ub=A, b_ub=f[rows], bounds=[(None, None)] * q, method="highs-ds")
        if res.status != 0:
            raise RuntimeError(f"cover_min: linprog status {res.status}: {res.message}")
        z = res.x
        if q <= FULL_LP_MAX_Q:
            break
        viol = subset_sums(z) - f
        viol[0] = 0.0
        worst = float(viol.max())
        if worst <= tol * scale:
            break
        take = min(3000, viol.size - 1)
        cand = np.argpartition(viol, -take)[-take:]
        cand = cand[viol[cand] > tol * scale]
        rows = np.union1d(rows, cand)
    M = float(-res.fun)
    if want_weights:
        pi = np.zeros(1 << q)
        pi[rows] = -res.ineqlin.marginals
        return M, z, pi
    return M, z


def venture_parts(Z, w):
    """V, market split x*, Pi, target p, d = p - x*, L of a venture Z (n x T)."""
    n = Z.shape[0]
    pos = np.maximum(Z, 0.0)
    neg = np.maximum(-Z, 0.0)
    s = pos.sum(0)
    d = neg.sum(0)
    V = float(np.minimum(s, d).sum())
    xs = np.where((s < d)[None, :], pos, np.where((s > d)[None, :], neg, 0.5 * (pos + neg))).sum(1)
    vdrop = np.minimum(s[None, :] - pos, d[None, :] - neg).sum(1)
    Pi = float((n - 1) * V - vdrop.sum())
    w = np.asarray(w, dtype=float)
    p = V * w / w.sum()
    dev = p - xs
    return dict(V=V, xs=xs, Pi=Pi, p=p, d=dev, L=float(np.abs(dev).sum()))


def formula(Z, w, H=None, parts=None):
    """The cut-and-cover expression for one venture. H defaults to the members of largest weight. Returns a dict with
    F_hat, F_cut (the ratio of the cut {H, N minus H} alone), M_L, M_H, c_H = f_L(L), c_L = f_H(H), d(H), and the
    deficits delta_L = c_H - M_L, delta_H = c_L - M_H (all sums over markets, not divided by T)."""
    n = Z.shape[0]
    w = np.asarray(w, dtype=float)
    if parts is None:
        parts = venture_parts(Z, w)
    if H is None:
        H = [i for i in range(n) if w[i] == w.max()]
    H = list(H)
    Lt = [i for i in range(n) if i not in set(H)]
    out = dict(k=len(H), l=len(Lt))
    if len(H) == 0 or len(Lt) == 0:
        out.update(F_hat=1.0, F_cut=1.0, M_L=0.0, M_H=0.0, c_H=0.0, c_L=0.0, dH=0.0, delta_L=0.0, delta_H=0.0)
        return out
    fL = pivot_costs(Z, Lt)
    fH = pivot_costs(Z, H)
    ML, _ = cover_min(fL, len(Lt))
    MH, _ = cover_min(fH, len(H))
    cH = float(fL[-1])
    cL = float(fH[-1])
    dH = float(parts["d"][H].sum())
    def ratio(a, b):
        return min(1.0, (a + b) / (dH + a)) if dH + a > 0 and dH > b else 1.0
    out.update(F_hat=ratio(ML, MH), F_cut=ratio(cH, cL), M_L=ML, M_H=MH, c_H=cH, c_L=cL, dH=dH,
               delta_L=cH - ML, delta_H=cL - MH)
    return out


def true_budget_small(Z, w):
    """The budget by the linear program over all 2^n groups. For n <= 12."""
    from lib import game_small as gs
    n = Z.shape[0]
    st = gs.Setup(n)
    v = gs.values_no_battery(st, Z)
    w = np.asarray(w, dtype=float)
    p = v[st.full] * w / w.sum()
    return float(gs.needs_budget(st, v, p))


def sim_draw(n, theta, rep):
    """The venture of the stored simulations with seed [20261012, 14, n, theta, rep] (verify_tightness_light.draw)."""
    rng = np.random.default_rng([SIM_SEED, SIM_TAG, n, theta, rep])
    T = int(round(theta * n ** 1.5))
    a = rng.normal(0.0, 1.0, T)
    Z = a[None, :] + rng.normal(0.0, SIM_SIGMA, (n, T))
    w = rng.choice([1.0, 2.0], n)
    return Z, w, T


def stored_records():
    """All completed lines of the three stored files, as dicts, with the name of the file."""
    out = []
    for mode in ("pilot", "core", "ext"):
        path = RESULTS / f"verify_tightness_light_{mode}.jsonl"
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("ok"):
                    rec["_file"] = mode
                    out.append(rec)
    return out


def sha256(path):
    hsh = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            hsh.update(block)
    return hsh.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def versions():
    import scipy
    out = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               platform=platform.platform(), cpu_count=os.cpu_count())
    try:
        import highspy
        out["highspy"] = getattr(highspy, "__version__", "present")
    except Exception:
        out["highspy"] = None
    return out


def git_commit():
    try:
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(REPO), "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:
        return None


def write_json(path, obj):
    def _default(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=1, default=_default)
        fh.write("\n")
