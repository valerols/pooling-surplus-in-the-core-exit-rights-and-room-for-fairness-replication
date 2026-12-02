r"""second_moment_probe.py: a floating-point probe of the shape of the second-moment ratio for co-partitions into k equal
parts (feasibility note a working note, step 4). Numerical evidence only, not a proof.

Model of Proposition 22 (prop:threeway), extended from three to k equal parts: standard normal shocks and noise, zero
types, s0 = 1/sqrt(2 pi). For a partition into k equal parts the normalized part sums G in R^k are standard normal, and
all k complements have zero slack in a market with margin y iff M(G) = max_a (G_a - mean G) <= c, c = (k-1) y/sqrt k.
p_k(y) = P(M(G) <= c) is exact (kway_independent.ln_p). For two partitions with overlap mu (k x k, row and column sums
1/k) the part sums have Cov(G, G') = P = k mu, and
    p2(y; mu) = P(M(G) <= c, M(G') <= c),   psi = ln(p2 / p_k^2),   J(mu) = 2 int_0^inf psi(y) dy,
    I(mu) = sum mu ln(k^2 mu),   ratio(mu) = I(mu) / (s0 J(mu)).
At a relabelling the ratio equals the first-moment constant theta_k = ln k/(s0 J_k) (0.8234 at k = 6, 0.8239 at k = 7).
A plain second moment over k-part partitions proves the lower end theta_k only if inf over mu != U of the ratio is
theta_k, reached at the relabellings. A value below theta_k anywhere means the plain second moment cannot reach it.

Estimators of p2 (each with its standard error; per y the one with the smaller relative error is used):
  * generic overlaps (all singular values of K = Q^T P Q below 1):
      uniform: p2 = c^{2(k-1)} volphi_k^2 det(I - K^T K)^{-1/2} E[exp(-c^2 q(U, U')/2)], U, U' uniform on the simplex
               {x in the plane: x_a <= 1}, q the quadratic form of the inverse joint covariance (exact representation);
      gauss:   p2 = fraction of N joint normal draws with max(M, M') <= c (sorted once for all y).
  * faces (the partitions share s parts exactly; K has s singular values 1), two families with an exact inner step:
      F1 share s parts, the other k - s parts independent: given G, the event for G' is
         max over the rest of the projected fresh normal <= c - mean(G_rest), probability exp(ln_p(k - s, .)) (exact);
      F2 share k - 2 parts, the other two parts correlated with rho in [0, 1) (the edge from a relabelling toward the
         relabelling that swaps those two parts): inner probability Phi((L - rho d)/tau) - Phi((-L - rho d)/tau).
    The outer expectation over G in cT is taken by uniform sampling on cT with weight exp(-|x|^2/2) (small c) or by
    rejection from the normal (large c).
Families: random overlaps (Dirichlet mixtures of 3 to 20 random relabellings, and Sinkhorn-scaled random matrices);
the path mu_t = (1 - t) P/k + t U from a relabelling toward the uniform overlap; the faces F1 and F2.
Overlaps with a singular value above 0.95 that are not faces are outside both generic estimators and are counted, not
evaluated (near a relabelling the edges F2 cover the direction that matters).
Validation at k = 3 against results/three_way.json (check_three_way.py, the face of shared parts and the path).
Seeds: numpy default_rng([20261113, k, family, index]). Deterministic given the seeds.
Run: python checks/second_moment_probe.py K [processes]      (from paper1a/code; K = 3, 6 or 7)
Out: ../results/second_moment_probe_kK.json
"""
import json, math, sys, time, itertools
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy import special
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kway_independent as KI

ROOT = HERE.parents[1]
S0 = 1 / math.sqrt(2 * math.pi)
Y = np.concatenate([np.geomspace(1e-6, 0.02, 40), np.linspace(0.02, 1.5, 149)[1:], np.linspace(1.5, 9, 121)[1:]])
N_UNI = 200_000
N_GAUSS = 1_000_000
N_FACE = 200_000
SEED = 20261113


def plane_basis(k):
    A = np.eye(k)[:, :k - 1] - 1 / k
    return np.linalg.qr(A)[0]


def vertices(k):
    return np.ones((k, k)) - k * np.eye(k)


class Setup:
    def __init__(self, k):
        self.k = k; self.ck = (k - 1) / math.sqrt(k); self.c = self.ck * Y
        self.lnpk = np.array([KI.ln_p(k, float(c)) for c in self.c])
        self.Q = plane_basis(k); self.V = vertices(k)
        th = json.load(open(ROOT / "results" / "kway_independent.json"))["theta"][str(k)]
        self.theta_k = th["theta_k"]; self.J1 = th["J_k"]
        self.lnF = {}

    def lnF_spline(self, m):
        """Ln P(max(V - mean V) <= t) for V standard normal in R^m, as a cubic spline in ln t (exact nodes)."""
        if m not in self.lnF:
            t = np.geomspace(1e-9, 14, 500)
            v = np.array([KI.ln_p(m, float(x)) for x in t])
            self.lnF[m] = (CubicSpline(np.log(t), v), m)
        return self.lnF[m]


def F_of(setup, m, t):
    sp, _ = setup.lnF_spline(m)
    out = np.zeros_like(t)
    pos = t > 0
    tt = np.clip(t[pos], 1e-9, 14)
    out[pos] = np.exp(sp(np.log(tt)))
    return out


def uniform_simplex(rng, k, n):
    w = rng.dirichlet(np.ones(k), n)
    return w @ vertices(k)


def I_of(mu, k):
    m = mu[mu > 1e-15]
    return float(np.sum(m * np.log(k * k * m)))


def integrate_J(psi, s_unit):
    """J = 2 int_0^inf psi dy on the grid Y; below Y[0] psi = a - s ln y (s = number of shared directions)."""
    head = Y[0] * (psi[0] + s_unit)
    return 2 * (np.trapezoid(psi, Y) + head)


def generic_psi(setup, mu, rng):
    k = setup.k; Q = setup.Q; P = k * mu
    K = Q.T @ P @ Q
    sv = np.linalg.svd(K, compute_uv=False)
    U = uniform_simplex(rng, k, N_UNI) @ Q; U2 = uniform_simplex(rng, k, N_UNI) @ Q
    A = np.linalg.inv(np.eye(k - 1) - K @ K.T); D = np.linalg.inv(np.eye(k - 1) - K.T @ K); B = -A @ K
    q = np.einsum("ni,ij,nj->n", U, A, U) + np.einsum("ni,ij,nj->n", U2, D, U2) + 2 * np.einsum("ni,ij,nj->n", U, B, U2)
    lndet = float(np.sum(np.log(1 - sv ** 2)))
    lnp_u = np.empty(len(Y)); se_u = np.empty(len(Y))
    for i, c in enumerate(setup.c):
        e = -0.5 * c * c * q; mx = e.max(); w = np.exp(e - mx); m = w.mean()
        lnp_u[i] = 2 * (k - 1) * math.log(c) + 2 * KI.lnvolphi(k) - 0.5 * lndet + mx + math.log(m)
        se_u[i] = w.std() / (m * math.sqrt(len(w)))
    G = rng.standard_normal((N_GAUSS, k))
    S = np.eye(k) - P.T @ P; ev, evec = np.linalg.eigh(S); L = evec * np.sqrt(np.clip(ev, 0, None))
    G2 = G @ P + rng.standard_normal((N_GAUSS, k)) @ L.T
    M = np.maximum((G - G.mean(1, keepdims=True)).max(1), (G2 - G2.mean(1, keepdims=True)).max(1))
    M.sort(); cnt = np.searchsorted(M, setup.c, side="right"); p = cnt / N_GAUSS
    with np.errstate(divide="ignore", invalid="ignore"):
        lnp_g = np.log(p); se_g = np.sqrt((1 - p) / (N_GAUSS * p))
    se_g[cnt == 0] = np.inf
    use_u = se_u <= se_g
    lnp2 = np.where(use_u, lnp_u, lnp_g); se = np.where(use_u, se_u, se_g)
    return lnp2 - 2 * setup.lnpk, se, sv, dict(switch_y=float(Y[np.argmin(use_u)]) if (~use_u).any() else None)


def face_psi(setup, inner, rng):
    """Psi = ln E[inner(x) | x in cT] - ln p_k(c), inner a function of plane vectors x (n, k) and c."""
    k = setup.k
    U = uniform_simplex(rng, k, N_FACE); r2 = (U * U).sum(1)
    G = rng.standard_normal((N_FACE * 4, k)); X = G - G.mean(1, keepdims=True); MX = X.max(1)
    out = np.empty(len(Y)); se = np.empty(len(Y))
    for i, c in enumerate(setup.c):
        e = -0.5 * c * c * r2; w = np.exp(e - e.max()); f = inner(c * U, c)
        num = np.sum(w * f); den = np.sum(w)
        if num <= 0:
            Eu, su = 0.0, np.inf
        else:
            Eu = num / den
            wn = w / den; su = math.sqrt(np.sum(wn * wn * (f - Eu) ** 2)) / Eu
        sel = MX <= c; n_in = int(sel.sum())
        if n_in >= 50:
            fg = inner(X[sel], c); Eg = fg.mean(); sg = fg.std() / (math.sqrt(n_in) * Eg) if Eg > 0 else np.inf
        else:
            Eg, sg = 0.0, np.inf
        if su <= sg:
            out[i], se[i] = math.log(Eu) if Eu > 0 else -np.inf, su
        else:
            out[i], se[i] = math.log(Eg), sg
    return out - setup.lnpk, se


def inner_F1(setup, s):
    m = setup.k - s
    def f(x, c):
        t = c - x[:, s:].mean(1)
        return F_of(setup, m, t)
    return f


def inner_F2(setup, rho):
    k = setup.k; tau = math.sqrt(1 - rho * rho)
    def f(x, c):
        a, b = x[:, k - 2], x[:, k - 1]
        d = (a - b) / math.sqrt(2); L = math.sqrt(2) * (c - (a + b) / 2)
        return np.clip(special.ndtr((L - rho * d) / tau) - special.ndtr((-L - rho * d) / tau), 0, 1)
    return f


def face_mu_F1(k, s):
    mu = np.zeros((k, k))
    for a in range(s):
        mu[a, a] = 1 / k
    mu[s:, s:] = 1 / (k * (k - s))
    return mu


def face_mu_F2(k, rho):
    mu = np.zeros((k, k))
    for a in range(k - 2):
        mu[a, a] = 1 / k
    mu[k - 2:, k - 2:] = np.array([[1 + rho, 1 - rho], [1 - rho, 1 + rho]]) / (2 * k)
    return mu


SETUP = None


def init(k):
    global SETUP
    SETUP = Setup(k)
    for m in range(2, k):
        SETUP.lnF_spline(m)


def task(arg):
    fam, idx, payload = arg
    k = SETUP.k; rng = np.random.default_rng([SEED, k, {"random": 0, "path": 1, "F1": 2, "F2": 3}[fam], idx])
    t0 = time.time()
    if fam in ("random", "path"):
        mu = np.array(payload["mu"])
        Q = SETUP.Q; sv = np.linalg.svd(Q.T @ (k * mu) @ Q, compute_uv=False)
        if sv[0] > 0.9501:
            return dict(family=fam, index=idx, skipped=True, sv_max=float(sv[0]), **{a: b for a, b in payload.items() if a != "mu"})
        psi, se, sv, info = generic_psi(SETUP, mu, rng); s_unit = 0
    elif fam == "F1":
        mu = face_mu_F1(k, payload["s"]); psi, se = face_psi(SETUP, inner_F1(SETUP, payload["s"]), rng); s_unit = payload["s"]; info = {}
        sv = np.linalg.svd(SETUP.Q.T @ (k * mu) @ SETUP.Q, compute_uv=False)
    else:
        mu = face_mu_F2(k, payload["rho"]); psi, se = face_psi(SETUP, inner_F2(SETUP, payload["rho"]), rng); s_unit = k - 2; info = {}
        sv = np.linalg.svd(SETUP.Q.T @ (k * mu) @ SETUP.Q, compute_uv=False)
    J = integrate_J(psi, s_unit); I = I_of(mu, k)
    se_c = np.where(np.isfinite(se), se, 1.0)
    J_err = 2 * np.trapezoid(se_c, Y)
    ratio = I / (S0 * J) if J > 0 else None
    return dict(family=fam, index=idx, skipped=False, I=I, J=float(J), J_err=float(J_err), ratio=ratio,
                ratio_rel_err=float(J_err / J) if J > 0 else None, rel_to_theta=(ratio / SETUP.theta_k) if ratio else None,
                sv=[float(x) for x in sv], max_rel_se=float(np.max(se_c)), seconds=round(time.time() - t0, 2),
                **info, **{a: b for a, b in payload.items() if a != "mu"},
                mu=np.round(mu, 6).tolist())


def random_overlaps(k, n):
    rng = np.random.default_rng([SEED, k, 9])
    out = []
    perms = None
    for i in range(n):
        kind = i % 4
        if kind < 3:
            m = (3, 6, 20)[kind]; alpha = (0.3, 1.0, 3.0)[(i // 4) % 3]
            idx = [rng.permutation(k) for _ in range(m)]
            w = rng.dirichlet(np.full(m, alpha))
            P = sum(wi * np.eye(k)[p] for wi, p in zip(w, idx))
            desc = dict(kind="mixture", n_relabellings=m, alpha=alpha)
        else:
            A = rng.exponential(size=(k, k)) ** rng.choice([1.0, 3.0, 6.0])
            for _ in range(500):
                A = A / A.sum(1, keepdims=True); A = A / A.sum(0, keepdims=True)
            P = A; desc = dict(kind="sinkhorn")
        out.append(dict(mu=(P / k).tolist(), **desc))
    return out


def main():
    k = int(sys.argv[1]); nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    n_rand = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    t0 = time.time()
    tasks = []
    for i, d in enumerate(random_overlaps(k, n_rand)):
        tasks.append(("random", i, d))
    for i, t in enumerate(np.round(np.linspace(0.05, 0.95, 19), 3)):
        mu = (1 - t) * np.eye(k) / k + t / (k * k)
        tasks.append(("path", i, dict(mu=mu.tolist(), t=float(t))))
    for s in range(1, k - 1):
        tasks.append(("F1", s, dict(s=s)))
    for i, rho in enumerate((0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9999)):
        tasks.append(("F2", i, dict(rho=rho)))
    with Pool(nproc, initializer=init, initargs=(k,)) as pool:
        res = pool.map(task, tasks, chunksize=1)
    setup = Setup(k)
    summary = {}
    for fam in ("random", "path", "F1", "F2"):
        ok = [r for r in res if r["family"] == fam and not r["skipped"] and r["ratio"] is not None]
        sk = [r for r in res if r["family"] == fam and r["skipped"]]
        if ok:
            best = min(ok, key=lambda r: r["ratio"])
            summary[fam] = dict(evaluated=len(ok), skipped_singular_value_above_095=len(sk), smallest_ratio=best["ratio"],
                                smallest_rel_to_theta=best["rel_to_theta"], its_rel_err=best["ratio_rel_err"],
                                where={a: best[a] for a in best if a in ("index", "t", "s", "rho", "kind", "n_relabellings", "alpha")},
                                where_sv=best["sv"], below_theta=[r["index"] for r in ok if r["ratio"] < setup.theta_k])
        else:
            summary[fam] = dict(evaluated=0, skipped_singular_value_above_095=len(sk))
    out = dict(k=k, theta_k=setup.theta_k, J_k=setup.J1, n_uniform=N_UNI, n_gauss=N_GAUSS, n_face=N_FACE,
               y_grid=[float(Y[0]), float(Y[-1]), len(Y)], seed=SEED, summary=summary, results=res,
               seconds=round(time.time() - t0, 1), processes=nproc)
    if k == 3:
        tw = json.load(open(ROOT / "results" / "three_way.json"))
        out["validation_k3"] = dict(face_check_three_way=tw["face"], path_check_three_way=tw["path"])
    with open(ROOT / "results" / f"second_moment_probe_k{k}.json", "w", newline="\n") as fh:
        json.dump(out, fh, indent=1); fh.write("\n")
    print(json.dumps(dict(k=k, theta_k=setup.theta_k, summary=summary, seconds=out["seconds"]), indent=1))


if __name__ == "__main__":
    main()
