"""Independent check of general-market: independent simulation of E Pi_t against the limit c* of Proposition C, in a model the author
did not use: K = 3, a Gaussian state with unequal means and scales per system (A_k = m_k + s_k G_k, G_k standard
normal, independent), members of one type, and noise that is not uniform and has unequal variances across pairs
(e_ik = sig_k X_ik with X Laplace of unit variance, or a centred exponential, skewed), so sigma_jk^2 = sig_j^2 + sig_k^2.
Also a K = 2 control and an exploration outside (S2): a one-dimensional state through a triple tie.
Master seed 7700124; cell seed = [7700124, cell, n]. Usage: python3 -I recheck_sim_pilimit.py <out.json>"""
import json, sys, time, math
import numpy as np
from scipy import integrate, stats

MASTER = 7700124

def pivotal(q):
    qN = q.sum(axis=1)
    ks = qN.argmin(axis=1)
    M = q.shape[0]
    qks = q[np.arange(M), :, ks]
    dN = qN - qN[np.arange(M), ks][:, None]
    val = (q - qks[:, :, None]) - dN[:, None, :]
    return np.maximum(val.max(axis=2), 0.0).sum(axis=1)

def tie_density(m, s, K):
    f = {}; fall = {}
    for j in range(K):
        for k in range(j + 1, K):
            pj = lambda x, j=j: stats.norm.pdf(x, m[j], s[j])
            pk = lambda x, k=k: stats.norm.pdf(x, m[k], s[k])
            def top2(x, j=j, k=k):
                r = pj(x) * pk(x)
                for l in range(K):
                    if l not in (j, k):
                        r *= stats.norm.sf(x, m[l], s[l])
                return r
            f[(j, k)] = integrate.quad(top2, -40, 40, limit=400, epsabs=1e-13, epsrel=1e-11)[0]
            fall[(j, k)] = integrate.quad(lambda x: pj(x) * pk(x), -40, 40, limit=400, epsabs=1e-13, epsrel=1e-11)[0]
    return f, fall

def noise(rng, law, shape):
    if law == 'laplace':
        return rng.laplace(0.0, 1 / math.sqrt(2), size=shape)
    if law == 'cexp':
        return rng.exponential(1.0, size=shape) - 1.0
    if law == 'normal':
        return rng.standard_normal(shape)
    raise ValueError(law)

def run_cell(cell, n, M, m, s, sig, law, chunk, state='gauss'):
    rng = np.random.default_rng([MASTER, cell, n])
    K = len(sig)
    tot = 0.0; tot2 = 0.0; done = 0
    while done < M:
        b = min(chunk, M - done)
        if state == 'gauss':
            A = m[None, :] + s[None, :] * rng.standard_normal((b, K))
        elif state == 'line':
            a = rng.standard_normal(b)
            A = a[:, None] * s[None, :]
        q = A[:, None, :] + sig[None, None, :] * noise(rng, law, (b, n, K))
        P = pivotal(q)
        tot += P.sum(); tot2 += (P * P).sum(); done += b
    mean = tot / M; var = tot2 / M - mean ** 2
    return mean, math.sqrt(var / M), var / n

res = dict(master_seed=MASTER, cells=[])
t0 = time.time()
K = 3
m = np.array([0.0, 0.3, 0.6]); s = np.array([1.0, 1.5, 0.8]); sig = np.array([0.4, 0.8, 1.2])
f, fall = tie_density(m, s, K)
sig2 = {(j, k): sig[j] ** 2 + sig[k] ** 2 for (j, k) in f}
cstar = 0.5 * sum(f[p] * sig2[p] for p in f)
call = 0.5 * sum(fall[p] * sig2[p] for p in f)
res['model'] = dict(K=K, m=m.tolist(), s=s.tolist(), sig=sig.tolist(), f_top2={str(p): f[p] for p in f},
                    f_all={str(p): fall[p] for p in f}, cstar=cstar, c_allpairs=call)
print('c* =', cstar, ' all-pairs count =', call, f, fall, flush=True)
cell = 0
plan = [(10, 1_000_000), (40, 1_000_000), (160, 1_000_000), (640, 200_000)]
for law in ['laplace', 'cexp']:
    for n, M in plan:
        mean, se, vn = run_cell(cell, n, M, m, s, sig, law, max(1, 2_000_000 // (n * K)))
        rec = dict(cell=cell, seed=[MASTER, cell, n], model='K3-gauss-state', noise=law, n=n, markets=M, mean_Pi=mean,
                   se=se, var_over_n=vn, ratio=mean / cstar, ratio_se=se / cstar, z_cstar=(mean - cstar) / se,
                   ratio_allpairs=mean / call, z_allpairs=(mean - call) / se, seconds=time.time() - t0)
        res['cells'].append(rec); print(rec, flush=True); cell += 1
m2 = np.array([0.0, 0.2]); s2 = np.array([1.0, 1.3]); sg2 = np.array([0.5, 1.0])
f2, _ = tie_density(m2, s2, 2)
c2 = 0.5 * f2[(0, 1)] * (sg2[0] ** 2 + sg2[1] ** 2)
res['k2_model'] = dict(m=m2.tolist(), s=s2.tolist(), sig=sg2.tolist(), f=f2[(0, 1)], cstar=c2)
for n, M in [(40, 1_000_000), (160, 1_000_000)]:
    mean, se, vn = run_cell(cell, n, M, m2, s2, sg2, 'laplace', max(1, 2_000_000 // (n * 2)))
    rec = dict(cell=cell, seed=[MASTER, cell, n], model='K2-gauss-state', noise='laplace', n=n, markets=M, mean_Pi=mean,
               se=se, ratio=mean / c2, ratio_se=se / c2, z_cstar=(mean - c2) / se, seconds=time.time() - t0)
    res['cells'].append(rec); print(rec, flush=True); cell += 1
sl = np.array([-1.0, 0.25, 1.0]); sgl = np.array([0.5, 0.5, 0.5])
for n, M in [(10, 1_000_000), (40, 1_000_000), (160, 1_000_000), (640, 200_000)]:
    mean, se, vn = run_cell(cell, n, M, None, sl, sgl, 'normal', max(1, 2_000_000 // (n * 3)), state='line')
    rec = dict(cell=cell, seed=[MASTER, cell, n], model='K3-line-triple-tie', noise='normal', n=n, markets=M,
               mean_Pi=mean, se=se, var_over_n=vn, seconds=time.time() - t0)
    res['cells'].append(rec); print(rec, flush=True); cell += 1
json.dump(res, open(sys.argv[1], 'w'), indent=1)
