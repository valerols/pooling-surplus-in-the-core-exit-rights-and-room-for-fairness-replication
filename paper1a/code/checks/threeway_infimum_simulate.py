import sys, math, time, numpy as np, json
sys.path.insert(0, 'checks')
import threeway_infimum_lib as FL, threeway_cert_lib as CL, certify_threeway_infimum as M
from scipy import special
E = np.array(M.EDGES); t0 = time.time()
tab = FL.add_moments(FL.tables(E, nth=61, n=120))
M3 = np.array([FL.moments(k)[2] for k in E]); M4 = np.array([FL.moments(k)[3] for k in E]); M5 = np.array([FL.moments(k)[4] for k in E])
G = []
for k in E:
    v = np.array([FL.angle_stats(k, th, 120)[:3] for th in np.linspace(0, math.pi / 6, 33)])
    G.append((v[:, 0].max(), v[:, 1].max(), v[:, 2].max(), v.sum(1).min()))
G = np.array(G); print('tables', time.time() - t0, flush=True)
cells = []
for i in range(len(E) - 1):
    kl, kr = E[i], E[i + 1]; h = kr - kl
    ang = kr > M.ANG_LO and kl < M.ANG_HI
    Lk = [float(x.upper()) for x in CL.lipschitz_kappa(kl, kr)]
    mL = {nm: CL.moment_lipschitz(kl, kr, nm) * h / 2 for nm in ('alpha', 'M3', 'M4', 'M5')}
    al = (min(tab['alpha'][i], tab['alpha'][i + 1]) - mL['alpha'], max(tab['alpha'][i], tab['alpha'][i + 1]) + mL['alpha'])
    d = dict(w=h, kr=kr, p3l=tab['p3'][i], p3u=tab['p3'][i + 1], al=al)
    for nm, arr in (('M3', M3), ('M4', M4), ('M5', M5)):
        d[nm] = (min(arr[i], arr[i + 1]) - mL[nm], max(arr[i], arr[i + 1]) + mL[nm])
    if ang:
        d['G0'] = max(G[i, 0], G[i + 1, 0]) + Lk[0] * h / 2 + 4e-5
        d['G1'] = max(G[i, 1], G[i + 1, 1]) + Lk[1] * h / 2 + 1e-4
        d['G2'] = max(G[i, 2], G[i + 1, 2]) + Lk[2] * h / 2 + 1e-4
        d['Gi'] = min(G[i, 3], G[i + 1, 3]) - sum(Lk) * h / 2 - 1e-4
    d['ang'] = ang
    cells.append(d)
sq = lambda iv: (0.0 if iv[0] <= 0 <= iv[1] else min(iv[0] ** 2, iv[1] ** 2), max(iv[0] ** 2, iv[1] ** 2))
def jbar(g1, g2):
    lam2 = (g1 * g1 + g2 * g2) / 2; a = (g1 + g2) / 2; b = (g1 - g2) / 2
    lam3 = a ** 3 + b ** 3; lam4 = a ** 4 + 4 * a * a * b * b + b ** 4; lam5 = a ** 3 * (a * a + 4 * b * b) + b ** 3 * (4 * a * a + b * b)
    tot = 0.0
    for c in cells:
        a2l, a2u = sq(c['al']); p3l, p3u = c['p3l'], c['p3u']
        rhou = p3u - p3l * p3l - a2l
        ms = [sq(c[nm]) for nm in ('M3', 'M4', 'M5')]
        m3, m4, m5 = ms[0][1] / 24, ms[1][1] / 64, ms[2][1] / 384
        rest = max(0, rhou - ms[0][0] / 24 - ms[1][0] / 64 - ms[2][0] / 384)
        sT2 = min(1 + max(c['al'][0] / p3u, c['al'][1] / p3u, c['al'][0] / p3l, c['al'][1] / p3l), 4 * c['kr'] ** 2)
        cands = [-math.log(p3l) + (math.log(special.erf(math.sqrt(3) * c['kr'] / math.sqrt(1 - g2 * g2))) if g2 < 1 else 0)]
        if g1 < 1:
            M2 = g1 * g1 / (1 - g1 * g1) ** 2 + g2 * g2 / (1 - g2 * g2) ** 2; Mop = g1 / (1 - g1 * g1)
            cands.append(-0.5 * math.log((1 - g1 * g1) * (1 - g2 * g2)) + math.log1p(0.5 * sT2 * sT2 * M2 * math.exp(min(8 * c['kr'] ** 2 * Mop, 700))))
        if c['ang']:
            cl = lambda x: min(rhou, max(0, x))
            A0 = cl(c['G0'] - p3l ** 2 - a2l / 2); B1 = cl(c['G1']); B2 = cl(c['G2'] - a2l / 2); B3 = cl(p3u - c['Gi'])
            n2 = p3u ** 2 * (1 - g1 ** 3) + a2u * (1 - g1) * lam2 + g1 ** 3 * c['G0'] + g1 * g1 * g2 * c['G1'] + g1 * g2 * g2 * c['G2'] + g2 ** 3 * (p3u - c['Gi'])
            cands.append(math.log(n2 / p3l ** 2))
        else:
            A0 = B1 = B2 = B3 = rhou
        num = a2u * lam2 + g1 ** 3 * A0 + g1 * g1 * g2 * B1 + g1 * g2 * g2 * B2 + g2 ** 3 * B3
        cands.append(math.log1p(num / p3l ** 2))
        cands.append(math.log1p((a2u * lam2 + m3 * lam3 + m4 * lam4 + m5 * lam5 + g1 ** 6 * rest) / p3l ** 2))
        tot += c['w'] * min(cands)
    ka = M.KA; head = ka * (2 - 2 * math.log(ka)) - ka * math.log(1 - ka * ka / 2)
    tail = math.exp(-36) / 12
    return 2 * (head + tot + tail)
NG = 256
gn = lambda i: 1 - (i / NG) ** 2
T = np.full((NG + 1, NG + 1), np.nan); t1 = time.time()
from multiprocessing import Pool
def row(i1):
    return [jbar(gn(i1), gn(i2)) for i2 in range(i1, NG + 1)]
with Pool(2) as pool:
    rows = pool.map(row, range(NG + 1))
for i1, r in enumerate(rows):
    T[i1, i1:] = r
print('nodes', time.time() - t1, flush=True)
np.save('/tmp/claude-0/-home-claude/422b9bae-cb2d-5c4f-b8aa-5296846cd7d3/scratchpad/T_sim.npy', T)
for s in ((1, 0), (1, 0.5), (1, 0.74), (1, 0.9), (0.9, 0.6), (0.7, 0.3)):
    i1 = int(NG * math.sqrt(1 - s[0])); i2 = int(NG * math.sqrt(1 - s[1]))
    print(s, T[i1, i2])
