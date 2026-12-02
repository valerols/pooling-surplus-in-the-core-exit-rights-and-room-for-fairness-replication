import numpy as np, time
from nbcore import *
rng = np.random.default_rng(1)
def rand_game(n, T, kind=0):
    if kind == 0:
        Z = rng.integers(-3, 4, size=(n, T)).astype(float)
    else:
        Z = rng.normal(size=(n, T)) * rng.uniform(0.5, 2, size=(n, 1))
    return Game(Z, g=rng.uniform(0.5, 1.5, size=T))
mx = 0; t0 = time.time()
for trial in range(60):
    n = rng.integers(3, 9); T = rng.integers(2, 30)
    gm = rand_game(n, T, kind=trial % 2)
    if gm.V0 <= 0: continue
    w = rng.integers(1, 4, size=n).astype(float)
    Fb = needs_budget_bruteforce(gm, w)
    r = needs_budget(gm, w)
    Db = delta_star_bruteforce(gm, w); Dc, _, _ = delta_star(gm, w)
    err = abs(Fb - r.F); mx = max(mx, err)
    c = r.certificate
    if err > 1e-6 or abs(Db - Dc) > 1e-6 * gm.V0 or (c['E'] is not None and abs(c['ratio'] - r.F) > 1e-6 and r.F < 1):
        print('MISMATCH', trial, n, T, Fb, r.F, Db, Dc, c['type'], c['ratio'])
print('max |F - brute|', mx, 'time', round(time.time() - t0, 1))
