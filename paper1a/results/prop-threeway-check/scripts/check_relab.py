"""Check 1 (falsification of Lemma 83 (lem:tw-relab) (a), (b) and of the face/singular-value identities).
Draws 200,000 overlaps from default_rng([MASTER, 1, kind]) for the four kinds of common.random_overlap, and checks
  (a) 1 - s2^2 >= 3 delta (1 - delta) when delta <= 1/2,
  (b) ln 3 - I3 <= delta ln(2e/delta),
  s1 = |k+| + |k-|, s2 = ||k+| - |k-|| with k+ = sum_c xi_c w^c (rotations), |k-| = |sum_c eta_c w^c| (reflections),
  ||K||_F = 3 ||mu - U||_F, and det of y -> Q^T E(y) Q = 9 (Step 3 of the proof of Proposition 40 (prop:threeway)).
A sign error or a wrong constant 3 in (a) would show as a negative slack at the relabellings' neighbourhood (kind 2)."""
import json, math, sys
import numpy as np
from common import *

out = dict(master_seed=MASTER, n_per_kind=50000)
w3 = np.exp(2j * np.pi / 3)
worst_a = worst_b = worst_id = worst_fro = np.inf
tight = []
for kind in range(4):
    g = rng(1, kind)
    for _ in range(50000):
        mu = random_overlap(g, kind)
        s = svals(mu); d = offmass(mu)
        if d <= 0.5:
            sl = (1 - s[1] ** 2) - 3 * d * (1 - d)
            worst_a = min(worst_a, sl)
            if d > 0 and sl < 1e-9 * max(d, 1e-12):
                tight.append((kind, float(d), float(sl)))
        if d > 0:
            worst_b = min(worst_b, d * math.log(2 * math.e / d) - (math.log(3) - I3(mu)))
        xi = [sum(mu[a, (a + c) % 3] for a in range(3)) for c in range(3)]
        eta = [sum(mu[a, b] for a in range(3) for b in range(3) if (a + b) % 3 == c) for c in range(3)]
        kp = max(abs(sum(xi[c] * w3 ** c for c in range(3))), abs(sum(xi[c] * w3 ** (-c) for c in range(3))))
        km = abs(sum(eta[c] * w3 ** c for c in range(3)))
        worst_id = min(worst_id, -abs(s[0] - (kp + km)) - abs(s[1] - abs(kp - km)))
        worst_fro = min(worst_fro, -abs(np.linalg.norm(K_of(mu)) - 3 * np.linalg.norm(mu - U)))
M = np.zeros((4, 4))
for j in range(4):
    y = np.zeros(4); y[j] = 1
    E = np.zeros((3, 3)); E[:2, :2] = y.reshape(2, 2)
    E[:2, 2] = -E[:2, :2].sum(1); E[2, :] = -E[:2, :].sum(0)
    M[:, j] = (Q.T @ E @ Q).ravel()
out.update(min_slack_a=float(worst_a), min_slack_b=float(worst_b), max_sv_identity_error=float(-worst_id),
           max_frobenius_identity_error=float(-worst_fro), det_map=float(abs(np.linalg.det(M))),
           near_tight_a=tight[:10], verdict="pass" if worst_a >= -1e-12 and worst_b >= -1e-12 and -worst_id < 1e-9 else "FAIL")
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "../outputs/check_relab.json", "w"), indent=1)
print(json.dumps(out, indent=1))
