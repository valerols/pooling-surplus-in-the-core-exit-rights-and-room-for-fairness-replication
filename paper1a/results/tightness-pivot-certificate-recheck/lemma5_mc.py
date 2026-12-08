"""Independent check of a working note: Monte Carlo falsification of the bounds of Lemma 5 (j1 = j) and Lemma 7.

Master seed 20261119; repetition r of case c uses default_rng([20261119, c, r]). The bound (my_quad.py, computed by
quadrature) must not be below the simulated moment beyond sampling error. Cases are chosen adversarially: large
lambda gamma sqrt(tau) (where the product step is loose but must stay an upper bound), j = 2 (rho_1 = -rho_2,
perfect negative correlation), j = n - 1, and coefficient signs of both kinds in Lemma 7. A wrong direction of the
product inequality, or a wrong sign in a closed form, would show as a simulated moment above the bound by many
standard errors. Estimates are reported with their Monte Carlo standard errors.
"""
import math
import numpy as np
import my_quad as q

MASTER = 20261119


def sim(n, tau, reps, rng):
    a = rng.standard_normal(reps)
    eps = math.sqrt(tau) * rng.standard_normal((reps, n))
    m = a + eps.mean(axis=1)
    eta = (eps - eps.mean(axis=1, keepdims=True)) * np.sign(m)[:, None]
    return np.abs(m), eta


def run(case_id, n, tau, kind, params, reps=1_000_000, rounds=4):
    vals = []
    for r in range(rounds):
        rng = np.random.default_rng([MASTER, case_id, r])
        x, eta = sim(n, tau, reps, rng)
        own = np.maximum(-eta - x[:, None], 0)
        piv = np.maximum(eta - (n - 1) * x[:, None], 0)
        if kind == 'group':
            j, lam, gam = params
            U = np.maximum(eta[:, :j].sum(axis=1) - (n - j) * x, 0) - gam * piv[:, :j].sum(axis=1)
            vals.append(np.expm1(-lam * U))
        elif kind == 'member':
            lam, cs, co, kp = params
            vals.append(np.expm1(lam * (cs * own[:, 0] + co * own[:, 1:].sum(axis=1) + kp * piv[:, 0])))
        else:
            k, lam, cK, b1, b2 = params
            vals.append(np.expm1(lam * (cK * own[:, :k].sum(axis=1) + b1 * own[:, k:].sum(axis=1)
                                        + b2 * piv[:, k:].sum(axis=1))))
    e = np.concatenate(vals)
    est, se = e.mean(), e.std() / math.sqrt(e.size)
    if kind == 'group':
        b = q.M_group_minus1(n, tau, *params)
    elif kind == 'member':
        b = q.M_member_minus1(n, tau, *params)
    else:
        b = q.M_two_minus1(n, tau, *params)
    z = (est - b) / se
    print(f'case {case_id}: n={n} tau={tau} {kind} {params}: bound M-1 = {b:.6e}, simulated {est:.6e} '
          f'(se {se:.1e}, {e.size} markets), (sim - bound)/se = {z:+.1f}', flush=True)


cases = [
    (1, 6, 1.0, 'group', (2, 3.0, 1.0)),
    (2, 6, 1.0, 'group', (5, 3.0, 1.0)),
    (3, 10, 1 / 16, 'group', (2, 12.0, 0.9)),
    (4, 10, 1 / 16, 'group', (4, 1.458245942327268, 0.644)),
    (5, 10, 1 / 16, 'group', (9, 8.0, 1.0)),
    (6, 8, 1.0, 'member', (0.8, 1 - 2 / 12, -2 / 12, 0.7)),
    (7, 8, 1.0, 'member', (0.8, -(1 - 1 / 12), 1 / 12, -0.7)),
    (8, 8, 1.0, 'two', (4, 0.8, 0.5 * (1 - 8 / 12), -0.5 * 8 / 12, 1.0)),
    (9, 8, 1 / 16, 'two', (4, 6.0, 0.5 * (1 - 8 / 12), -0.5 * 8 / 12, 1.0)),
]
if __name__ == '__main__':
    for c in cases:
        run(*c)
