"""Tests of version 0.2 of the shared library: static_budget.static_F and common_apps.

static_F solves one linear program over all groups given to it. On random small two-sided games it must agree with
nbcore.needs_budget_bruteforce, an independent brute-force program over the same groups, and common_apps.budget_general
(through static_F) must agree with common_apps.budget_two_sided (through nbcore) on the same game. Seed 2 (master).
Run from the repository root:  python lib/test_static_budget.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.nbcore import Game, all_values, needs_budget_bruteforce  # noqa: E402
from lib.static_budget import static_F  # noqa: E402
from lib.common_apps import budget_general, budget_two_sided  # noqa: E402

rng = np.random.default_rng(2)
mx_static = mx_apps = 0.0
used = 0
t0 = time.time()
for trial in range(40):
    n, T = int(rng.integers(3, 9)), int(rng.integers(2, 25))
    Z = rng.integers(-3, 4, size=(n, T)).astype(float) if trial % 2 == 0 else rng.normal(size=(n, T))
    game = Game(Z, g=1.0)
    if game.V <= 1e-9 or game.n < n:
        continue
    w = rng.integers(1, 4, size=n).astype(float)
    M, v = all_values(game)
    p = game.V * w / w.sum()
    F_lp = max(0.0, static_F(M.astype(float), v, game.V, p))
    F_bf = max(0.0, float(needs_budget_bruteforce(game, w)))
    F_two, _ = budget_two_sided(Z, w)
    F_gen, _ = budget_general(lambda m: float(game.values(m[None, :].astype(float))[0]), n, w)
    mx_static = max(mx_static, abs(F_lp - F_bf))
    mx_apps = max(mx_apps, abs(F_two - F_gen))
    used += 1
    if abs(F_lp - F_bf) > 1e-7 or abs(F_two - F_gen) > 1e-7:
        print("MISMATCH", trial, n, T, F_lp, F_bf, F_two, F_gen)
print(f"{used} games, max |static_F - brute| {mx_static:.2e}, max |budget_two_sided - budget_general| {mx_apps:.2e},"
      f" time {time.time() - t0:.1f}")
sys.exit(0 if mx_static <= 1e-7 and mx_apps <= 1e-7 else 1)
