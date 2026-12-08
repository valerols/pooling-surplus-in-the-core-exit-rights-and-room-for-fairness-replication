"""Tests of lib/game_small.py (version 0.3, and the option of version 0.5): its exact tools agree with lib/nbcore.py, written independently, on random
small two-sided games (seed 4). Run from the repository root:  python lib/test_game_small.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.game_small import Setup, values_no_battery, needs_budget, in_core  # noqa: E402
from lib.nbcore import Game, all_values, needs_budget_bruteforce  # noqa: E402

rng = np.random.default_rng(4)
mx_v = mx_F = 0.0
used = 0
for trial in range(40):
    n, T = int(rng.integers(3, 8)), int(rng.integers(2, 20))
    Z = rng.integers(-3, 4, size=(n, T)).astype(float)
    game = Game(Z, g=1.0)
    if game.V <= 1e-9 or game.n < n:
        continue
    st = Setup(n)
    v = values_no_battery(st, Z)
    M, vals = all_values(game)
    codes = (M.astype(int) @ (1 << np.arange(n)))
    mx_v = max(mx_v, float(np.abs(v[codes] - vals).max()), abs(v[st.full] - game.V))
    w = rng.integers(1, 4, size=n).astype(float)
    p = game.V * w / w.sum()
    F_gs = needs_budget(st, v, p)
    F_nb = float(needs_budget_bruteforce(game, w))
    mx_F = max(mx_F, abs(max(F_gs, 0.0) - max(F_nb, 0.0)))
    if F_gs >= 1 - 1e-9:
        assert in_core(st, v, p)
    used += 1

from lib.game_small import values_battery, cost_with_battery  # noqa: E402
rng = np.random.default_rng(5)
mx_alone = 0.0
for trial in range(30):
    n, T = 3, int(rng.integers(2, 5))
    Z = rng.integers(-3, 4, size=(n, T)).astype(float)
    st = Setup(n)
    K = [float(rng.uniform(0.3, 2.5)), 0.0, 0.0]
    old = values_battery(st, Z, K, 0.9)
    new = values_battery(st, Z, K, 0.9, alone_with_battery=True)
    d = float(np.maximum(-Z[0], 0).sum()) - cost_with_battery(Z[0], K[0], 0.9)
    for S in range(1, 1 << n):
        if S == (S & -S):
            mx_alone = max(mx_alone, abs(new[S]))
        mx_alone = max(mx_alone, abs(old[S] - new[S] - (d if S & 1 else 0.0)))
print(f"test_game_small: alone_with_battery on 30 games, max deviation {mx_alone:.1e}")
print(f"test_game_small: {used} games, max |v - nbcore| {mx_v:.1e}, max |F - nbcore brute force| {mx_F:.1e}")
sys.exit(0 if mx_v <= 1e-9 and mx_F <= 1e-7 and mx_alone <= 1e-7 else 1)
