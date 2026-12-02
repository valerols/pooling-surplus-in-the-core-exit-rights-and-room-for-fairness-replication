"""Shared helpers for the worked applications (risk sharing in a companion paper, cooperatives in a companion paper, and the Thai kin groups of a companion paper).

Shared library, version 0.2: moved from paper1a/code/apps/ with git mv. The module imports the
library's own nbcore and static_budget, and no longer changes sys.path. ROOT keeps its old meaning, the folder
paper1a, for the scripts that wrote ROOT.parent / "<paper folder>". REPO is the repository root.
"""
from pathlib import Path

import numpy as np

try:
    from .nbcore import Game, ExactOracle, needs_budget, needs_budget_bruteforce, all_masks
    from .static_budget import static_F
except ImportError:
    from nbcore import Game, ExactOracle, needs_budget, needs_budget_bruteforce, all_masks
    from static_budget import static_F

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "paper1a"

MASTER = 20261020


def budget_two_sided(Z, w, g=1.0):
    """Exact fairness budget of a two-sided venture (the structure of Equation 6 (eq:value)): brute force up to 12 members,
    constraint generation with the exact separation program above. Returns (F, V); F = 0 when V = 0."""
    game = Game(Z, g=g)
    if game.V <= 1e-12:
        return 0.0, 0.0
    if game.n <= 12:
        return max(0.0, float(needs_budget_bruteforce(game, w))), float(game.V)
    r = needs_budget(game, w, oracle=ExactOracle(game))
    return max(0.0, float(r.F)), float(game.V)


def budget_general(value_fn, n, w):
    """Exact fairness budget of a game given by a value function on boolean masks, over all 2^n - 2 proper groups."""
    M = all_masks(n).astype(bool)
    v = np.array([value_fn(m) for m in M])
    V = value_fn(np.ones(n, bool))
    p = V * np.asarray(w, float) / np.sum(w)
    return max(0.0, float(static_F(M.astype(float), v, V, p))), float(V)


def coords(xs, ys, fmt=".4g"):
    return " ".join(f"({x:g},{y:{fmt}})" for x, y in zip(xs, ys))
