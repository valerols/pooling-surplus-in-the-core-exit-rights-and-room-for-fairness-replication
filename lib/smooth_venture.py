"""Synthetic games of the smooth model and the values of all their groups (shared library, v0.4).

Added by the author's decision Q1 on the split of a companion paper into the companion papers: venture_Z, values,
market_split and complement_index are model code that both papers run, so they are shared software. They are taken
unchanged from the companion's folder-exit-over-time/code/effects/common.py (at commit 27e7a09), which moved there from
paper1a/code/effects/ by border move M23. Each paper's code/effects/common.py keeps its own master seed (MASTER) and
results folder and imports these four functions from its copy of the library.

venture_Z draws positions z_it = a_t + 2 het q_i + sigma eps_it and needs weights 1 or 2; values gives the values of
all proper groups (as 0/1 masks) and of the grand coalition; market_split is the market split of nbcore.Game (zero when a
side is empty); complement_index maps each proper group to the index of its complement in the order of all_masks.
"""
from __future__ import annotations

import numpy as np

try:
    from .nbcore import Game, all_masks
except ImportError:
    from nbcore import Game, all_masks


def venture_Z(rng, n=8, T=40, het=0.6, sigma=1.0):
    """Smooth model positions z_it = a_t + 2 het q_i + sigma eps_it, needs weights 1 or 2."""
    q = rng.uniform(-0.5, 0.5, n)
    Z = rng.standard_normal(T)[None, :] + 2 * het * q[:, None] + sigma * rng.standard_normal((n, T))
    w = rng.choice([1.0, 2.0], n)
    return Z, w


def values(Z, g=1.0):
    """Values of all proper groups (masks M, values v) and of the grand coalition, keeping all markets."""
    n, T = Z.shape
    pos, neg = np.maximum(Z, 0), np.maximum(-Z, 0)
    M = all_masks(n).astype(float)
    v = np.minimum(M @ pos, M @ neg) @ (np.ones(T) * g)
    V = float(np.minimum(pos.sum(0), neg.sum(0)) @ (np.ones(T) * g))
    return M, v, V


def market_split(Z, g=1.0):
    return Game(Z, g=g).market_split() if np.any(Z > 0) and np.any(Z < 0) else np.zeros(Z.shape[0])


def complement_index(n):
    ks = np.arange(1, 2 ** n - 1)
    return (2 ** n - 1 - ks) - 1
