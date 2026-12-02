# Pre-registration: the limit formula for many needs levels against the limit game

Written on 17 November 2026, before any run of `python checks/levels_prereg.py`. Committed before that run.
(Theorem V and Corollary G).

## What was seen before this file was written

- The exploration `checks/levels_explore.py`, still running when this file was written. Cells seen so far, all at
  `tau = 1/16`: `two-equal` (weights 2, 1) at n = 24 to 384, `three-thirds` (2, 1.5, 1) at n = 24 to 192,
  `three-skew` (4, 2, 1 in parts 1, 2, 3) at n = 24 to 96. In them `n` times the smallest share over the best anchors,
  divided by the formula, rose towards one with an error that halves when `n` doubles (0.735, 0.856, 0.925, 0.962
  for `three-thirds`), and the certified upper bound on the largest share exceeded the smallest by at most 1.4e-4 of
  it.
- The record of the earlier rerun, `paper1a/results/welfare-two-sided/limit_game.txt` (tau = 1/16 and 1, two
  levels and the profile 2, 1.5, 1).

No cell below was computed before this file was committed: none of the level vectors, and neither noise variance.

## Cells

The limit game (deterministic, no random numbers). Noise variances `tau` in {1/4, 4}. Level vectors, in decreasing
order, with class sizes proportional to the parts:

| name | levels | parts | sizes n |
|---|---|---|---|
| `A3` | 3, 2.4, 1 | 1, 2, 3 | 60, 120, 240 |
| `B3` | 5, 1.2, 1 | 1, 2, 2 | 60, 120, 240 |
| `C4` | 3, 2.2, 1.4, 1 | 2, 1, 1, 2 | 48, 96 |
| `D5` | 5, 4, 3, 2, 1 | 1, 1, 1, 1, 1 | 30, 60 |

So 20 cells. `B3` has only the top level above the mean. `D5` has a level equal to the mean (a tie).

## Statistics, per cell

- `a_min`: `n` times the smallest share over the set of best anchors (the share from the best anchor of largest
  welfare, exact by symmetry, cutting planes over linear programs).
- `a_max_upper`: a certified upper bound on `n` times the largest share over the set of best anchors (chord bound,
  see `levels_common.py`).
- `formula`: `(tau/(2 beta)) (w_tilde - w_min)/(w_bar K)` at the cell's shares.
- Reported only: the minimizing size `t` against `|N_hi|`, `n` times the share from the market split against its
  limit, `nF` against its limit, and two wrong candidates for comparison: the formula with `w_max` in place of
  `w_tilde`, and with the plain mean weight of the upper side in place of `w_tilde`.

## Tolerances

Linear programs: HiGHS defaults. Best anchors at `F (1 - 1e-9)`. Cutting planes stop at a certified gap of 2e-7 in
welfare. Lazy rows are added until no row is violated by more than 1e-9.

## Decision rule

- **P1 (approach).** For each of the 8 pairs (vector, tau), `|a_min/formula - 1|` falls strictly along the sizes.
- **P2 (the constant).** For each pair, with `n_1 < n_2` the two largest sizes (`n_2 = 2 n_1`), the extrapolated value
  `R = 2 a_min(n_2) - a_min(n_1)` satisfies `|R/formula - 1| <= 0.03`. The extrapolation removes an error of order
  `1/n`, which the proof of Corollary G predicts.
- **P3 (one limit).** In every cell `(a_max_upper - a_min)/a_min <= 0.002`, and for each pair this ratio at the
  largest size is at most its value at the smallest size.

Verdict: CONSISTENT if P1, P2 and P3 hold in all cells and pairs. Otherwise NOT CONSISTENT, with the failing items
listed. Every cell is reported. A cell with `F = 1` or a solver failure is reported and counts as a failure of the
run, to be investigated, not dropped.

## What the comparison would detect

A wrong weighting in `w_tilde`: with `w_max` in its place the formula changes by 18, 0, 5 and 9 percent in `A3`,
`B3`, `C4`, `D5`, and with the plain mean of the upper side by 6, 0, 9 and 5 percent, all but `B3` outside the
tolerance of P2. A wrong factor (for example `tau/beta` for `tau/(2 beta)`) in every vector. A set of best anchors
whose welfare varies at order one would violate P3. The comparison cannot detect an error in the transfer from the
limit game to the venture, which rests on the proof.
