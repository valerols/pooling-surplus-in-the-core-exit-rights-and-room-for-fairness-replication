# Pre-registration: the floored budget with exit costs in the one-type Gaussian model

Written (UTC), before the run it governs. The run is
`python checks/costfloor_model.py --mode run` followed by `python checks/costfloor_model.py --mode analyze`, from
`paper1a/code`, with the scripts as committed together with this file. This file is committed before the run.
Nothing in it is changed afterwards. Deviations, if any, are recorded in `run_log.md` and in the note, not here.

## What was seen before this file was written

- The small exact cases (`small_exact.jsonl`, n = 3 to 8, 10,656 pairs of budgets).
- The limit game (`limit_partA.jsonl`, `limit_partB.jsonl`, `limit_summary.json`). The limit budgets and the
  classes of the cells in the table below come from the same formulas. They are deterministic.
- A timing pilot of nine budget pairs: one draw each at n = 10, 12 and 14 with theta = 100, seeds
  `default_rng([1, n])`, form G at x = 0.4, profiles one8, q8 and half2. The realised floored budget over the
  floored limit budget was between 0.968 and 1.040 in these nine. The run below uses other seeds, other sizes for two
  of the three n, and 192 replications. The cut-off 0.05 of rule R2 was chosen after seeing these nine numbers.
- The theory of the note was complete on paper before this file was written (the plan is in the progress file,
  commit `7f0e81e`). The note itself was not yet written.

## The question

In the floored cost game of the paper's paragraph "Is leaving free?", a proper group S is worth (v(S) - c_S)^+. Which
limit describes the realised floored budget F_fl in large ventures of the one-type Gaussian model?

- **Candidate A (this rerun).** F_fl is close to the budget of the floored limit game, F_lim_fl, which the note
  proves equal to min{F_lim_unfl, Z}: the unfloored limit budget of Theorem 5 of the earlier note, cut down by the
  bound Z = min_t (h(n) - (h(n - t) - gamma(n - t))^+)/P_t that comes from blocs of needy members worth less than the
  cost.
- **Candidate B (the transfer without change).** F_fl is close to the unfloored limit budget F_lim_unfl, so the
  formulas of the earlier note would hold for the floored game as they stand.

The two candidates give the same number in the cells where the limit gap F_lim_unfl - F_lim_fl is zero.

## The model and the cells

Positions z_it = a_t + eps_it, a_t ~ N(0, 1), eps_it ~ N(0, tau), tau = 1/16, price gap one, no storage,
T = ceil(theta n^1.5) markets. Needs profiles, all evaluated on the same positions: `one8` (one member of weight
eight, the others one), `q8` (n // 4 members of weight eight) and `half2` (n // 2 members of weight two). The
target is the needs-based split. Costs: form G is k on every proper group, form M is k|S|, with k = x cap T, where
cap is the cap of the limit game for that profile, form and n (Theorem 5(c) of the earlier note), and
x in {0.1, 0.25, 0.4, 0.55, 0.7, 0.85}.

- n in {8, 11, 14} and theta in {25, 100, 400}. Replications: 24 at n = 8 and n = 11, 16 at n = 14.
- Seeds: `default_rng([20261117, 4, n, theta, replication])`.
- In all: 192 replications, 3 profiles, 2 forms, 6 costs: 6,912 pairs of budgets (unfloored, floored) in 324 cells
  (profile, form, n, theta, x).

The class of a cell is fixed by the limit game, whatever theta: `discriminating` (D) if the limit gap is at least
0.02, `null` (0) if it is at most 1e-9, `weak` (w) otherwise. The table gives, for every profile, form and n,
omega' (largest need over mean need) and, for every x, the unfloored limit budget, the floored limit budget and the
class. There are 28 discriminating, 21 weak and 59 null combinations of (profile, form, n, x), so 84, 63 and 177
cells.

| profile | form | n | omega' | x = 0.1 | x = 0.25 | x = 0.4 | x = 0.55 | x = 0.7 | x = 0.85 |
|---|---|---|---|---|---|---|---|---|---|
| one8 | G | 8 | 4.27 | 0.386, 0.341, D | 0.536, 0.451, D | 0.660, 0.561, D | 0.765, 0.671, D | 0.855, 0.780, D | 0.932, 0.890, D |
| one8 | G | 11 | 4.89 | 0.353, 0.303, D | 0.513, 0.419, D | 0.645, 0.535, D | 0.756, 0.651, D | 0.849, 0.768, D | 0.930, 0.884, D |
| one8 | G | 14 | 5.33 | 0.335, 0.282, D | 0.501, 0.402, D | 0.637, 0.521, D | 0.750, 0.641, D | 0.846, 0.761, D | 0.929, 0.880, D |
| one8 | M | 8 | 4.27 | 0.348, 0.341, w | 0.465, 0.451, w | 0.579, 0.561, w | 0.689, 0.671, w | 0.795, 0.780, w | 0.899, 0.890, w |
| one8 | M | 11 | 4.89 | 0.308, 0.303, w | 0.430, 0.419, w | 0.549, 0.535, w | 0.666, 0.651, w | 0.780, 0.768, w | 0.891, 0.884, w |
| one8 | M | 14 | 5.33 | 0.286, 0.282, w | 0.411, 0.402, w | 0.533, 0.521, w | 0.653, 0.641, w | 0.770, 0.761, w | 0.886, 0.880, w |
| q8 | G | 8 | 2.91 | 0.369, 0.369, 0 | 0.524, 0.524, 0 | 0.653, 0.636, w | 0.760, 0.727, D | 0.852, 0.818, D | 0.931, 0.909, D |
| q8 | G | 11 | 3.52 | 0.323, 0.323, 0 | 0.493, 0.485, w | 0.632, 0.588, D | 0.747, 0.691, D | 0.845, 0.794, D | 0.928, 0.897, D |
| q8 | G | 14 | 3.20 | 0.292, 0.292, 0 | 0.472, 0.472, 0 | 0.618, 0.602, w | 0.739, 0.702, D | 0.840, 0.801, D | 0.926, 0.901, D |
| q8 | M | 8 | 2.91 | 0.338, 0.338, 0 | 0.468, 0.468, 0 | 0.589, 0.589, 0 | 0.702, 0.702, 0 | 0.808, 0.808, 0 | 0.907, 0.907, 0 |
| q8 | M | 11 | 3.52 | 0.281, 0.281, 0 | 0.416, 0.416, 0 | 0.545, 0.545, 0 | 0.667, 0.667, 0 | 0.783, 0.783, 0 | 0.894, 0.894, 0 |
| q8 | M | 14 | 3.20 | 0.249, 0.249, 0 | 0.395, 0.395, 0 | 0.531, 0.531, 0 | 0.659, 0.659, 0 | 0.780, 0.780, 0 | 0.893, 0.893, 0 |
| half2 | G | 8 | 1.33 | 0.658, 0.658, 0 | 0.730, 0.730, 0 | 0.795, 0.795, 0 | 0.854, 0.854, 0 | 0.907, 0.907, 0 | 0.956, 0.956, 0 |
| half2 | G | 11 | 1.38 | 0.530, 0.530, 0 | 0.637, 0.637, 0 | 0.729, 0.729, 0 | 0.810, 0.810, 0 | 0.881, 0.881, 0 | 0.944, 0.944, 0 |
| half2 | G | 14 | 1.33 | 0.474, 0.474, 0 | 0.597, 0.597, 0 | 0.702, 0.702, 0 | 0.792, 0.792, 0 | 0.870, 0.870, 0 | 0.939, 0.939, 0 |
| half2 | M | 8 | 1.33 | 0.658, 0.658, 0 | 0.730, 0.730, 0 | 0.795, 0.795, 0 | 0.854, 0.854, 0 | 0.907, 0.907, 0 | 0.956, 0.956, 0 |
| half2 | M | 11 | 1.38 | 0.526, 0.526, 0 | 0.629, 0.629, 0 | 0.721, 0.721, 0 | 0.802, 0.802, 0 | 0.875, 0.875, 0 | 0.941, 0.941, 0 |
| half2 | M | 14 | 1.33 | 0.474, 0.474, 0 | 0.597, 0.597, 0 | 0.702, 0.702, 0 | 0.792, 0.792, 0 | 0.870, 0.870, 0 | 0.939, 0.939, 0 |

## Statistics

Every budget is the value of a linear program over all 2^n - 2 proper groups (HiGHS), with a primal certificate
(largest violation of the anchor, in the scale of the program, and of the mix) and a dual certificate (the balanced
collection from the multipliers, with E/D recomputed from the group values). Per budget pair:

- rho_A = F_fl / F_lim_fl and rho_B = F_fl / F_lim_unfl;
- gap = F_unfl - F_fl (both realised);
- Z_k = min over proper groups Q of (V - (v(N - Q) - c_{N-Q})^+)/p(Q);
- the class of the binding collection of the floored program (cut into two blocs, or other).

Per cell: the mean and the standard error of rho_A, rho_B and the gap, and errA, errB = the mean over replications of
|rho_A - 1| and |rho_B - 1|. Every cell is reported in `prereg_table.md`.

## Decision rules (fixed)

- **R1, which limit.** In each discriminating cell at theta = 400 (28 cells), candidate A wins the cell if
  errA < errB. Verdict: "A" if A wins at least 90 per cent of these cells, "B" if it wins at most 10 per cent,
  "undecided" otherwise.
- **R2, convergence.** Among the cells with F_lim_fl <= 0.95 at n = 14, the median over cells of errA must be smaller
  at theta = 400 than at theta = 25, and at most 0.05 at theta = 400. Pass or fail.
- **index, the size of the gap.** (a) In at least 80 per cent of the discriminating cells at theta = 400, the mean
  realised gap lies between 0.5 and 1.5 times the limit gap. (b) In at least 80 per cent of the null cells at
  theta = 400, the mean realised gap is at most 0.01. Pass or fail, each.
- **R4, statements that hold in every venture.** Any single violation beyond 1e-7 fails the rule: F_fl <= F_unfl
  (Proposition 1 of the note), F_fl <= Z_k (Proposition 2), F_fl >= F_unfl/(2 - F_unfl) for form G (Theorem 4(a)),
  both certificates within 1e-7, and every program solved to optimality.

## What each outcome would mean

- R1 "A" with R2 and R3 passed: consistent with Theorems 8 and 9 of the note (the realised floored budget follows
  the floored limit budget, and the floor costs what the limit game says).
- R1 "B": the note's limit budget for the floored game would be wrong, or the sizes too small to see it. The note
  would say so and the proofs would be rechecked first.
- R1 "A" but R2 or index failed: the limit is right in direction and the sizes are too small for the rate. Reported as
  such, with no claim from the numbers.
- R4 failed: an error in a proof or in the program. Work stops until it is found.

## What the run cannot show

The limits themselves. At n <= 14 nothing is large, and the run says nothing about n -> infinity. It tests the
statements at sizes where all groups can be enumerated, and would detect a wrong binding cut, a wrong numerator or
denominator of Z, or a floor that binds where the theory says it does not.
