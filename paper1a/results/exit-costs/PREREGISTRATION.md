# Pre-registration: the budget with exit costs in the one-type Gaussian model

Written (UTC), before the run it governs. The run is
`python checks/exitcost_model.py --mode prereg` followed by `python checks/exitcost_analyze.py --mode prereg`, from
`paper1a/code`, with the scripts as committed in `5cebce5`. This file is committed alone, after that commit and
before the run. Nothing in it is changed afterwards. Deviations, if any, are recorded in `run_log.md` and in the
note, not here.

## What was seen before this file was written

The exploration of `5cebce5` was seen, and it shaped the cut-offs below.

- The small exact cases (`small_exact.jsonl`, n = 3 to 8).
- The limit game (`limit_game_partA.jsonl`, `limit_game_partB.jsonl`). The limit budgets and the classes of the cells
  in the table below come from it. They are deterministic and involve no simulation.
- A pilot of the same model (`model_pilot.jsonl`, `pilot_table.md`): 42 replications at n = 8, 12 and 16, six per
  cell, with the seeds `[20261116, 7, n, theta, replication]`. The run below uses fresh seeds,
  `[20261116, 8, n, theta, replication]`, more replications, and the sizes n = 16 at theta = 400 and n = 20, which the
  pilot did not contain. One replication at n = 20 and theta = 25 with a pilot seed was run for timing only.
- In the pilot the standard error of the mean of rho_A over six replications was up to 0.025. The slack of rule A2
  (0.02) was set after seeing this.

## The question

For a cost per departing group (form G, the cost k on every proper group) and a fee per departing member (form M,
c_S = k |S|), which formula describes the budget F_k in large ventures of the one-type Gaussian model?

- **Candidate A (the note).** F_k is close to the exact budget of the limit game with the same cost per market,
  `F_limit` (Theorem 5 of the note: a minimum over cuts of the venture into two blocs). The two-bloc collection fixed
  by the limit game binds, or nearly binds, in the realised venture.
- **Candidate B (the planned conjecture).** F_k is close to min{1, 2(Pi + n k')/(L + 2 k' n_+)}, the bound of
  `Corollary 13 (cor:exit-uniform)` (Corollary 4), where k' is the cost of a group N minus one member (k for G, (n - 1) k for M).
  The planned conjecture was stated for form G.
- The closed forms with realised quantities (X of the note, and the two candidates of the prompt, 2(Pi + 2k)/L for G
  and 2(Pi + nk)/L for M) are reported beside their limit-game values. No decision rule is attached to them, because
  at these sizes they differ from the budget by terms of order 1/n that the note computes.

## The model and the cells

Positions z_it = a_t + eps_it, a_t ~ N(0, 1), eps_it ~ N(0, tau), tau = 1/16, price gap one, no storage,
T = ceil(theta n^1.5) markets. Needs profiles, both evaluated on the same positions: `half` (n/2 members of weight
two, the others one) and `quarter` (n/4 members of weight three, the others one). The target is the needs-based
split. Costs are in units of c0 T, with c0 = tau/(2 sqrt(2 pi)) the limit of the expected pivotal surplus per market:
form G has k = x c0 T, form M has k = x c0 T / n.

- (n, theta) with 24 replications each: n in {8, 12, 16} and theta in {25, 100, 400}.
- (n, theta) with 8 replications each: (20, 25) and (20, 100). Eight, because one replication takes one to three
  minutes here.
- x for form G: 0, 0.1, 0.25, 0.5, 1, 2, 4, 8. x for form M: 0, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16.
- In all: 232 replications, 2 profiles, 17 costs, so 7,888 budgets in 374 cells (profile, form, n, theta, x).

A cell's class is fixed by the limit game: `reference` (x = 0), `primary` (x > 0 and limit budget at most 0.95),
`cap` (x at least 1.25 times the limit threshold x*), `near-cap` (the rest). The table gives, for every profile, form
and n, the limit threshold and, for every x, the limit budget, the class and the limit-game value of rho_B.

| profile | form | n | x* (limit threshold) | x: limit budget, class, limit value of rho_B |
|---|---|---|---|---|
| half | G | 8 | 0.650 | 0: 0.605, reference, 0.696; 0.1: 0.685, primary, 0.685; 0.25: 0.789, primary, 0.789; 0.5: 0.930, primary, 0.930; 1: 1.000, cap, 1.000; 2: 1.000, cap, 1.000; 4: 1.000, cap, 1.000; 8: 1.000, cap, 1.000 |
| half | G | 12 | 1.305 | 0: 0.433, reference, 0.783; 0.1: 0.498, primary, 0.545; 0.25: 0.586, primary, 0.586; 0.5: 0.713, primary, 0.713; 1: 0.908, primary, 0.908; 2: 1.000, cap, 1.000; 4: 1.000, cap, 1.000; 8: 1.000, cap, 1.000 |
| half | G | 16 | 1.961 | 0: 0.337, reference, 0.831; 0.1: 0.391, primary, 0.491; 0.25: 0.467, primary, 0.467; 0.5: 0.577, primary, 0.577; 1: 0.757, primary, 0.757; 2: 1.000, near-cap, 1.000; 4: 1.000, cap, 1.000; 8: 1.000, cap, 1.000 |
| half | G | 20 | 2.617 | 0: 0.276, reference, 0.861; 0.1: 0.322, primary, 0.443; 0.25: 0.387, primary, 0.387; 0.5: 0.485, primary, 0.485; 1: 0.650, primary, 0.650; 2: 0.890, primary, 0.890; 4: 1.000, cap, 1.000; 8: 1.000, cap, 1.000 |
| half | M | 8 | 1.299 | 0: 0.605, reference, 0.696; 0.1: 0.646, primary, 0.646; 0.25: 0.703, primary, 0.703; 0.5: 0.789, primary, 0.789; 1: 0.930, primary, 0.930; 2: 1.000, cap, 1.000; 4: 1.000, cap, 1.000; 8: 1.000, cap, 1.000; 16: 1.000, cap, 1.000 |
| half | M | 12 | 2.610 | 0: 0.433, reference, 0.783; 0.1: 0.466, primary, 0.523; 0.25: 0.514, primary, 0.514; 0.5: 0.586, primary, 0.586; 1: 0.713, primary, 0.713; 2: 0.908, primary, 0.908; 4: 1.000, cap, 1.000; 8: 1.000, cap, 1.000; 16: 1.000, cap, 1.000 |
| half | M | 16 | 3.922 | 0: 0.337, reference, 0.831; 0.1: 0.365, primary, 0.469; 0.25: 0.404, primary, 0.404; 0.5: 0.467, primary, 0.467; 1: 0.577, primary, 0.577; 2: 0.757, primary, 0.757; 4: 1.000, near-cap, 1.000; 8: 1.000, cap, 1.000; 16: 1.000, cap, 1.000 |
| half | M | 20 | 5.235 | 0: 0.276, reference, 0.861; 0.1: 0.299, primary, 0.420; 0.25: 0.334, primary, 0.334; 0.5: 0.387, primary, 0.387; 1: 0.485, primary, 0.485; 2: 0.650, primary, 0.650; 4: 0.890, primary, 0.890; 8: 1.000, cap, 1.000; 16: 1.000, cap, 1.000 |
| quarter | G | 8 | 1.471 | 0: 0.403, reference, 0.695; 0.1: 0.465, primary, 0.601; 0.25: 0.550, primary, 0.591; 0.5: 0.672, primary, 0.672; 1: 0.864, primary, 0.864; 2: 1.000, cap, 1.000; 4: 1.000, cap, 1.000; 8: 1.000, cap, 1.000 |
| quarter | G | 12 | 2.456 | 0: 0.288, reference, 0.782; 0.1: 0.336, primary, 0.552; 0.25: 0.404, primary, 0.501; 0.5: 0.505, primary, 0.520; 1: 0.673, primary, 0.673; 2: 0.916, primary, 0.916; 4: 1.000, cap, 1.000; 8: 1.000, cap, 1.000 |
| quarter | G | 16 | 3.440 | 0: 0.224, reference, 0.830; 0.1: 0.264, primary, 0.496; 0.25: 0.319, primary, 0.427; 0.5: 0.404, primary, 0.435; 1: 0.551, primary, 0.551; 2: 0.776, primary, 0.776; 4: 1.000, near-cap, 1.000; 8: 1.000, cap, 1.000 |
| quarter | G | 20 | 4.425 | 0: 0.184, reference, 0.861; 0.1: 0.217, primary, 0.446; 0.25: 0.264, primary, 0.371; 0.5: 0.337, primary, 0.373; 1: 0.467, primary, 0.467; 2: 0.673, primary, 0.673; 4: 0.955, near-cap, 0.955; 8: 1.000, cap, 1.000 |
| quarter | M | 8 | 1.962 | 0: 0.403, reference, 0.695; 0.1: 0.439, primary, 0.581; 0.25: 0.492, primary, 0.543; 0.5: 0.576, primary, 0.576; 1: 0.734, primary, 0.734; 2: 1.000, near-cap, 1.000; 4: 1.000, cap, 1.000; 8: 1.000, cap, 1.000; 16: 1.000, cap, 1.000 |
| quarter | M | 12 | 3.274 | 0: 0.288, reference, 0.782; 0.1: 0.315, primary, 0.530; 0.25: 0.354, primary, 0.451; 0.5: 0.418, primary, 0.439; 1: 0.539, primary, 0.539; 2: 0.758, primary, 0.758; 4: 1.000, near-cap, 1.000; 8: 1.000, cap, 1.000; 16: 1.000, cap, 1.000 |
| quarter | M | 16 | 4.587 | 0: 0.224, reference, 0.830; 0.1: 0.246, primary, 0.473; 0.25: 0.277, primary, 0.379; 0.5: 0.328, primary, 0.359; 1: 0.426, primary, 0.426; 2: 0.607, primary, 0.607; 4: 0.919, primary, 0.919; 8: 1.000, cap, 1.000; 16: 1.000, cap, 1.000 |
| quarter | M | 20 | 5.900 | 0: 0.184, reference, 0.861; 0.1: 0.201, primary, 0.424; 0.25: 0.227, primary, 0.326; 0.5: 0.270, primary, 0.303; 1: 0.352, primary, 0.352; 2: 0.506, primary, 0.506; 4: 0.778, primary, 0.778; 8: 1.000, cap, 1.000; 16: 1.000, cap, 1.000 |

## Statistics

Each budget is exact up to the solver: constraint generation with exact separation by enumeration of all 2^n groups,
tolerance 1e-9 of V, with a primal certificate (largest violation of the anchor and of the mix over all groups) and a
dual certificate (the balanced collection from the multipliers, with its ratio recomputed from the group values).
Per replication:

- rho_A = F_k / F_limit.
- rho_cut = F_k / min{1, cut}, where cut is the realised ratio E/D of the two-bloc collection {Q, N minus Q} and Q
  holds the t members with the largest weights, t being the size that attains the limit formula. By duality
  rho_cut is at most one.
- rho_B = F_k / min{1, planned}.
- rho_X and rho_C, the same ratio for the closed forms, reported only.
- The label of the binding collection read from the multipliers.

Per cell: the mean and its standard error over the replications. Tolerances: a replication counts as certified when
its primal violation is at most 1e-8 of V, its dual ratio is within 1e-6 of F and its collection is balanced within
1e-6. F counts as one when it is at least 1 - 1e-7.

## Decision rules, with fixed cut-offs

- **Rule A (candidate A).** Cells: primary, x at least 0.25, theta at least 100. Supported if the mean of rho_A is in
  [0.95, 1.05] in every such cell. Contradicted if it is outside [0.90, 1.10] in some cell. Otherwise inconclusive.
- **Rule A2 (more markets bring F_k closer to the limit).** Pairs: primary cells with x at least 0.1 at theta = 400
  and the same cell at theta = 25 (n = 8, 12, 16). Supported if in every pair the distance of the mean of rho_A from
  one at theta = 400 is at most the larger of the distance at theta = 25 and 0.02.
- **Rule B (candidate B, the planned conjecture).** Cells: form G, primary, n at least 12, x in {0.1, 0.25, 0.5},
  theta at least 100. Refuted at these sizes if the mean of rho_B is at most 0.80 in every such cell and, at
  theta = 100, for each profile and each of the three x, it is lower at n = 20 than at n = 12. Supported if the mean
  of rho_B is in [0.97, 1.03] in every such cell. Otherwise inconclusive.
- **Rule C (the two-bloc collection binds).** Supported if the mean of rho_cut is at least 0.97 in every primary cell
  with x at least 0.25 and theta at least 100, and the binding collection is labelled two-bloc in at least 80 per
  cent of the replications of every primary cell with x at least 0.5 and theta = 400. Otherwise not supported.
- **Rule D (the cap).** Supported if F_k is one in every replication of every cap cell with theta at least 100.

What each rule could detect. Rule A fails if the limit formula is wrong by five per cent or more at these sizes, for
example if a collection other than a cut into two blocs bound in the limit game after all. Rule B is decided against
the note if the bound of Corollary 4 is attained. Rule C fails if overlapping collections keep binding when costs are
present. Rule D fails if the threshold of the cap is off by more than a quarter.

## Reporting

Every cell is reported in `prereg_table.md`, including the reference, near-cap and theta = 25 cells and any cell with
missing or uncertified replications. A replication that fails its certificates is kept in the output, counted, and
named in the note. No cell is dropped. The run is resumable, and a rerun skips finished replications, so a restart
changes no number. The cells at n = 20 and theta = 400 or more, and at n = 22, are a separate run for a desktop computer
(`--mode pc`, seeds `[20261116, 9, ...]`). They are not part of these rules.
