# Pre-registration: realised ventures against Results A and B of the welfare rerun

Written, before the run `python checks/welfare_ventures.py --prereg`. Committed before that run.


## What was seen before this file was written

- The limit game (`limit_game.json`, deterministic, no venture drawn).
- The pilot (`ventures_pilot.jsonl`): four ventures, n = 6 and 10, theta = 50, tau = 1, with the pilot seeds.
- One timing call at n = 16, theta = 400, tau = 1 with a pilot seed, not saved. It took 81 seconds, which is why the
  largest size here is 14 and not 16.

No venture of the cells below was drawn before this file was committed. The seeds of the mode `prereg` differ from
those of the pilot (`default_rng([20261116, 2, n, theta, round(1000 tau), rep])`).

## Cells

Model of Proposition 33 (`Proposition 60 (prop:tight)`). n in {8, 12, 14}. theta in {25, 100, 400}, with T = round(theta n^{3/2}).
tau in {1/16, 1}. Six ventures per (n, theta, tau), so 108 ventures. Each venture is evaluated with three needs
profiles: `two-equal` (weights 2 and 1, half each), `two-skew` (weight 3 for a quarter, 1 for the rest), `three`
(weights 2, 1.5, 1 in thirds). So 324 records in 54 cells of six.

## Statistics, per record

1. `n_share_market`: n times the share of the gap in Phi from x* to p that the maximizer of Phi over the core closes.
   `ratio_market` is this divided by the same quantity in the limit game at the same n, tau and profile.
2. `n_share_anchor`: the same from the best anchor returned by the budget program. `ratio_anchor` likewise, against
   the class-symmetric best anchor of the limit game. A best anchor with a payoff below 1e-6 of the average counts as
   "at the convention" (share one).
3. `anchor_min_over_avg`: the least payoff of any member in any best anchor (n linear programs), over V/n.
4. The checks of the proof steps with the realised delta and eta: `B_a_upper`, `B_b_lower`, `B_b_split_stable`,
   `B_c_gap`, `A_steps`, `share_anchor_at_least_F`, `pivot_bound`, `divide_bounds_F`, `xhat_stable`. A check is
   evaluated only where its hypotheses hold (for example `B_b_lower` needs delta <= 1 and |N_lo| >= 4 c_0/v_bar).

## Tolerances

Linear programs: HiGHS defaults. Best anchors at F (1 - 1e-9). Checks: 1e-5 absolute on welfare differences, 1e-5 of
the average payoff on payoffs. Convex program: CLARABEL defaults, with SCS as the fallback.

## Decision rule

- **D1.** No check fails in any record. A failure means a bug or a false step and is investigated before anything else.
- **D2.** In every record with n >= 12 and theta >= 100, `anchor_min_over_avg >= 0.25`, and no best anchor is at the
  convention.
- **D3.** In each of the 18 cells with theta = 400, the median of `ratio_market` lies in [0.7, 1.3].
- **D4.** In each of the 18 cells with theta = 400, the median of `ratio_anchor` lies in [0.7, 1.3].
- **D5.** For each (tau, profile, n), the median of |ratio_market - 1| at theta = 400 is at most its value at
  theta = 25 plus 0.05.

Verdict: CONSISTENT if D1 to D5 all hold. Otherwise NOT CONSISTENT, with the failing items listed. Every cell is
reported either way.

## What this comparison can and cannot show

It can detect a wrong sign or constant in the proof steps (D1), a best anchor that starves a member at these sizes
(D2), and a share of a different size than the limit game predicts (D3, D4). It cannot test the order 1/n beyond
n = 14, nor the thresholds theta_0 and n_0 of the proved statements, which are far above these cells. The realised
delta at theta = 25 is expected to be above 0.4, so the events of the theorems hold here only with the realised
constants, not with those of Proposition 33.
