# Pre-registration of the deciding comparisons of the study of approach, approach

Fixed, before the scripts `approach_predict.py` and `approach_direct_test.py` were run at the registered
parameters, and before any stored venture was compared with its limit. The commit that adds this file precedes the
commits that add their outputs.

- **Note:** a working note.
- **Scripts:** `paper1a/code/checks/approach_predict.py` (C1, C2, C3) and `paper1a/code/checks/approach_direct_test.py` (C4).
- **What this is:** numerical comparisons. They can be consistent or inconsistent with Theorem 1 of the note and with
  the fitted law. They prove neither.

## What was known when this was written

Stated so that a reader can tell which comparisons are blind.

- The fitted values of model A, 1 - r = g + b θ^(-1/2), from `results/verify_tightness_light_ext_summary.txt`:
  g = 0.2492, 0.1730, 0.1473, 0.1130 and b = 1.020, 1.351, 1.308, 1.566 at n = 10, 15, 20, 25. Also the cell means of
  1 - r printed in that file and in a working note.
- The exact limits g(n) = 0.2721, 0.1866, 0.1429, 0.1159 from `results/gn_closed_form.txt`.
- Theorem 1 of the note in draft, derived on paper. It implies that, under the law of the stored simulations, the
  first-order coefficient b(n) is negative and of order 2^(-n). One value had been computed: the coefficient of equal
  weights at n = 10, about -14.7, which gives b(10) of about -0.03.
- Simulations at other parameters, used to find errors in the code: n = 2, 3, 4 with τ = 1 and one case with
  τ = 1/4 (`approach_small_cases.py`).
- **Not known:** the comparison of any stored venture with its own limit r_inf(w), the standard deviations σ_r(w), and
  any simulation at the simulations' noise level σ = 0.25 (τ = 1/16).

So C2 is not blind, C1 is blind only in its numbers and not in its sign, and C3 and C4 are blind.

## The setting

The model of the stored simulations (`code/sims/verify_tightness_light.py`): members of one type, z_it = a_t + ε_it with
shocks N(0, 1) and noises N(0, 0.25²), price gap one, no storage, needs weights independent and uniform on {1, 2},
T = round(θ n^1.5) markets. Master seed of every new random stream: 20261116.

## C1. The fitted coefficient against the first-order coefficient

- **Cells:** n = 10, 15, 20, 25.
- **Statistic:** b_pred(n) = -2^(1-n) n s_n / (√(2π) Π̄_n), from Corollary 2 of the note, with s_n by quadrature. It is
  compared with b_fit(n) n^(3/4), the fitted coefficient in units of T^(-1/2). The script first checks that every
  profile with 1 ≤ k ≤ n - 1 is regular, and stops if one is not.
- **Tolerance and rule:** a cell agrees if b_pred / (b_fit n^(3/4)) lies in [0.5, 2]. If all four cells agree, the
  verdict is "the fitted θ^(-1/2) term is the first-order term of the fixed-n expansion". Otherwise the verdict is
  "it is not".
- **Numerical check inside the statistic:** s_n by Monte Carlo (4 × 10^6 markets) must be within 2% of the quadrature.
- **Expectation:** disagreement in all four cells, because the theory gives a negative b_pred.

## C2. The fitted limit against the exact limit

- **Cells:** n = 10, 15, 20, 25.
- **Statistic:** g_pred(n) = Σ_k C(n, k) 2^(-n) (1 - r_inf(n, k)), computed from Proposition `Proposition 58 (prop:gnw)`(a), against
  g_fit(n). It must also reproduce the stored closed-form value to 10^(-4).
- **Tolerance and rule:** a cell agrees if |g_pred - g_fit| ≤ 0.03. Not blind: both sides were known.

## C3. The stored ventures against their own limits

- **Data:** every completed venture of `verify_tightness_light_pilot.jsonl`, `verify_tightness_light_core.jsonl` and
  `verify_tightness_light_ext.jsonl`, 755 lines, read only. A venture whose weights are all equal is reported and left out.
- **Per venture:** d = r - r_inf(w), and z = √T d / σ_r(w), where σ_r(w) is the standard deviation of Theorem 1(c),
  estimated from 4 × 10^5 seeded markets.
- **Per cell (n, θ):** the number of ventures, the mean of d, m = mean of √T (r_inf - r), the mean and standard
  deviation of z, each mean with its standard error.
- **Statistic 1, the trend.** For each n with at least three cells at θ ≥ 100 and at least 10 ventures per cell: the
  weighted least-squares slope of m on log10 θ, with its standard error from the cells' standard errors. A law with
  a constant coefficient, 1 - r = g + b θ^(-1/2), predicts slope zero. Theorem 1 predicts that m tends to -b(n), which
  is close to zero, so m must fall eventually.
  - slope ≤ -2 standard errors: "declining: against a constant coefficient, in the direction of Theorem 1";
  - slope ≥ +2 standard errors: "rising: against the direction of Theorem 1 in the stored range";
  - otherwise: "the stored range cannot tell".
- **Statistic 2, the regime.** A cell with at least 10 ventures is "in the first-order regime" if the mean of z is
  within 3 of its standard errors of zero and the standard deviation of z lies in [0.75, 1.33].
- **Reading.** Theorem 1 is a statement about T → ∞ at fixed n. A stored cell outside the first-order regime does not
  contradict it. A rising trend would be reported as a failure of this comparison, with no excuse.
- **Expectation:** not stated. The comparison is blind.

## C4. Theorem 1 tested directly at small n and large T

- **Cells:** n = 4, 5, 6. Weights two for k members and one for the others, every k = 0, ..., n, as fixed profiles.
  T = 10^4, 10^5, 10^6, with 2,000, 1,000 and 400 ventures per (n, T). τ = 1/16. One set of markets serves every k
  of a venture.
- **Per venture and k, exact:** all 2^n group values, the budget by the linear program over all groups, L, Π, r.
- **Prediction:** for 1 ≤ k ≤ n - 1 (regular profiles), √T (r - r_inf) has mean zero and standard deviation σ_r, and
  √T (F - F_inf) has mean zero and standard deviation σ_F when F_inf < 1. For k = 0 and k = n, √T r has the mean
  n s_n / (√(2π) Π̄) and the standard deviation of Σ_i |e_i(G)| / (2Π̄). The predicted values come from 10^6 seeded
  markets per (n, k).
- **Statistics per (n, k, T):** z = (simulated mean - predicted mean) / standard error, and the ratio of the simulated
  to the predicted standard deviation, for r, and for F when F_inf < 1.
- **Decision at T = 10^6, per (n, k):** "pass" if |z| ≤ 3.5 and the ratio lies in [0.88, 1.12], for r and for F. With
  400 ventures the ratio has a standard error of about 0.035.
  - A cell that does not pass is "regime not reached, direction consistent" if its bias, measured in predicted standard
    deviations, is at most half as large at T = 10^6 as at T = 10^4, for each of r and F that did not pass.
  - Otherwise it is "inconsistent".
- **Overall:** "consistent with Theorem 1" if every cell passes. "Inconsistent" if any cell is inconsistent: then the
  cause is searched for as an error in the code or in the theorem before anything else is claimed. Otherwise
  "consistent in direction, first-order regime not reached in every cell".
- **Also reported, with no decision:** the mean of 1 - r under the uniform law on {1, 2}, by weighting the profiles
  with C(n, k) 2^(-n), against g(n) + b(n) T^(-1/2), for every (n, T).
- **Expectation:** not stated. Whether T = 10^6 is large enough at this noise level is not known.

## Reporting

Every cell of C1 to C4 is reported in the note and in the output files, including cells that fail and cells that are
not in the first-order regime. Nothing is dropped. Anything computed after these four comparisons is labelled
exploratory in the note.

---

# Amendment 1 to C4, 16 November 2026, before any registered run

No registered run had been made when this amendment was committed: neither `approach_predict.py` nor `approach_direct_test.py`
had been run at registered parameters, and no stored venture had been compared with its limit. The text above is
unchanged. C1, C2 and C3 are unchanged.

## Why

A computation at the limit game, with no simulated venture, showed that the decision rule of C4 cannot separate
"Theorem 1 is wrong" from "T is too small" at the registered noise level.

- `approach_structure.py`, check 3: for weights in {1, 2} and τ = 1/16, the profile with k = n - 2 heavy members has
  F_∞ = 1 with a target that is nearly on the boundary of the core of the limit game. Its nearest group has room
  under its target of 3 × 10^(-5) at n = 4 (in units where h(4) is 0.037).
- A linear program over all balanced collections (`approach_common.second_best_collection`) showed that, when F_∞ < 1,
  the best collection after the binding cut is a collection of overlapping groups whose ratio exceeds F_∞ by about
  10^(-4) to 10^(-3) at τ = 1/16. An example at n = 6, k = 3: the three groups "H plus one light member" with weight
  1/3 each, and the light members with weight 2/3, gap 1.2 × 10^(-4).
- Dividing these gaps by the noise per market gives the number of markets T_1 at which the gap equals one standard
  deviation of the noise. At τ = 1/16 it is between 10^5 and 5 × 10^7 for most profiles of n = 4, 5, 6. So at
  T = 10^6 the binding cut has not separated from its competitors, the bias would not halve between T = 10^4 and
  T = 10^6, and the first rule would print "inconsistent" for a reason that has nothing to do with the theorem.

Theorem 1 is a statement about T → ∞. It predicts the normal law only once the binding constraint has separated. The
note's Proposition 3 gives what holds before: neither F nor r can exceed its limit by more than a term of order 1/T.

## What was known when the amendment was written

In addition to the list above: the outputs `small_cases.txt` and `structure.txt` (committed), the gaps and T_1 of
every profile of n = 4, 5, 6 at τ = 1/16 and τ = 1, and two debugging runs of `approach_direct_test.py` with 100 ventures
per cell at T = 10^3 and 10^4, one at τ = 1 and one at τ = 1/4. No run at τ = 1/16 and no run at T ≥ 10^5 with
n ≥ 5 had been made.

## What changes

1. **A separation index, fixed in advance.** For each profile, T_1 is the largest (sd / gap)² over the competitors of
   the binding constraint at the limit game. When F_∞ < 1 the competitors are the best minimal balanced collection
   other than the binding cut (by a linear program over all collections), every two-group cut, and the bound F ≤ 1.
   When F_∞ = 1 they are all proper groups, each with its room under its target. The standard deviations come from
   2 × 10^5 seeded markets. The index is κ(n, k, T) = √(T / T_1). A cell is **separated** if κ ≥ 4.
2. **A second arm at τ = 1,** with the same grid: n = 4, 5, 6, every k, T = 10^4, 10^5, 10^6, with 2,000, 1,000 and
   400 ventures. Its gaps are larger, so most of its cells are separated at T = 10^6. The arm at τ = 1/16 is run
   exactly as first registered.
3. **Two verdicts are reported for each arm, at T = 10^6.**
   - *The original rule,* exactly as written above, for every cell.
   - *The amended rule.* A separated cell is judged as before: "pass" if |z| ≤ 3.5 and the ratio of standard
     deviations lies in [0.88, 1.12], for r and for F, and "inconsistent" otherwise. A cell that is not separated is
     judged by the one-sided check of Proposition 3: the mean of √T (r - r_∞) is at most its predicted mean plus 3.5
     standard errors, and the mean of √T (F - F_∞) is at most 3.5 standard errors. It passes or fails that check.
   - *Overall, amended:* "consistent" if every separated cell passes and every other cell passes the one-sided check.
     Otherwise "inconsistent", and the cause is searched for as an error in the code or in the theorem.
4. **Reading.** A cell that is not separated does not test the normal law of Theorem 1. The amended rule says so in
   advance, cell by cell, from quantities of the limit game. Both verdicts are printed, so a reader can see what the
   first rule gives.

## Seeds

Arm τ = 1/16: ventures [20261116, 5, n, T, chunk], predictions [20261116, 6, n, k], separation [20261116, 10, n, k].
Arm τ = 1: ventures [20261116, 8, n, T, chunk], predictions [20261116, 9, n, k], separation [20261116, 11, n, k].

---

# Amendment 2, 16 November 2026: a planned run for a desktop computer (C5), registered before it is run

## What was known when this was written

Everything above, and the first results of C1, C2, C3 and of the arm τ = 1/16 of C4. In that arm the nine separated
cells passed, the nine others passed the one-sided check, and their bias shrank as κ grew. The arm τ = 1 had not
finished. No venture with T above 10^6 had been simulated.

## C5. The arm τ = 1/16 continued to T = 10^7 and 10^8

- **Why.** At τ = 1/16 and T = 10^6 only the profiles with k = 0, n - 1 and n are separated. With a hundred times
  more markets most of the others are. This tests the normal law of Theorem 1 at the noise level of the stored
  simulations, in the profiles where it could not be tested here.
- **Cells:** n = 4, 5, 6, every k, T = 10^7 and 10^8, 400 ventures per (n, T), τ = 1/16. Seeds
  [20261116, 12, n, T, chunk] with chunks of 10 ventures. Predictions and separation as in the arm τ = 1/16.
- **Command:**
  `cd ""; python paper1a\results\fixed-n-approach\repro.py run direct_long 24`
- **Expected runtime:** about one to two hours on 24 cores. The run is resumable: finished chunks are appended to
  `direct_test_long_chunks.jsonl`, and the same command continues after an interruption.
- **Decision, at T = 10^8, by the amended rule of Amendment 1 only:** a cell with κ ≥ 4 passes if |z| ≤ 3.5 and the
  ratio of standard deviations lies in [0.88, 1.12], for r and for F. A cell with κ < 4 is judged by the one-sided
  check. Overall "consistent" if every separated cell passes and every other cell passes the one-sided check.
  The script also prints the verdict of the first rule, which compares T = 10^8 with T = 10^7 here. It is not used.
- **Expected separation at T = 10^8,** from the T_1 already computed: κ is at least 4 in every cell except n = 6 with
  k = 2 (about 1.4) and k = 3 (about 3.7).
- **Status:** not run. Nothing in the note depends on it.
