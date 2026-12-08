# Pre-registration: the cut-and-cover formula against the stored simulations (the study, approach and approach)

Written and committed before `jointregime_stored.py` was run on any stored venture.

## What is tested

The note a working note states, for a venture with heavy class H and light class Lt:

- **The bound (Proposition 4).** F ≤ F̂ = min{1, (M_Lt + M_H)/(d(H) + M_Lt)} in every venture. Here
  c(S) = x*(S) − v(S) is the isolation cost of S at the market split, f(A) = c(N∖A) is the pivot cost of A,
  M_Q = min over fractional partitions π of Q of Σ_A π_A f(A), and d(H) = p(H) − x*(H).
- **Exactness (Theorem 2).** F = F̂ when the venture is close enough to its limit game.
- **The law of the mean (Theorem 3).** With δ_Q = f(Q) − M_Q ≥ 0 the cover deficit of Q, and with the limit
  quantities of the profile (k heavy members),

      lin = √T · A_k · [(1 − F_∞) δ_Lt + δ_H] / T,   A_k = L̄ / (2 Π̄ (d̄(H) + c̄(k))),

  the mean of m = √T (r_∞ − r) equals the mean of lin up to terms of order T^(−1/2).

## What had been seen before this file was written

- The cell means of m in Section 8.2 of a working note, for all 29 cells, including n = 30 and 40.
- The fitted values quoted in the prompt.
- Fresh ventures of my own (seeds outside the stored ones): the formula against the budget by linear program at
  n = 4 to 10 (`jointregime_exactness.py`, and scratch runs at n = 10 with θ = 10, 100, 800, 1600). There F̂ was exact for
  1 ≤ k ≤ n − 3 at θ ≥ 100, mostly not exact at θ = 10, and not exact for k ≥ n − 2. At n = 10 the mean of lin was
  3.9 to 4.3 on profiles with k ≤ 7, against a simulated m of 3.8 to 4.2.
- One scratch computation of cover deficits at n = 20 to 40 with fresh seeds, without any budget.
- **Not seen:** any stored venture regenerated from its seed, any value of F̂, δ or lin on a stored venture, and any
  comparison of the formula with a budget at n > 10.

## Data

All 755 completed lines of `verify_tightness_light_pilot.jsonl`, `verify_tightness_light_core.jsonl` and
`verify_tightness_light_ext.jsonl`. Each venture is regenerated from its seed [20261012, 14, n, θ, rep] exactly as
`verify_tightness_light.draw` does. A venture enters only if the regenerated weights equal the stored ones and the
regenerated V, Π and L agree with the stored ones to a relative 10^(−9). Ventures that fail this are counted and
listed. Ventures in which a class has more than 26 members are not computed here and are listed.

## Statistics, per venture

- e = F̂ − F_stored, with F̂ computed for the heavy class H only (no search over other groups).
- m = √T (r_∞(k) − r_stored), lin as above when 1 ≤ k ≤ n − 1 and F_∞(k) < 1, and lin = 0 otherwise.
- "Central" ventures: 1 ≤ k ≤ n − 3.

## Comparisons and decision rules (fixed cut-offs)

- **P1, the bound.** Every venture must have e ≥ −10^(−5). (The stored budgets carry a separation tolerance of
  10^(−7) V.) One venture with e < −10^(−5) means: Proposition 4 is wrong, or the regeneration is. It is then examined
  and reported, and the proof is rechecked before anything else.
- **P2, exactness.** A venture is exact if |e| ≤ 10^(−5). Reported for every cell, for all ventures and for the
  central ones. Verdict for each n, on the central ventures with θ ≥ 100 pooled: share ≥ 0.90, "the stored range
  θ ≥ 100 lies inside the regime of the exact formula"; share in [0.50, 0.90), "partly"; share < 0.50, "outside".
  Expectation: inside for n = 10. For n ≥ 15 I have no computation and expect "inside" or "partly". For θ ≤ 50 the
  shares are reported with no verdict. Expectation there: low at θ = 10.
- **P3, the law of the mean.** For every cell with θ ≥ 100, on its central ventures: D = mean of (m − lin) with its
  standard error, and the ratio of the mean of lin to the mean of m. A cell passes if |D| ≤ 3 standard errors or
  |D| ≤ 0.10 times the cell mean of m. Verdict: "the law reproduces the stored plateau" if at most one cell with
  θ ≥ 100 fails; "partly" if two or three fail; "does not" otherwise. The non-central ventures are reported
  separately with no verdict.
- **P4, the distribution (descriptive, no verdict).** For each n, on the central ventures with θ ≥ 100: the
  correlation of m with lin, the standard deviation of m, and the standard deviation of m − lin. Also the mean of
  √T (r_∞ − r_cut), where r_cut uses the ratio of the cut {H, Lt} alone. The theory says this last mean is of order
  T^(−1/2).

Every cell is reported, whatever the verdicts.

## Run

    python paper1a/code/checks/jointregime_stored.py 4

Output: `stored_ventures.jsonl` (one line per venture), `stored.txt`, `stored.json`. Deterministic: no random draw
beyond the regeneration of the stored ventures.

## Added before the run (same commit)

- A dry run `python paper1a/code/checks/jointregime_stored.py 4 --dry` on eight fresh ventures (rep ≥ 1000, no stored value
  read) gave the timing only.
- The class sizes of the stored ventures at n = 30 and 40 were read from the stored weights (no outcome was read):
  two ventures at n = 40 have a class of 27 or 28 members and will be listed as not computed.
