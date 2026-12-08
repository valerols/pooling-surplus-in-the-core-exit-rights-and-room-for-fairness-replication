# Replication package for "Pooling Surplus in the Core: Exit Rights and Room for Fairness"

Valer Olimpiu Șuteu. Package release v1.0, tracing version wp-draft-2026-12-08d of the working paper.

This file follows the README template of the Social Science Data Editors
(https://social-science-data-editors.github.io/template_README/), in its order. Its tables are written by
`paper1a/replication/make_trace.py` from `paper1a/replication/manifest.toml`, so they agree with what the master
script runs.

**`README.pdf` has two parts.** Part I is the file `README.md` of the package, typeset: what the package holds and
how to run it. Its pages are numbered in roman (i, ii, ...). Part II follows it in the same PDF, numbered from 1, and
is
the computational record of the paper: the algorithms, what was computed and why, how each number was obtained
and checked, the counts of planned, completed and failed instances, what is certified, the limits, the scan of
random games and the sources of the figures, with their tables and figures. It can be read without the paper. The
paper cites it as "Appendix R2 of the replication package's README", and it cites the paper by theorem and section
number (Section 13).

## Start here

**What the paper asks.** People pool resources in a coalition, such as an energy community, and share the
surplus. Any group of members may leave if it would do better alone. The paper asks how much of the surplus can be
divided by need, and not by what each member contributes, before some group prefers to leave. It calls that share
the *fairness budget* and writes it $F$. It is a number between 0 and 1.

**What a reader of this package needs to know of the theory.** The paper proves bounds on $F$. The main one is
$F \le 2\Pi/L$. Here $\Pi$, the *pivotal surplus*, measures how much freedom the stable divisions leave, and $L$ is
the distance between the division by need and a stable division. In words, the budget is small unless the stable
divisions leave much freedom compared with how far division by need lies from them. In large coalitions with many
markets the budget is of order $1/n$ for $n$ members. Whether it is zero or positive depends on the number of
markets $T$ through $\theta = T/n^{3/2}$. Nothing more is needed to follow this document. Part II repeats each
definition where it uses it.

**What the computations are for.** They draw random games and compute $F$ exactly, to illustrate the theorems
and to check steps of proofs. A few proofs have a step that is itself a computation, certified with rigorous error
bounds (Section 5.3).

**If you have five minutes**, run the smoke mode of Section 6. It regenerates the numbers that are formatted from
saved records and compares them with the files the paper reads.

**If you have ten minutes**, run the quick mode. It regenerates every generated number and the data of every
figure and table. With `--figures`, and LaTeX installed, it also compiles the figures and tables (Section 6).

**If you want to understand a number of the paper**, find its figure or table in Section 7 by the number the PDF
prints ("Figure 9", "Table R4"), or search its value in `paper1a/replication/trace/numbers.csv`. Then read the entry
of its computation in Part II, Appendix R2.

**Numbers and labels.** The PDF of the paper prints a number for each figure. The scripts, the trace tables and the
LaTeX sources name the same figure by its LaTeX label, such as `fig:band`, and the package names the script that makes
its numbers by an item identifier (Section 5.1). Wherever this package names a figure, a table, a section or a result,
it gives both, for example "Figure 11 (`fig:band`), item `fig-band`" here, and "Theorem 5 (thm:band)" in the heads of the
scripts, in the records and in their notes. The numbers are those of version wp-draft-2026-12-08d of the working paper,
which this release traces (Section 7 says more).

**If you want to redo a long computation from its seeds**, Section 5.2 gives the command for each saved record.

## 1. Overview

The paper "Pooling Surplus in the Core: Exit Rights and Room for Fairness" is a theory paper. It uses no data. Its computations do three things. They simulate
random games to illustrate theorems. They check steps of proofs numerically. And for a few propositions they are a
step of the proof (Section 5.3).

This package holds the code and the saved records behind every number, figure and table that the paper generates,
in the main text and in the appendices:

- 46 items, each a script that writes one group of printed numbers, with 2253 generated values, of
  which the paper and Part II print 1873;
- 51 figures and tables;
- 237 record entries (files and folders) in `paper1a/results/`.

One master script, `run_all.py`, regenerates everything. In its quick mode it starts from the
saved records and must reproduce every generated file byte for byte, in about 6 minutes on four
cores. In its full mode four items also redo their own simulations from their seeds.

The folders keep the paths of the author's research repository, so that the scripts run unchanged and every file
name printed in the paper is the same name here.

| Folder | What it holds |
|---------|------------------------------------|
| `paper1a/code/` | The scripts (264 files, counted together with those of `lib/`). `paper1a/code/checks/` holds the numerical checks of proofs and the certificates, `paper1a/code/sims/` the simulations of the tightness study |
| `lib/` | The library the scripts import: the game, the exact separation oracle, the fairness budget |
| `paper1a/results/` | The saved records (1140 files), as committed. `INDEX.md` there grades each as authoritative, diagnostic, superseded or test |
| `paper1a/theory/` | The generated macro files (`*-data.tex`) that the paper reads, the LaTeX files that draw its figures and tables (`fig-*.tex`, `tab-*.tex`), and the LaTeX text of Part II (the files listed in Section 13). The sections and proofs of the paper are not in the package: a figure or table typeset inside a section of the paper is named in Section 7 by that section's file, which is not here |
| `paper1a/cited/` | The two files the figures need from outside `paper1a/theory/`: the style file and the values of Section 2.3 |
| `paper1a/replication/` | The master script, the manifest, the trace tables and the checks of the package |

## 2. Data availability and provenance statements

### 2.1 Statement about rights

The author has legitimate access to, and permission to use and to redistribute, everything in this package. All
code and all records were written or produced by the author.

### 2.2 Summary of availability

No external data are used. All records in the package are outputs of the package's own code, from seeds stated in
the code. They are publicly available here without restriction.

### 2.3 Details on each source

| Source | Files | Provided | Note |
|------------|------------|------|------------------------------|
| Simulated and computed records of this paper | `paper1a/results/` | Yes | Written by the scripts of `paper1a/code/` |
| Twelve values printed in panel (b) of Figure 1 (`fig:intro-room`) | `paper1a/cited/energy-keyfig-data.tex` | Yes, as copied | Copied from the author's working paper "Room for Fairness in Energy Communities: The Fairness Budget in Household Data from Three Cities" (2026). They are observed values computed there from public household data. They are an illustration in this paper, not a test of its theory, and they are not recomputed here. No household-level datum is in this package |

The figure files refer in two places to results of the author's companion papers, which are not part of this
package. `paper1a/replication/figures.tex`, which compiles the figures and tables alone, carries the number of every
result, section and work that they cite, as the paper prints it, so they compile here without the text of the paper
and print the same references.

## 3. Dataset list

There are no input data sets. The records are outputs. `paper1a/replication/trace/records.csv` lists every record
entry with the items that read or write it, the documentation in its folder and the commands its runs recorded.

## 4. Computational requirements

### 4.1 Software

- Python 3.13 (3.11 or later is needed, for `tomllib`).
- The packages of `requirements.txt`, pinned to the versions of the run that checked this release: numpy 2.5.5,
  scipy 1.18.1, highspy 1.16.0 (the HiGHS solver, for every linear and mixed-integer program), mpmath 1.3.0,
  sympy 1.14.0, python-flint 0.9.0 (Arb ball arithmetic, for the certificates) and pandas 3.1.2. matplotlib draws
  one diagnostic picture and is not pinned (that run used 3.10). The log of each run in `paper1a/replication/runs/`
  records the versions it used.
- LaTeX (optional, to draw the figures): TeX Live 2023 or later with pgfplots, the Libertine fonts and booktabs.
- No proprietary software.

From the top folder of the package, create a virtual environment, install the packages and activate it:

```
python -m venv venv
venv/bin/pip install -r requirements.txt        (Windows: venv\Scripts\pip install -r requirements.txt)
source venv/bin/activate                        (Windows: venv\Scripts\activate)
```

To check that the copy is complete and unchanged, compare every file with its SHA-256 in `MANIFEST.sha256`:

```
python paper1a/replication/check_package.py --manifest
```

It prints the number of files checked and every file that is missing or differs, and exits with status 0 only if
none does.

### 4.2 Randomness

Every random draw uses `numpy.random.default_rng` with a seed list that starts with a master seed written in the
script. Section 5.1 lists the master seeds per item. No script draws without a seed.

### 4.3 Hardware and run times

The run that checked this release used a Linux container with 4 cores and 15 GB of memory. Its log is in
`paper1a/replication/runs/`. The smoke mode took under a minute and
the quick mode 6 minutes, in a fresh copy of the package.

The full mode differs from the quick mode in four items, which redo their own simulations
(`num-three-way`, `num-mirror-het`, `num-mixture`, `num-nongauss`). On the 4-core container `num-three-way` took 34
minutes alone and gave its generated file byte for byte, and `num-mirror-het` and `num-mixture` took about 14
minutes each.

Both modes were also run on a Windows desktop with 24 logical cores and Python 3.12 (logs in
`paper1a/replication/runs/`). The quick mode took 7 minutes and the full mode 106 minutes, of which `num-three-way`
took 46 and `num-nongauss` 18. Every generated file was reproduced byte for byte in both modes, line endings set
aside. Those logs mark some items as not ok, for reasons that were then fixed in the master script and do not
concern the results. Two items, `num-gn` and `num-tightsim`, stopped because the Windows console could not print a
character of their output; the master script now makes them print UTF-8, and the rerun of `num-tightsim` after the
fix is logged there and passed. Two records differed only in the direction of the slashes of a stored path, which
the comparison now sets aside. Two records, `tightness_sim_test.json` in both modes and `three_way.json` in the full
mode, differed in the last of the 17 digits of one floating-point number (for example 0.8642045719700837 against
0.8642045719700839), a relative difference of about 1e-16, which the comparison of Section 6 now accepts.

The long simulations behind the saved records were run on that desktop computer. The largest, the scan of random
games, took about 390 core-hours. They are not rerun by the master script (Section 5.2).

## 5. Description of programs

### 5.1 Items

An item is a script that writes one generated file of the paper. Each item has a permanent identifier (`num-...`),
which is never reused. Each figure and table also has an identifier of its own, made from its LaTeX label
(`fig-band` for `fig:band`): its caption ends with it ("Package item fig-band"), and Section 7 gives, for each
figure and table, the items behind its numbers. The tier says what the quick command does: a smoke item only formats
saved records (seconds), a quick item recomputes. The master seeds are those of the item's own script: for an item
that formats a saved record, the seed of its own resampling (a bootstrap, for example), while the seeds of the
simulation behind the record are in its row of Section 5.2 and in its entry in Part II. Where the last column speaks
of a pre-registered comparison, the plan is saved in the record folder (`PREREGISTRATION.md`), and
Part II, Appendix R5, reports the comparison with its amendments.

| Item: the figures and tables it draws numbers for | Script (in `paper1a/code/`) | Tier | Quick, seconds | Full, seconds | Writes (in `paper1a/theory/`) | Master seeds | Kind of numbers |
|---------------|------------------------|------|------|------|---------------------|---------|------------------------|
| `num-comp-record`: Table R1, Table R2, Figure R6, Table R3 | `checks/computational_inventory.py` | smoke | < 5 |  | `comp-record-data.tex` | none | counts and statistics read from the records (no new computation) |
| `num-checks`: Table 8 | `make_checks_tex.py` | smoke | < 5 |  | `checks-data.tex` | none | computed (numerical checks of proofs, read from their records) |
| `num-intro-example`: Figure 2 | `make_intro_example.py` | smoke | < 5 |  | `intro-example-data.tex` | none | certified (exact rational arithmetic) |
| `num-index-fig-scatter`: Figure 10 | `checks/index_fig_scatter.py` | smoke | < 5 |  | `index-fig-scatter-data.tex` | none | computed (exact rational arithmetic on recorded random games) |
| `num-small`: Table R5, Figure R10 | `small_communities.py` | quick | 66 |  | `small-data.tex` | 20261018 | computed (linear programs on enumerated and seeded small games) |
| `num-statics`: Figure R3 | `make_statics_tex.py` | quick | 27 |  | `statics-data.tex` | 20261019 | estimated (means of computed budgets over seeded random games) |
| `num-phasemap`: Figure R5 | `make_phase_map.py` | quick | 17 |  | `phasemap-data.tex` | 20261019 | estimated (means of computed budgets over seeded random games) |
| `num-fig-regimes`: Figure 13 | `fig_regimes.py` | quick | 12 |  | `fig-regimes-data.tex` | 20261012 | estimated (Monte Carlo means) |
| `num-threshold`: Figure 8, Figure 9, Table 4, Figure 11, Figure 14, Figure 15, Figure 16, Figure R1, Figure R8, Figure R9, Figure R15 | `make_threshold_tex.py` | quick | 5 |  | `generated/bracket-bounds.tex`, `threshold-data.tex` | 20261018 | computed on seeded random games; the two constants drawn as lines are certified elsewhere (num-bracket-cert, num-thresholdproof) and copied |
| `num-scan`: Table R4 | `scan_appendix_table.py` | smoke | < 5 |  | `scan-data.tex`, `scan-table.tex` | 20261117 | estimated (shares and medians over seeded random games, with bootstrap standard errors) |
| `num-locate` | `make_locate_tex.py` | smoke | < 5 |  | `locate-data.tex` | none | fitted (a logistic fit to computed shares) and computed shares |
| `num-census`: Figure R1, Table R9 | `make_census_tex.py` | smoke | < 5 |  | `census-data.tex` | none | computed (counts over solved games) |
| `num-bracket` | `checks/check_bracket.py` | smoke | < 5 |  | `bracket-data.tex` | none | computed (quadrature, floating point) |
| `num-bracket-cert`: Figure R9 | `checks/certify_bracket.py` | quick | 14 |  | `bracket-cert-data.tex` | none | certified (ball arithmetic, python-flint) |
| `num-three-way`: Figure 16 | `checks/check_three_way.py` | smoke | < 5 | 2040 | `three-way-data.tex` | 20261019 | computed (quadrature) with an estimated cross-check (Monte Carlo) |
| `num-thresholdproof`: Table 7 | `make_thresholdproof_tex.py` | smoke | < 5 |  | `thresholdproof-data.tex` | none | certified constants (ball arithmetic) and computed checks, read from their records |
| `num-anyshape` | `make_anyshape_tex.py` | smoke | < 5 |  | `anyshape-data.tex` | none | computed and estimated checks, read from their records |
| `num-variances` | `make_variances_tex.py` | smoke | < 5 |  | `variances-data.tex` | none | computed in floating point, read from its record |
| `num-variance-infimum`: Table 1 | `make_variance_infimum_tex.py` | smoke | < 5 |  | `variance-infimum-data.tex` | none | certified (ball arithmetic, python-flint) and computed checks, read from their records |
| `num-rates` | `make_rates_tex.py` | smoke | < 5 |  | `rates-data.tex` | none | computed in floating point, read from its record |
| `num-mirror-het`: Table R7 | `checks/check_mirror_het.py` | smoke | < 5 | 837 | `mirror-het-data.tex` | 20261019 | estimated (Monte Carlo, with standard errors) |
| `num-mixture`: Table R7 | `checks/check_mixture.py` | smoke | < 5 | 782 | `mixture-data.tex` | 20261019 | estimated (Monte Carlo, with standard errors) and computed (quadrature) |
| `num-nongauss`: Table R7, Table R8 | `checks/check_nongauss.py` | smoke | < 5 | 800 | `nongauss-data.tex` | 20261019 | estimated (Monte Carlo, with standard errors) |
| `num-dependence`: Figure R4 | `checks/check_blocks.py` | quick | 25 |  | `dependence-data.tex` | 20261019 | estimated (Monte Carlo) |
| `num-glove-floor`: Figure 14 | `checks/check_glove_floor.py` | quick | 95 |  | `glove-floor-data.tex` | 20261019 | estimated (Monte Carlo) |
| `num-gn`: Table 4, Figure R13 | `checks/check_gn_closed_form.py` | quick | 12 |  | `gn-data.tex` | 20261102 | computed (closed form in high precision, mpmath, and linear programs) |
| `num-tightsim`: Table 4, Figure R12, Figure R13, Figure R14 | `checks/analyze_tightness_sim.py` | quick | 11 |  | `tightsim-data.tex` | 20261029 | estimated (means over simulated games) and fitted (models of the tightness ratio) |
| `num-idecay`: Figure R7 | `checks/make_idecay.py` | quick | 10 |  | `idecay-data.tex` | 20261105 | computed on recorded simulated games, with bootstrap intervals |
| `num-pivotlimit` | `checks/make_pivotlimit_tex.py` | smoke | < 5 |  | `pivotlimit-data.tex` | none | estimated (Monte Carlo), read from its record |
| `num-general` | `make_general_tex.py` | smoke | < 5 |  | `general-data.tex` | none | estimated and computed checks, read from their records |
| `num-general-thresholds` | `checks/make_general_thresholds_tex.py` | smoke | < 5 |  | `general-thresholds-data.tex` | none | computed (floating point, no seed) |
| `num-exit-costs` | `checks/make_exit_costs_tex.py` | smoke | < 5 |  | `exit-costs-data.tex` | none | computed and estimated checks, read from their records |
| `num-welfare-levels` | `make_welfare_levels_tex.py` | smoke | < 5 |  | `welfare-levels-data.tex` | none | computed and estimated, read from the records of a pre-registered comparison |
| `num-welfare-share` | `make_welfare_share_tex.py` | smoke | < 5 |  | `welfare-share-data.tex` | none | certified (ball arithmetic, checked against the record of an independent computation) |
| `num-welfare-frontier`: Figure 4 | `make_welfare_frontier_tex.py` | smoke | < 5 |  | `welfare-frontier-data.tex` | none | certified (exact rational arithmetic) |
| `num-exactness` | `make_exactness_tex.py` | smoke | < 5 |  | `exactness-data.tex` | none | computed and estimated, read from the record of a check script |
| `num-exactness-ties` | `make_exactness_ties_tex.py` | smoke | < 5 |  | `exactness-ties-data.tex` | none | certified, computed and estimated, read from the record of a check script |
| `num-variances-inexact` | `make_variances_inexact_tex.py` | smoke | < 5 |  | `variances-inexact-data.tex` | none | computed and estimated, read from the record of a check script |
| `num-headroom` | `make_headroom_tex.py` | smoke | < 5 |  | `headroom-data.tex` | none | computed and estimated, read from the record of a check script |
| `num-headroom-sorted` | `make_headroom_sorted_tex.py` | smoke | < 5 |  | `headroom-sorted-data.tex` | none | computed and estimated, read from the record of a check script and of its recheck |
| `num-size-binding` | `make_size_binding_tex.py` | smoke | < 5 |  | `size-binding-data.tex` | none | certified, computed and estimated, read from the record of a check script and of its recheck |
| `num-cover-pairs` | `make_cover_pairs_tex.py` | smoke | < 5 |  | `cover-pairs-data.tex` | none | certified bound (ball arithmetic) and computed checks, read from their records |
| `num-approach`: Table R6 | `make_approach_tex.py` | smoke | < 5 |  | `approach-data.tex` | none | computed and estimated, read from the records of pre-registered comparisons |
| `num-certificates`: Table 4, Table 10, Table 11, Figure R11 | `make_certificates_tex.py` | smoke | < 5 |  | `certificates-data.tex` | none | certified (ball arithmetic) and estimated checks, read from their records |
| `num-plateau` | `make_plateau_tex.py` | smoke | < 5 |  | `plateau-data.tex` | none | computed (double precision) and certified (ball arithmetic), read from their records |
| `num-fig-replica`: Figure 12 | `make_fig_replica.py` | quick | 14 |  | `fig-replica-data.tex` | none | certified (exact rational arithmetic) |

The vocabulary of the last column is that of the paper's Appendix A. Certified: enclosed with rigorous error
control. Computed: from an exact formula or program, in floating point, without a rigorous error bound. Estimated:
from simulations, with a Monte Carlo standard error. Fitted: a form fitted to computed or simulated values.

### 5.2 The saved records, and how each was computed

`paper1a/results/` holds 237 record entries. 121 of them are read or written by an item.
The others are diagnostics, rechecks and earlier runs. They are kept and graded in `results/INDEX.md`, not removed,
so that nothing is left out to make a result look better.

97 records are read by an item and written by none. They are the computations behind the paper's
numbers that the master script does not repeat, most of them long. The table gives, for each, the scripts, the
commands and where each command is documented. It is `paper1a/replication/records.toml`, and the checks require a
row for every such record.

- For 32 records the command was written into the record by the run itself, or is in the README or the
  `repro.py` of the record folder, with its run time.
- For 15 recheck records, each an independent recheck (a recomputation of a result with code written
  apart from the code that first computed it), the scripts are kept in the record folder and are run one by one.
- For 48 records the command is the usage line at the head of the script. The seeds are fixed in the
  script, so a rerun draws the same games. The arguments of the committed run are not stored in the record itself.
- For 2 records no command line is recorded. The table says what is known.

The older records do not store software versions, and Part II says so where it uses them.
A rerun gives the same draws. Budgets agree up to the solver tolerances stated in Part II, Appendix R2.

Where each command is run: a command that names a path starting with `paper1a/` is run from the top folder of the
package. A command of a record whose scripts are kept in its record folder (the column "Where the command is
documented" says so) is run from that folder, `paper1a/results/<folder>/`. Every other command is run from
`paper1a/code/`. A `repro.py` takes the step to run as its argument, and its head lists the steps
(`python paper1a/results/<folder>/repro.py` alone prints the usage and stops).

| Record (in `paper1a/results/`) | Scripts | Commands | Where the command is documented | Solver hours of the saved run |
|------------------|---------------------|------------------------------|---------------|------|
| `annealed_total.json` | `checks/annealed_total.py` | `python checks/annealed_total.py --out ../results/annealed_total.json` | the usage line at the head of the script |  |
| `approach-review/` | `results/approach-review/review_checks.py` | `python paper1a/results/approach-review/review_checks.py` | the scripts kept in the record folder |  |
| `check_proofs.json` | `check_proofs.py` | `python check_proofs.py` | the usage line at the head of the script |  |
| `copartition_unequal.json` | `checks/copartition_unequal.py` | `python checks/copartition_unequal.py` | the usage line at the head of the script |  |
| `gauss-recheck-g5g7/` | `results/gauss-recheck-g5g7/recheck_lemma2.py`, `results/gauss-recheck-g5g7/recheck_limit_game.py`, `results/gauss-recheck-g5g7/recheck_propN.py`, `results/gauss-recheck-g5g7/recheck_rates.py`, `results/gauss-recheck-g5g7/recheck_sim.py` | `python paper1a/results/gauss-recheck-g5g7/recheck_lemma2.py`; `python paper1a/results/gauss-recheck-g5g7/recheck_limit_game.py`; `python paper1a/results/gauss-recheck-g5g7/recheck_propN.py`; `python paper1a/results/gauss-recheck-g5g7/recheck_rates.py`; `python paper1a/results/gauss-recheck-g5g7/recheck_sim.py` | the scripts kept in the record folder |  |
| `gauss-universality/` | `results/gauss-universality/g4_partA_recheck.py`, `results/gauss-universality/g4_threshold_check.py`, `results/gauss-universality/g5_lemma2_random.py`, `results/gauss-universality/g5_limit_game.py`, `results/gauss-universality/g5_rate_check.py`, `results/gauss-universality/g7_compare_sim.py`, `results/gauss-universality/g7_limit_game.py` | `python paper1a/results/gauss-universality/g4_partA_recheck.py`; `python paper1a/results/gauss-universality/g4_threshold_check.py`; `python paper1a/results/gauss-universality/g5_lemma2_random.py`; `python paper1a/results/gauss-universality/g5_limit_game.py`; `python paper1a/results/gauss-universality/g5_rate_check.py`; `python paper1a/results/gauss-universality/g7_compare_sim.py`; `python paper1a/results/gauss-universality/g7_limit_game.py` | the scripts kept in the record folder |  |
| `glove_scan.jsonl` | `glove_rerun.py`, `glove_scan.py` | `python glove_scan.py`; `python glove_rerun.py` | the usage line at the head of the script | 390.3 |
| `gn_certified.json` | `checks/certify_gn.py` | `python checks/certify_gn.py` | written into the record by the run |  |
| `kway_independent.json` | `checks/kway_independent.py` | `python checks/kway_independent.py` | the usage line at the head of the script |  |
| `linear_bound_certified.json` | `checks/certify_linear_bound.py` | `python checks/certify_linear_bound.py` | the usage line at the head of the script |  |
| `lower_band_check.jsonl` | `lower_band_check.py` | `python lower_band_check.py` | the usage line at the head of the script |  |
| `density.json` | `checks/check_density.py` | `python checks/check_density.py` | the usage line at the head of the script |  |
| `tightness-light-n40-theta100/` | `results/tightness-light-n40-theta100/repro.py` | `python paper1a/results/tightness-light-n40-theta100/repro.py` | the README or `repro.py` of the record folder |  |
| `tightness-pivot-certificate-recheck/` | `results/tightness-pivot-certificate-recheck/k_scan.py`, `results/tightness-pivot-certificate-recheck/lemma3_cov.py`, `results/tightness-pivot-certificate-recheck/lemma5_mc.py`, `results/tightness-pivot-certificate-recheck/my_quad.py`, `results/tightness-pivot-certificate-recheck/prop1_test.py`, `results/tightness-pivot-certificate-recheck/repairs_apply_check.py` | `python paper1a/results/tightness-pivot-certificate-recheck/k_scan.py`; `python paper1a/results/tightness-pivot-certificate-recheck/lemma3_cov.py`; `python paper1a/results/tightness-pivot-certificate-recheck/lemma5_mc.py`; `python paper1a/results/tightness-pivot-certificate-recheck/my_quad.py`; `python paper1a/results/tightness-pivot-certificate-recheck/prop1_test.py`; `python paper1a/results/tightness-pivot-certificate-recheck/repairs_apply_check.py` | the scripts kept in the record folder |  |
| `tightness-pivot-certified/` | `checks/pivotfloor_certify.py` | `python checks/pivotfloor_certify.py --procs 3` | written into the record by the run |  |
| `tightness-pivot-sharpened/` | `checks/pivotfloor_sharpen.py`, `checks/pivotfloor_sharpen_sim.py` | `python checks/pivotfloor_sharpen.py fixed --procs 3`; `python checks/pivotfloor_sharpen.py random --procs 3`; `python checks/pivotfloor_sharpen_sim.py fixed 100`; `python checks/pivotfloor_sharpen_sim.py random 300` | written into the record by the run |  |
| `tightness/` | `results/tightness/repro.py` | `python paper1a/results/tightness/repro.py` | the README or `repro.py` of the record folder |  |
| `tightness-usable-constants/` | `checks/usable_core.py`, `checks/usable_cut.py`, `checks/usable_truth.py` | `python checks/usable_truth.py run`; `python checks/usable_truth.py summary`; `python checks/usable_cut.py --all` | the README or `repro.py` of the record folder |  |
| `tightness-usable-constants-recheck/` | `results/tightness-usable-constants-recheck/a_thm2_prop4.py` | `python paper1a/results/tightness-usable-constants-recheck/a_thm2_prop4.py` | the scripts kept in the record folder |  |
| `tightness_n25_theta400_evaluation.json` | `checks/predict_tightness_n25_theta400.py` | `python checks/predict_tightness_n25_theta400.py --evaluate` | the usage line at the head of the script |  |
| `tightness_n25_theta400_prediction.json` | `checks/predict_tightness_n25_theta400.py` | `python checks/predict_tightness_n25_theta400.py` | the usage line at the head of the script |  |
| `general-full-recheck/` | `results/general-full-recheck/fullcheck_budgets.py`, `results/general-full-recheck/fullcheck_common.py`, `results/general-full-recheck/fullcheck_identities.py`, `results/general-full-recheck/fullcheck_models.py`, `results/general-full-recheck/fullcheck_partB.py`, `results/general-full-recheck/fullcheck_pilimit.py`, `results/general-full-recheck/fullcheck_record.py`, `results/general-full-recheck/fullcheck_step3.py`, `results/general-full-recheck/fullcheck_summarize_budgets.py`, `results/general-full-recheck/fullcheck_thresholds_A.py`, `results/general-full-recheck/fullcheck_thresholds_D.py` | `python paper1a/results/general-full-recheck/fullcheck_budgets.py`; `python paper1a/results/general-full-recheck/fullcheck_common.py`; `python paper1a/results/general-full-recheck/fullcheck_identities.py`; `python paper1a/results/general-full-recheck/fullcheck_models.py`; `python paper1a/results/general-full-recheck/fullcheck_partB.py`; `python paper1a/results/general-full-recheck/fullcheck_pilimit.py`; `python paper1a/results/general-full-recheck/fullcheck_record.py`; `python paper1a/results/general-full-recheck/fullcheck_step3.py`; `python paper1a/results/general-full-recheck/fullcheck_summarize_budgets.py`; `python paper1a/results/general-full-recheck/fullcheck_thresholds_A.py`; `python paper1a/results/general-full-recheck/fullcheck_thresholds_D.py` | the scripts kept in the record folder |  |
| `general/` | `results/general/repro.py` | `python paper1a/results/general/repro.py` | the README or `repro.py` of the record folder |  |
| `general-recheck/` | `results/general-recheck/recheck_exact_lemmas.py`, `results/general-recheck/recheck_sim_pilimit.py`, `results/general-recheck/recheck_section7.py` | `python paper1a/results/general-recheck/recheck_exact_lemmas.py`; `python paper1a/results/general-recheck/recheck_sim_pilimit.py`; `python paper1a/results/general-recheck/recheck_section7.py` | the scripts kept in the record folder |  |
| `fixed-n-approach/` | `results/fixed-n-approach/repro.py` | `python paper1a/results/fixed-n-approach/repro.py` | the README or `repro.py` of the record folder |  |
| `fixed-n-approach-recheck/` | `results/fixed-n-approach-recheck/recheck_boundary.py`, `results/fixed-n-approach-recheck/recheck_lemma_c.py`, `results/fixed-n-approach-recheck/recheck_sim.py`, `results/fixed-n-approach-recheck/recheck_structure.py` | `python recheck_structure.py`; `python recheck_lemma_c.py`; `python recheck_boundary.py`; `python recheck_sim.py run <n> <tau> <T> <N>, once for each file sim_n<n>_tau<tau>_T<T>.npz of the folder, with N the number of rows of the file (about 20 minutes in all on 4 cores)`; `python recheck_sim.py report` | the README or `repro.py` of the record folder |  |
| `joint-regime/` | `results/joint-regime/repro.py` | `python paper1a/results/joint-regime/repro.py` | the README or `repro.py` of the record folder |  |
| `joint-regime-recheck/` | `results/joint-regime-recheck/recheck_checks.py` | `python recheck_checks.py <part>, once for each part A to F (the head of the script says what each part checks)` | the README or `repro.py` of the record folder |  |
| `plateau-finite-lower/` | `checks/plateaulower_checks.py`, `checks/plateaulower_steps.py`, `results/plateau-finite-lower/certify_constants.py` | `python paper1a/results/plateau-finite-lower/certify_constants.py`; `python paper1a/code/checks/plateaulower_checks.py`; `python paper1a/code/checks/plateaulower_steps.py` | the README or `repro.py` of the record folder |  |
| `exit-costs/` | `results/exit-costs/repro.py` | `python paper1a/results/exit-costs/repro.py` | the README or `repro.py` of the record folder |  |
| `exit-costs-recheck/` | `results/exit-costs-recheck/repro.py` | `python paper1a/results/exit-costs-recheck/repro.py` | the README or `repro.py` of the record folder |  |
| `floored-exit-costs/` | `results/floored-exit-costs/repro.py` | `python paper1a/results/floored-exit-costs/repro.py` | the README or `repro.py` of the record folder |  |
| `floored-exit-costs-recheck/` | `results/floored-exit-costs-recheck/recheck_limit.py`, `results/floored-exit-costs-recheck/recheck_small.py`, `results/floored-exit-costs-recheck/recheck_thm5.py` | `python recheck_small.py recheck_small_out.json`; `python recheck_limit.py`; `python recheck_thm5.py recheck_thm5_out.json` | the README or `repro.py` of the record folder |  |
| `pivotlimit_pi_over_t.json` | `checks/check_pivotlimit_pi.py` | `python checks/check_pivotlimit_pi.py`; `python checks/check_pivotlimit_pi.py --aggregate` | the usage line at the head of the script |  |
| `sharp/` | `checks/sharp_certify_constants.py`, `checks/sharp_checks.py` | `python checks/sharp_certify_constants.py`; `python checks/sharp_checks.py` | the README or `repro.py` of the record folder |  |
| `thresholdproof-c4/` | `checks/fourway_certify.py`, `checks/fourway_checks.py`, `checks/fourway_frames.py`, `checks/fourway_s4_probe.py` | `python checks/fourway_certify.py`; `python checks/fourway_checks.py`; `python checks/fourway_frames.py`; `python checks/fourway_s4_probe.py` | the usage line at the head of the script |  |
| `thresholdproof-c4-recheck/` | `results/thresholdproof-c4-recheck/recheck_certify.py`, `results/thresholdproof-c4-recheck/recheck_gap.py`, `results/thresholdproof-c4-recheck/recheck_lib.py`, `results/thresholdproof-c4-recheck/recheck_probe.py` | `python paper1a/results/thresholdproof-c4-recheck/recheck_certify.py`; `python paper1a/results/thresholdproof-c4-recheck/recheck_gap.py`; `python paper1a/results/thresholdproof-c4-recheck/recheck_lib.py`; `python paper1a/results/thresholdproof-c4-recheck/recheck_probe.py` | the scripts kept in the record folder |  |
| `thresholdproof-second-moment/` | `checks/certify_covers.py`, `checks/covers_checks.py`, `checks/second_moment_probe.py` | `python checks/certify_covers.py`; `python checks/covers_checks.py`; `python checks/second_moment_probe.py 4 4 120`; `python checks/second_moment_probe.py 5 3 120` | the README or `repro.py` of the record folder |  |
| `thresholdproof-second-moment-recheck/` | `results/thresholdproof-second-moment-recheck/recheck_enclose_A7.py`, `results/thresholdproof-second-moment-recheck/recheck_pm.py`, `results/thresholdproof-second-moment-recheck/recheck_pm_alt.py`, `results/thresholdproof-second-moment-recheck/recheck_theta_k_upper.py` | `python paper1a/results/thresholdproof-second-moment-recheck/recheck_enclose_A7.py`; `python paper1a/results/thresholdproof-second-moment-recheck/recheck_pm.py`; `python paper1a/results/thresholdproof-second-moment-recheck/recheck_pm_alt.py`; `python paper1a/results/thresholdproof-second-moment-recheck/recheck_theta_k_upper.py` | the scripts kept in the record folder |  |
| `threshold-recheck/` | `results/threshold-recheck/recheck_covers.py`, `results/threshold-recheck/recheck_enclose.py`, `results/threshold-recheck/recheck_odd.py` | `python paper1a/results/threshold-recheck/recheck_covers.py`; `python paper1a/results/threshold-recheck/recheck_enclose.py`; `python paper1a/results/threshold-recheck/recheck_odd.py` | the scripts kept in the record folder |  |
| `anyshape/` | `checks/shapes_market_checks.py`, `checks/shapes_small_games.py` | `python checks/shapes_market_checks.py`; `python checks/shapes_small_games.py` | the usage line at the head of the script |  |
| `anyshape-recheck/` | `checks/recheck_shapes_dirichlet.py`, `checks/recheck_shapes_lattice.py`, `checks/recheck_shapes_moments.py` | `python checks/recheck_shapes_dirichlet.py`; `python checks/recheck_shapes_lattice.py`; `python checks/recheck_shapes_moments.py` | the usage line at the head of the script |  |
| `index-recheck-afar-n4/` | `results/index-recheck-afar-n4/repro.py` | `python paper1a/results/index-recheck-afar-n4/repro.py` | the README or `repro.py` of the record folder |  |
| `index-coverage-lumpsum/` | `results/index-coverage-lumpsum/repro.py` | `python paper1a/results/index-coverage-lumpsum/repro.py` | the README or `repro.py` of the record folder |  |
| `index-fig-competitors/` | `results/index-fig-competitors/repro.py` | `python paper1a/results/index-fig-competitors/repro.py` | the README or `repro.py` of the record folder |  |
| `index-menu/` | `results/index-menu/repro.py` | `python paper1a/results/index-menu/repro.py` | the README or `repro.py` of the record folder |  |
| `index-production-example/` | `results/index-production-example/repro.py` | `python paper1a/results/index-production-example/repro.py` | the README or `repro.py` of the record folder |  |
| `many-levels/` | `results/many-levels/repro.py` | `python paper1a/results/many-levels/repro.py` | the README or `repro.py` of the record folder |  |
| `many-levels-recheck/` | `results/many-levels-recheck/limit_game_recheck.py`, `results/many-levels-recheck/summarize.py` | `python limit_game_recheck.py cells.jsonl <specs>`; `python summarize.py cells.jsonl > summary.txt` | the README or `repro.py` of the record folder |  |
| `welfare-two-sided/` | `results/welfare-two-sided/repro.py` | `python paper1a/results/welfare-two-sided/repro.py` | the README or `repro.py` of the record folder |  |
| `welfare-two-sided-recheck/` | `results/welfare-two-sided-recheck/repro.py` | `python paper1a/results/welfare-two-sided-recheck/repro.py` | the README or `repro.py` of the record folder |  |
| `replication-recheck/` | `results/replication-recheck/recheck_replica.py` | `python paper1a/results/replication-recheck/recheck_replica.py` | the scripts kept in the record folder |  |
| `realized_energy_total.json.gz` | `checks/realized_energy_total.py` | `python checks/realized_energy_total.py --census ../results/threshold_census.jsonl --exact ../results/realized_energy_exact.json --out ../results/realized_energy_total.json.gz` | the usage line at the head of the script |  |
| `realized_gap.json` | `checks/realized_gap.py` | `python checks/realized_gap.py --out ../results/realized_gap.json` | the usage line at the head of the script |  |
| `second_moment_probe_k4.json` | `checks/second_moment_probe.py` | `python checks/second_moment_probe.py 4` | the usage line at the head of the script |  |
| `second_moment_probe_k5.json` | `checks/second_moment_probe.py` | `python checks/second_moment_probe.py 5` | the usage line at the head of the script |  |
| `threeway-infimum-certificate/` | `results/threeway-infimum-certificate/repro.py` | `python paper1a/results/threeway-infimum-certificate/repro.py` | the README or `repro.py` of the record folder |  |
| `threeway_constant_certified.json` | `checks/certify_threeway_constant.py` | `python checks/certify_threeway_constant.py` | the usage line at the head of the script |  |
| `threeway_infimum_certified.json` | `checks/certify_threeway_infimum.py` | `python checks/certify_threeway_infimum.py run 4` | the usage line at the head of the script |  |
| `threeway_ja_certified.json` | `checks/certify_threeway_ja.py` | `python checks/certify_threeway_ja.py` | the usage line at the head of the script |  |
| `threshold-census/` | `results/threshold-census/repro.py` | `python paper1a/results/threshold-census/repro.py` | the README or `repro.py` of the record folder |  |
| `threshold_census.jsonl` | `checks/threshold_census.py` | the arguments of the committed run are not recorded; the head of checks/threshold_census.py gives the usage and the record lines hold the seed of each instance | not recorded |  |
| `threshold_locate.jsonl` | `threshold_locate.py` | the arguments of the committed run are not recorded; the head of threshold_locate.py gives the usage and the record lines hold the seed of each instance | not recorded | 0.8 |
| `threshold_moments.jsonl` | `threshold_moments.py` | `python threshold_moments.py` | the usage line at the head of the script |  |
| `types-noise-sharp/` | `checks/types_noise_sharp_checks.py` | `python checks/types_noise_sharp_checks.py` | the usage line at the head of the script |  |
| `types-extensions-recheck/` | `results/types-extensions-recheck/recheck.py` | `python paper1a/results/types-extensions-recheck/recheck.py` | the scripts kept in the record folder |  |
| `types-extensions/` | `checks/types_extensions_checks.py` | `python checks/types_extensions_checks.py` | the usage line at the head of the script |  |
| `variance-infimum/` | `checks/certify_variance_infimum.py` | `python checks/certify_variance_infimum.py` | the usage line at the head of the script |  |
| `threshold-rate/` | `checks/threshold_rate_checks.py` | `python checks/threshold_rate_checks.py` | the usage line at the head of the script |  |
| `threshold-rates-recheck/` | `results/threshold-rates-recheck/recheck.py` | `python paper1a/results/threshold-rates-recheck/recheck.py` | the usage line at the head of the script |  |
| `threshold-rate-refinements/` | `checks/threshold_rate_refinements.py` | `python checks/threshold_rate_refinements.py` | the usage line at the head of the script |  |
| `threshold-rates-2-recheck/` | `results/threshold-rates-2-recheck/recheck.py` | `python paper1a/results/threshold-rates-2-recheck/recheck.py` | the usage line at the head of the script |  |
| `threshold-rates-2-recheck-second/` | `results/threshold-rates-2-recheck-second/recheck_s3.py` | `python paper1a/results/threshold-rates-2-recheck-second/recheck_s3.py paper1a/results/threshold-rates-2-recheck-second/recheck_s3.json` | the usage line at the head of the script |  |
| `verify_new_proofs.json` | `verify_new_proofs.py` | `python verify_new_proofs.py` | written into the record by the run |  |
| `verify_tightness_extended.jsonl` | `sims/verify_tightness.py` | `python sims/verify_tightness.py --extended` | the usage line at the head of the script | 5.1 |
| `verify_tightness_light_core.jsonl` | `sims/verify_tightness_light.py` | `python sims/verify_tightness_light.py --core` | the usage line at the head of the script | 308.4 |
| `verify_tightness_light_ext.jsonl` | `sims/verify_tightness_light.py` | `python sims/verify_tightness_light.py --ext` | the usage line at the head of the script | 126.1 |
| `verify_tightness_light_pilot.jsonl` | `sims/verify_tightness_light.py` | `python sims/verify_tightness_light.py --pilot` | the usage line at the head of the script | 0.1 |
| `welfare-insertion-review/` | `results/welfare-insertion-review/check_insertion.py` | `python paper1a/results/welfare-insertion-review/check_insertion.py` | the scripts kept in the record folder |  |
| `threshold/` | `checks/thresholdproof_certify_upper.py`, `checks/thresholdproof_cover_constants.py`, `checks/thresholdproof_lemma_checks.py`, `checks/thresholdproof_odd_checks.py` | `python checks/thresholdproof_certify_upper.py --target 1.098`; `python checks/thresholdproof_cover_constants.py`; `python checks/thresholdproof_lemma_checks.py`; `python checks/thresholdproof_odd_checks.py` | the README or `repro.py` of the record folder |  |
| `nash-welfare-share-recheck/` | `results/nash-welfare-share-recheck/recheck.py` | `python paper1a/results/nash-welfare-share-recheck/recheck.py` | the usage line at the head of the script |  |
| `exactness-refinements/` | `checks/exactness_refinements_checks.py` | `python checks/exactness_refinements_checks.py` | the usage line at the head of the script |  |
| `exactness-ties-constants/` | `checks/exactness_ties_constants_checks.py` | `python checks/exactness_ties_constants_checks.py` | the usage line at the head of the script |  |
| `unequal-variances-limit/` | `checks/unequal_variances_limit_checks.py` | `python checks/unequal_variances_limit_checks.py` | the usage line at the head of the script |  |
| `headroom-lower-bound/` | `checks/headroom_lower_bound.py` | `python checks/headroom_lower_bound.py` | the usage line at the head of the script |  |
| `headroom-lower-bound-recheck/` | `results/headroom-lower-bound-recheck/recheck_constants_moments.py`, `results/headroom-lower-bound-recheck/recheck_claims_games.py`, `results/headroom-lower-bound-recheck/recheck_k4.py` | `python paper1a/results/headroom-lower-bound-recheck/recheck_constants_moments.py`; `python paper1a/results/headroom-lower-bound-recheck/recheck_claims_games.py`; `python paper1a/results/headroom-lower-bound-recheck/recheck_k4.py` | the usage line at the head of the script |  |
| `size-restricted-budgets/` | `checks/size_restricted_budgets.py` | `python checks/size_restricted_budgets.py` | the usage line at the head of the script |  |
| `size-restricted-budgets-recheck/` | `results/size-restricted-budgets-recheck/recheck.py` | `python paper1a/results/size-restricted-budgets-recheck/recheck.py` | the usage line at the head of the script |  |
| `headroom-sorted-partition/` | `checks/headroom_sorted_partition.py` | `python checks/headroom_sorted_partition.py` | the usage line at the head of the script |  |
| `headroom-sorted-partition-recheck/` | `results/headroom-sorted-partition-recheck/recheck_constants.py`, `results/headroom-sorted-partition-recheck/recheck_games.py`, `results/headroom-sorted-partition-recheck/recheck_conditional_mean.py` | `python paper1a/results/headroom-sorted-partition-recheck/recheck_constants.py`; `python paper1a/results/headroom-sorted-partition-recheck/recheck_games.py`; `python paper1a/results/headroom-sorted-partition-recheck/recheck_conditional_mean.py` | the scripts kept in the record folder |  |
| `size-restricted-binding/` | `checks/size_restricted_binding.py` | `python checks/size_restricted_binding.py` | the usage line at the head of the script |  |
| `size-restricted-binding-recheck/` | `results/size-restricted-binding-recheck/recheck.py` | `python paper1a/results/size-restricted-binding-recheck/recheck.py` | the scripts kept in the record folder |  |
| `threshold-location/` | `checks/cover_face_limit_certify.py`, `checks/threshold_location_checks.py` | `python checks/cover_face_limit_certify.py`; `python -W ignore::RuntimeWarning checks/threshold_location_checks.py` | the README or `repro.py` of the record folder |  |
| `threshold-location-recheck/` | `results/threshold-location-recheck/recheck.py`, `results/threshold-location-recheck/certify_recheck.py` | `python paper1a/results/threshold-location-recheck/recheck.py`; `python paper1a/results/threshold-location-recheck/certify_recheck.py` | the usage line at the head of the script |  |
| `anyshape-log-moment/` | `checks/anyshape_log_moment.py` | `python checks/anyshape_log_moment.py` | the usage line at the head of the script |  |
| `anyshape-moment-order/` | `checks/anyshape_moment_order.py` | `python checks/anyshape_moment_order.py` | the usage line at the head of the script |  |
| `mirror-odd-variances/` | `checks/mirror_odd_variances_checks.py` | `python checks/mirror_odd_variances_checks.py` | the usage line at the head of the script |  |

### 5.3 Computer-assisted proof steps

Eleven results of the paper have a proof that uses a computation, ten propositions and one remark. Nine propositions
have a step that is a certified computation. The tenth, Proposition 81 (`prop:approach-plateau-order`), uses constants that are
closed forms, certified in ball arithmetic in all its parts and marked as such in its proof. The remark,
Remark 22 (`rem:approach-three-cuts`), shows in part (b) that profiles with three tied cuts exist, and certifies the
inequalities of one instance in ball arithmetic. The last column names the independent recheck of each.
For the constants of the tenth proposition, the certificate also recomputes every constant with a second library from
the same formulas, which guards against an error of arithmetic but not against a mistyped formula.

| Result (LaTeX label) | What is certified | Script | Record | Independent recheck |
|-----------------|-----------------|--------------|----------------|--------------|
| Proposition 25 (`prop:bracket`) | The constant below which a mirroring cut exists with probability tending to one, and the equality that defines it | `checks/certify_bracket.py` (python-flint, ball arithmetic) | `results/bracket_certified.json`, `results/bracket-certificate/` | `checks/check_bracket.py` (floating point), `results/threshold-recheck/recheck_enclose.py` |
| Proposition 27 (`prop:linear`) | The bound on the constant above which the budget is positive for every target | `checks/thresholdproof_certify_upper.py`, Part B (the bound) | `results/threshold/upper_certified.json` | `checks/recheck_linear_bound.py`, `results/threshold-recheck/` |
| Proposition 28 (`prop:linear-floor`) | The enclosure of the floor of that constant | `checks/thresholdproof_certify_upper.py`, Part A (the enclosure; the script runs both parts) | the same file | `results/threshold-recheck/recheck_enclose.py` |
| Proposition 40 (`prop:threeway`) | The equality for the three-way constant and the bound on the local constant; for types that differ, also the bound (9/4) x_three < 1 from the enclosure of x_three = 2 theta_three s0 J_a | `checks/certify_threeway_infimum.py`, `checks/certify_threeway_constant.py`, `checks/certify_threeway_ja.py`; for x_three `checks/sharp_certify_constants.py` | `results/threeway_infimum_certified.json`, `results/threeway_constant_certified.json`, `results/threeway_ja_certified.json`, `results/threeway-infimum-certificate/`; for x_three `results/sharp/constants_certified.json` | `checks/recheck_threeway_infimum.py`; for x_three `results/sharp-recheck/` |
| Proposition 33 (`prop:variances-sharp`) | Part (d): where the infimum that defines theta_var sits, for the 600 staircase intervals of ratio 5.8, the symmetric intervals up to [1/5, 9/5] and twelve further intervals; the enclosures of m_crit and K_crit; the upper bounds on theta_var/theta_low for three laws with equal masses | `checks/certify_variance_infimum.py` (python-flint, ball arithmetic) | `results/variance-infimum/certificate.json` | `results/types-extensions-recheck/recheck.py` (m_crit and K_crit with other cut points, the bound at a = 0.81 by another formula for P_2, the coverage of the staircase in exact rationals) |
| Proposition 54 (`prop:cover-second-limit`) | Part (d): the lower bound on the integral 2 int Delta_zeta at zeta = 1/20, and with it the bound on the limit of the second-moment constants of regular covers | `checks/cover_face_limit_certify.py` (python-flint, ball arithmetic) | `results/threshold-location/cover_face_limit_certified.json` | `results/threshold-location-recheck/certify_recheck.py` (an independent certificate) |
| Proposition 49 (`prop:c4-relab`) | Part (e): the lower bound on c_erf, the enclosure of J_{4,1} and the inequality (N1) at off-mass 0.00177, so that the inequality (C_4) holds near the relabellings | `checks/fourway_certify.py`, Parts A and B (python-flint, ball arithmetic) | `results/thresholdproof-c4/c4_certified.json` | `results/thresholdproof-c4-recheck/recheck_certify.py` (another formula for p_4) |
| Proposition 50 (`prop:c4-indep`) | The upper bound on the integral of c_{r0} and the inequality (N2) at r0 = 0.13, so that (C_4) holds near independence | `checks/fourway_certify.py`, Part C (the script runs all parts) | the same file | `results/thresholdproof-c4-recheck/recheck_certify.py` (a sharper bound on each cell) |
| Proposition 51 (`prop:two-level`) | Part (b): certified upper bounds on theta_q, and with them the ceiling of two-level schemes | `checks/certify_bracket.py` and `checks/certify_threeway_constant.py` (q = 2, 3), `checks/certify_covers.py` (theta_7 and theta_{7,2}), `results/thresholdproof-second-moment-recheck/recheck_theta_k_upper.py` (q = 4, 5, 6, 8) | `results/bracket_certified.json`, `results/threeway_constant_certified.json`, `results/thresholdproof-second-moment/covers_certified.json`, `results/thresholdproof-second-moment-recheck/theta_k_upper.json` | the weaker bounds for q from 4 to 39 of `checks/certify_covers.py`, and the computed ceilings of `checks/covers_checks.py` |
| Proposition 81 (`prop:approach-plateau-order`) | Constants of the order of the plateau, closed forms certified in ball arithmetic, in parts (a) to (d) and in part (e) | `results/plateau-order/certify_constants.py`, `results/plateau-finite-lower/certify_constants.py` | `results/plateau-order/certify.json`, `results/plateau-finite-lower/certify.json` | `results/plateau-order-recheck/`, `results/plateau-finite-lower-recheck/` |
| Remark 22 (`rem:approach-three-cuts`) | Part (b): the weights of one profile of five members at tau = 1 and F = 7/10, their strict order and positivity, that no weight equals the average 1/5, that the three cuts are admissible and that their ratios equal 7/10, in balls of 200 bits | `checks/exactness_ties_constants_checks.py`, block A3 (python-flint, ball arithmetic) | `results/exactness-ties-constants/checks.json` | `checks/exactness_ties_constants_recheck.py` (mpmath at 50 digits, not certified), `results/exactness-refinements-2-recheck/` |

The quick mode reruns `certify_bracket.py`. The other certificates are rerun with the commands of Section 5.2 or of
the head of each script. Their run times, from under a second to a few minutes, are in Part II, Appendix R2. No page of the Econometric Society's Data Editor addresses computer-assisted proofs
(Section 9), so this section says what the package does.

### 5.4 The other files

- `paper1a/replication/manifest.toml`: the list of items. The only hand-kept list.
- `paper1a/replication/file-classes.toml`: the class of every file, by pattern.
- `paper1a/replication/make_trace.py`: writes the trace tables, this file's tables and the paper's package macros.
- `paper1a/replication/check_package.py`: the checks of the package (Section 8).
- `paper1a/replication/accesslog/sitecustomize.py`: records which files a script opens, for the check of the manifest.
- `paper1a/replication/figures.tex`: compiles the figures and tables alone, one on each page. The entry of each
  figure and table of the paper in Part II, Appendix R4, gives its page, and `run_all.py --figures` checks those pages.
- `MANIFEST.sha256`: every file of the package with its SHA-256 and size, the release and the date of the export.
  `python paper1a/replication/check_package.py --manifest` checks the files against it (Section 4.1).

## 6. Instructions to replicators

From the top folder of the package, with the virtual environment of Section 4.1 active. `run_all.py` at the top
starts the master script, `paper1a/replication/run_all.py`, with the same arguments:

```
python run_all.py --mode smoke      under a minute: the items that only format records
python run_all.py --mode quick      about 6 minutes: every item, from the saved records
python run_all.py --mode full       between one and two hours: four items redo their own simulations
python run_all.py --item num-threshold      one item
python run_all.py --mode quick --figures    also compiles the figures (needs LaTeX)
```

The script keeps a copy of the committed generated files and records before it runs, runs each item, and compares.

- A generated file (`paper1a/theory/*.tex`) must be **equal byte for byte** to the committed one.
- A record that an item rewrites must be equal after the fields that hold run times, time stamps, software
  versions, machine names and commit identifiers are set aside. The script prints the list of those fields.
  Numbers in a record that are not identical must agree to a relative 1e-9. The script reports these cases apart,
  with the largest difference. They occur because the records keep floating-point results of solvers in full
  precision, whose last digit can depend on the machine. The run that checked this release had four such records,
  with a largest relative difference of 1.5e-12.
- One record is known to differ and is reported as such: `results/idecay/data_provenance.json` gives the hash and
  the row count (340) of its input `results/verify_tightness_light_core.jsonl` as it stood when the record was written.
  That file has gained 140 rows since, all at 40 members or at $\theta = 20$, which the figure does not read, so
  the rows it reads are unchanged and the generated file is byte-equal. `manifest.toml` gives the reason next to the
  item.
- The script also records which files each item opens and compares them with `manifest.toml`.

It prints one line per item and a summary, writes its log to `paper1a/replication/_run/<mode>/run_all.log.json`
(with `--record` also a copy to `paper1a/replication/runs/`), prints a heartbeat line every minute while an item
runs, and has no time limit. It can be started again: with `--resume` it skips the items
that the log shows as done. It exits with status 0 only if every item ran and every comparison held. A complete
quick run ends with a summary line that begins "run_all quick: 46 of 46 items ok" and says that every generated
file is byte-equal.

If the versions of numpy or scipy differ from Section 4.1, the last printed digit of a few computed values can
differ. The script then reports the file and the first differing line, and the comparison fails as it should.

## 7. List of tables, figures and programs

Each figure and table of the paper and of Part II of this README, with the number and title a reader sees in the
PDF, then its LaTeX label and its item. The label is the name the scripts and the sources use, the number is the
name the reader of the PDF uses, and the row says that the two name the same thing.

**Which numbers.** The numbers are those of version wp-draft-2026-12-08d of the working paper (`fairness-limits.tex`,
the version posted for readers), which this release traces (`package.toml`). A number that starts with R belongs to
Part II of this README, whose numbering does not depend on the paper's. The journal version of the paper
(`fairness-limits-te.tex`) holds the same figures, tables and results. Where it numbers one of them differently, its
number follows in brackets. In this version the journal version numbers every figure, table, section and result as the working paper does, so no number in brackets occurs. Another version of the paper can number differently:
`paper1a/replication/trace-archive/<version>/printed.csv` gives, for every version this package has traced, the
printed number, page and title of every figure, table, section and labelled result, with the journal version's
number beside it. `check_package.py` (T14) fails when the numbers printed here are not those of the version named
in `package.toml`.

**From the PDF to the code, and back.** Find the figure or table in the first column of the table below. Its item
in the third column names the script and the records, and Section 5.1 and `trace/items.csv` give the item's command,
run time and seeds. The first column of the table of Section 5.1 lists, for each item, the figures and tables it
draws numbers for. `trace/figures-tables.csv` holds this table with the page of each figure and table.

A figure with "none" in the third column prints no generated number: it is a schematic drawn in LaTeX, or its
example values are typed in its LaTeX file, and Part II, Appendix R4.1, names the script that computed them if there
is one.

| As printed (LaTeX label, item): title | Drawn by (in `paper1a/theory/`) | Numbers from items | Scripts |
|------------------------------------|------------------|------------------|---------------------|
| Figure 1, page 7 (`fig:intro-room`, item `fig-intro-room`): The room for fairness as members join | `fig-intro-room.tex` | `cited-energy-keyfig` | copied from another paper (Section 2.3 names the source) |
| Figure 2, page 23 (`fig:intro-example`, item `fig-intro-example`): The two-market example in the triangle of all splits | `fig-intro-example.tex` | `num-intro-example` | `make_intro_example.py` |
| Figure 3, page 31 (`fig:competitors`, item `fig-competitors`): Why the budget and not another measure of room for claims-based sharing | `fig-competitors.tex` | none: no generated number (Part II, Appendix R4.1, says how it was drawn) |  |
| Figure 4, page 39 (`fig:welfare-frontier`, item `fig-welfare-frontier`): The frontier between the share and welfare in a three-member example | `fig-welfare-frontier.tex` | `num-welfare-frontier` | `make_welfare_frontier_tex.py` |
| Figure 5, page 45 (`fig:triangle`, item `fig-triangle`): Why a coalition's slack grows with the square of the distance between two balance points (Lemma 29) | `fig-triangle.tex` | none: no generated number (Part II, Appendix R4.1, says how it was drawn) |  |
| Table 1, page 52 (`tab:coverage-threshold`, item `tab-coverage-threshold`): What the threshold results cover | `tab-coverage-threshold.tex` | `num-variance-infimum` | `make_variance_infimum_tex.py` |
| Figure 6, page 53 (`fig:mirror`, item `fig-mirror`): Mirroring cuts | `fig-mirror.tex` | none: no generated number (Part II, Appendix R4.1, says how it was drawn) |  |
| Figure 7, page 54 (`fig:coreshape`, item `fig-coreshape`): Flat and fat cores, in the triangle of all ways to split the surplus among three members | `fig-coreshape.tex` | none: no generated number (Part II, Appendix R4.1, says how it was drawn) |  |
| Figure 8, page 54 (`fig:threshold`, item `fig-threshold`): The core-thickening threshold in normalized market intensity $\theta=T/n^{3/2}$ | `fig-threshold.tex` | `num-threshold` | `make_threshold_tex.py` |
| Figure 9, page 55 (`fig:phase`, item `fig-phase`): A phase diagram in the plane of members $n$ and markets $T$, both on log scales | `fig-phase.tex` | `num-threshold` | `make_threshold_tex.py` |
| Table 2, page 56 (`tab:computer-assisted`, item `tab-computer-assisted`): The computer-assisted steps of the proofs | `tab-computer-assisted.tex` | none: no generated number (Part II, Appendix R4.1, says how it was drawn) |  |
| Table 3, page 64 (`tab:coverage-exact`, item `tab-coverage-exact`): What the exactness results cover | `tab-coverage-exact.tex` | none: no generated number (Part II, Appendix R4.1, says how it was drawn) |  |
| Table 4, page 75 (`tab:words`, item `tab-words`): What supports a statement or a number | `tab-words.tex` | `num-certificates`, `num-gn`, `num-tightsim`, `num-threshold` | `checks/analyze_tightness_sim.py`, `checks/check_gn_closed_form.py`, `make_certificates_tex.py`, `make_threshold_tex.py` |
| Table 5, page 75 (`tab:models`, item `tab-models`): The models of Sections 4 to 6 | `tab-models.tex` | none: no generated number (Part II, Appendix R4.1, says how it was drawn) |  |
| Table 6, page 81 (`tab:programs`, item `tab-programs`): The programs and how they are solved | `tab-programs.tex` | none: no generated number (Part II, Appendix R4.1, says how it was drawn) |  |
| Figure 10, page 102 (`fig:scatter-indices`, item `fig-scatter-indices`): Four alternative indices against the budget in random games | `fig-scatter-indices.tex` | `num-index-fig-scatter` | `checks/index_fig_scatter.py` |
| Figure 11, page 111 (`fig:band`, item `fig-band`): The band of Theorem 5 in small random games, with the market split as the starting split | `fig-band.tex` | `num-threshold` | `make_threshold_tex.py` |
| Figure 12, page 132 (`fig:replica`, item `fig-replica`): The sets of the replicas shrink to the dual-price splits, and the budget falls with them | `fig-replica.tex` | `num-fig-replica` | `make_fig_replica.py` |
| Figure 13, page 140 (`fig:regimes`, item `fig-regimes`): The three regimes of Theorem 13 in simulated production games | `fig-regimes.tex` | `num-fig-regimes` | `fig_regimes.py` |
| Figure 14, page 154 (`fig:floor`, item `fig-floor`): The slack of every coalition and the floor under the budget | `fig-floor.tex` | `num-glove-floor`, `num-threshold` | `checks/check_glove_floor.py`, `make_threshold_tex.py` |
| Figure 15, page 159 (`fig:threshold-glove`, item `fig-threshold-glove`): Glove markets beside smooth positions | `fig-threshold-glove.tex` | `num-threshold` | `make_threshold_tex.py` |
| Figure 16, page 315 (`fig:threeway`, item `fig-threeway`): The second moment of three-way partitions | `fig-threeway.tex` | `num-three-way`, `num-threshold` | `checks/check_three_way.py`, `make_threshold_tex.py` |
| Table 7, page 421 (`tab:covers`, item `tab-covers`): First-moment constants of partitions and of regular covers | `tab-covers.tex` | `num-thresholdproof` | `make_thresholdproof_tex.py` |
| Table 8, page 483 (`tab:beyond`, item `tab-beyond`): The constant of $nF$ for other laws of shock and noise | `tab-beyond.tex` | `num-checks` | `make_checks_tex.py` |
| Table 9, page 579 (`tab:exit-costs`, item `tab-exit-costs`): The results on exit costs | `tab-exit-costs.tex` | none: no generated number (Part II, Appendix R4.1, says how it was drawn) |  |
| Table 10, page 680 (`tab:pivot-floor`, item `tab-pivot-floor`): The pivot floor at given sizes | `tab-pivot-floor.tex` | `num-certificates` | `make_certificates_tex.py` |
| Table 11, page 680 (`tab:pivot-random`, item `tab-pivot-random`): The pivot floor with needs weights drawn at random | `tab-pivot-random.tex` | `num-certificates` | `make_certificates_tex.py` |
| Figure R1, page 4 of Part II (`fig:locate`, item `fig-locate`): Where the budget turns positive | `fig-locate.tex` | `num-census`, `num-threshold` | `make_census_tex.py`, `make_threshold_tex.py` |
| Figure R2, page 10 of Part II (`fig:comp-pipeline`, item `fig-comp-pipeline`): How every budget is computed and checked | `fig-comp-pipeline.tex` | none: no generated number (Part II, Appendix R4.1, says how it was drawn) |  |
| Table R1, page 11 of Part II (`tab:comp-inventory`, item `tab-comp-inventory`): Every computational exercise and its saved records | `app-comp.tex` | `num-comp-record` | `checks/computational_inventory.py` |
| Figure R3, page 12 of Part II (`fig:statics`, item `fig-statics`): Comparative statics of the budget in random games | `fig-statics.tex` | `num-statics` | `make_statics_tex.py` |
| Figure R4, page 13 of Part II (`fig:dependence`, item `fig-dependence`): Dependence between markets delays the floor only a little | `fig-dependence.tex` | `num-dependence` | `checks/check_blocks.py` |
| Figure R5, page 14 of Part II (`fig:phasemap`, item `fig-phasemap`): Room for fairness against markets and members' own variation | `fig-phasemap.tex` | `num-phasemap` | `make_phase_map.py` |
| Table R2, page 16 of Part II (`tab:comp-tightness`, item `tab-comp-tightness`): The tightness simulations, cell by cell | `app-comp.tex` | `num-comp-record` | `checks/computational_inventory.py` |
| Figure R6, page 17 of Part II (`fig:comp-runtime`, item `fig-comp-runtime`): Time per game in the tightness simulations | `app-comp.tex` | `num-comp-record` | `checks/computational_inventory.py` |
| Figure R7, page 18 of Part II (`fig:idecay`, item `fig-idecay`): Double counting inside the disfavoured side | `fig-idecay.tex` | `num-idecay` | `checks/make_idecay.py` |
| Table R3, page 41 of Part II (`tab:comp-checks`, item `tab-comp-checks`): Checks of proofs and their saved outputs | `app-comp.tex` | `num-comp-record` | `checks/computational_inventory.py` |
| Figure R8, page 49 of Part II (`fig:bracket`, item `fig-bracket`): Where the constants of Proposition 25 come from | `fig-bracket.tex` | `num-threshold` | `make_threshold_tex.py` |
| Figure R9, page 51 of Part II (`fig:theta-theory`, item `fig-theta-theory`): Theoretical bounds in normalized market intensity $\theta$ | `fig-theta-theory.tex` | `num-bracket-cert`, `num-threshold` | `checks/certify_bracket.py`, `make_threshold_tex.py` |
| Table R4, page 55 of Part II (`tab:scan`, item `tab-scan`): The scan of random games | `app-scan.tex` | `num-scan` | `scan_appendix_table.py` |
| Table R5, page 56 of Part II (`tab:small`, item `tab-small`): The search of small two-sided games | `app-scan.tex` | `num-small` | `small_communities.py` |
| Figure R10, page 56 of Part II (`fig:zero`, item `fig-zero`): Why budgets are zero in small communities | `fig-zero.tex` | `num-small` | `small_communities.py` |
| Figure R11, page 78 of Part II (`fig:pivot-floor`, item `fig-pivot-floor`): The pivot floor against the simulated tightness ratio | `fig-pivot-floor.tex` | `num-certificates` | `make_certificates_tex.py` |
| Table R6, page 82 of Part II (`tab:approach-long`, item `tab-approach-long`): The long direct test of the first-order law | `app-numchecks.tex` | `num-approach` | `make_approach_tex.py` |
| Figure R12, page 84 of Part II (`fig:tightsim`, item `fig-tightsim`): How tight the pivotal bound becomes in simulation | `fig-tightsim.tex` | `num-tightsim` | `checks/analyze_tightness_sim.py` |
| Figure R13, page 85 of Part II (`fig:tightsim-g`, item `fig-tightsim-g`): The limit of the shortfall from the pivotal bound | `fig-tightsim.tex` | `num-gn`, `num-tightsim` | `checks/analyze_tightness_sim.py`, `checks/check_gn_closed_form.py` |
| Figure R14, page 85 of Part II (`fig:tightsim-pi`, item `fig-tightsim-pi`): The simulated pivotal surplus against its exact mean | `fig-tightsim.tex` | `num-tightsim` | `checks/analyze_tightness_sim.py` |
| Figure R15, page 87 of Part II (`fig:moments`, item `fig-moments`): The two counts behind Proposition 30 | `fig-moments.tex` | `num-threshold` | `make_threshold_tex.py` |
| Table R7, page 87 of Part II (`tab:mirrorhet`, item `tab-mirrorhet`): The Paley–Zygmund bound with uneven, equal and mixed noise | `app-numchecks.tex` | `num-mirror-het`, `num-mixture`, `num-nongauss` | `checks/check_mirror_het.py`, `checks/check_mixture.py`, `checks/check_nongauss.py` |
| Table R8, page 88 of Part II (`tab:nongauss`, item `tab-nongauss`): The normal approximation given the pair sums | `app-numchecks.tex` | `num-nongauss` | `checks/check_nongauss.py` |
| Table R9, page 89 of Part II (`tab:census`, item `tab-census`): Held coalitions in games solved over all coalitions, by membership and cause | `tab-census.tex` | `num-census` | `make_census_tex.py` |

9 of these are typeset inside a larger LaTeX file (a section of the paper, or an appendix of Part II),
not in a file of their own, so `figures.tex` does not compile them: Figure R6 (`fig:comp-runtime`), Table R6 (`tab:approach-long`), Table R3 (`tab:comp-checks`), Table R1 (`tab:comp-inventory`), Table R2 (`tab:comp-tightness`), Table R7 (`tab:mirrorhet`), Table R8 (`tab:nongauss`), Table R4 (`tab:scan`), Table R5 (`tab:small`). Their numbers are generated
like all others.

Every generated number is a LaTeX macro defined in one generated file. `trace/numbers.csv` lists every macro with
its item, its script, its value and the places where the paper or Part II prints it. Some numbers of the paper are
typed by hand in its text (design settings, and a few results copied from a record). They are not items of this
package. An independent review of the package before its first release compared the typed results it found (for
example the enclosure of a constant in Appendix D.4 of the paper) with their records, and they agree. That review is
not one of the checks of Section 8.

## 8. Checks of the package

`python paper1a/replication/check_package.py` runs these checks and must report 0 failures.

| Check | It fails when |
|---|------------------------------------------|
| T1 | a generated file that the paper reads is not written by an item, or an item's file is not read by the paper |
| T2 | a macro is defined twice, or a generated file defines a macro that the manifest gives to another item |
| T3 | a script, record or generated file named in the manifest does not exist |
| T4 | the first lines of a generated file name another script than the manifest does |
| T5 | a figure or table of the paper has no label, or two share a label |
| T6 | a file name printed in the paper is not a file of the package |
| T7 | a caption's Source sentence does not end with the pointer to its item |
| T8 | a file has no class in `file-classes.toml` |
| T10 | a master seed printed in the paper is not a seed of the scripts |
| T11 | a generated table of the package (the trace, this file) is not current |
| T13 | a record that an item reads has no row in `records.toml`, or a script named there does not exist |
| T14 | a printed number given beside a LaTeX label (in Section 7, Section 5.1, `trace/figures-tables.csv` or `trace/items.csv`) is not the number of the version of the paper named in `package.toml`, or, in the author's repository, the last build of the paper numbers otherwise than that version |
| T15 | a word that the author has retired from the paper (the register `tools/retired_terms.toml` of the author's repository, run by `tools/check_retired_terms.py`) is used in the text of the paper, in Part I or Part II of this README, in the package's own documents, in a docstring or a string of the exported code, or in the README of a record folder, outside the places the register allows. Names (a file, a key of a record, a macro) are not words of the text, and a string that a script writes into a saved record stays as the record has it. The register lists each such string with its record |

T9 is the byte comparison of the master script. T12 is the set of refusals of the script that exports this package
from the author's research repository: it leaves out the literature, the data folders, the working notes and
documents, every PDF but `README.pdf`, every file above 50 MB, every e-mail address, token or key and every
household-level file, and it refuses an export that uses a retired word outside the places the register allows (its
refusal R8, the scan of T15 run on the exported tree). T1, T5, T6, T7, T10, T11 and T15 need the text of the paper or
the register and run in the author's repository. In this package `check_package.py` skips them and says so. The others also run here. Here T14 compares the trace tables and this file with
`trace-archive/`, and in the author's repository it also compares them with the last build of the paper.

## 9. Rules of Theoretical Economics and of the Econometric Society that this package follows

| Rule | Source (pages read in December 2026) | How this package meets it |
|------------------------|---------------------|---------------------------|
| The ES Data and Code Availability Policy covers papers with simulation or computational results. Authors provide code, records and documentation sufficient to replicate every result, including those of the appendices. | https://www.econometricsociety.org/publications/es-data-editor-website/data-and-code-availability-policy and https://www.econometricsociety.org/publications/theoretical-economics/journal-content/papers-with-data | The paper has simulations, numerical computations and computer-assisted proof steps. Every generated number, figure and table of the paper and of its appendices has an item here (Sections 5 and 7). |
| A seed is fixed wherever code generates simulated data. | ES Data and Code Availability Policy (as above) | Every random draw uses a seed derived from a master seed stated in the script and listed per item in Section 5. Records written in the current version also store the seed of each instance. |
| A master script is strongly encouraged. | https://www.econometricsociety.org/publications/es-data-editor-website/package | `paper1a/replication/run_all.py`, with the modes smoke, quick and full, and `--item` for one item. |
| A single README in PDF format at the top of the package. The template of the Social Science Data Editors is strongly encouraged. | https://www.econometricsociety.org/publications/es-data-editor-website/package | `README.pdf`, built from this file, which follows the template's sections in its order. |
| The package is deposited with a licence that allows access and replication. | https://www.econometricsociety.org/publications/es-data-editor-website/package | BSD 3-Clause for code (`LICENSE`), Creative Commons Attribution 4.0 for records and documents (`LICENSE-RECORDS`). |
| Data are provided in non-proprietary formats. | https://www.econometricsociety.org/publications/es-data-editor-website/package | Records are JSON, JSON Lines, CSV and text. Twelve NumPy `.npz` files of one independent check hold simulated arrays that its own script rewrites from its seeds; NumPy is free software and its format is documented and open. |
| The package is checked by the ES Data Editor at conditional acceptance and deposited in the ES Journals' Community at Zenodo. A personal web page or a GitHub profile is not a trusted repository. | https://www.econometricsociety.org/publications/es-data-editor-website/FAQs | GitHub holds the released exports of this package and nothing else. Each release is archived at Zenodo, and the paper cites the Zenodo DOI that names all versions. The deposit in the ES community is made at conditional acceptance. |
| If a computation is too heavy, a simplified version that runs in reasonable time may be asked for. | https://www.econometricsociety.org/publications/es-data-editor-website/FAQs | The quick mode regenerates every number of the paper from the saved records and must reproduce the generated files byte for byte. Section 5.1 gives the run time of every item in both modes. |
| Computer-assisted proofs: no page of the ES or of TE addresses them (pages read on the date given in the heading of this table). | none found | Section 5.3 lists the computer-assisted steps, what each certifies, with which arithmetic and library (Section 4.1 gives the versions), and the independent second code that rechecks each. |
| TE: online supplementary appendices are discouraged. Proofs belong in the paper, a regular appendix is fine, and a longer working-paper version may be kept in an open repository. | https://www.econometricsociety.org/publications/theoretical-economics/submission-guidelines and https://www.econometricsociety.org/publications/theoretical-economics/journal-content/editorial-standards | The package holds computations only. No proof and no result of the paper is in it. The long version of the paper is the working paper. |

## 10. Licence

Code: BSD 3-Clause (`LICENSE`). Records, generated files and documents: Creative Commons Attribution 4.0
International (`LICENSE-RECORDS`).

## 11. How to cite

Cite the paper, and the package with the release used:

Valer Olimpiu Șuteu (2026). Replication package for "Pooling Surplus in the Core: Exit Rights and Room for Fairness". Release v1.0. https://github.com/valerols/pooling-surplus-in-the-core-exit-rights-and-room-for-fairness-replication

## 12. References

Fredrik Johansson (2017). Arb: efficient arbitrary-precision midpoint-radius interval arithmetic. IEEE Transactions
on Computers 66(8), 1281 to 1292.

Qi Huangfu and Julian Hall (2018). Parallelizing the dual revised simplex method. Mathematical Programming
Computation 10(1), 119 to 142. (The HiGHS solver.)

Pauli Virtanen and others (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. Nature
Methods 17, 261 to 272.

Charles R. Harris and others (2020). Array programming with NumPy. Nature 585, 357 to 362.

## 13. Part II of `README.pdf`: the computational record

Part II follows this part in `README.pdf`. Its text stood in earlier versions of the paper: four appendices on
computing, and passages of the proof appendices that report numerical checks. It was moved here unchanged, so that
the paper holds the theory and its proofs and this document holds the computations. In each place the paper keeps
a sentence that says what was computed and refers here.

| In Part II | What it gives | LaTeX source (in `paper1a/theory/`) |
|------------|--------------------------------------------|----------------|
| Appendix R1 | Computing the budget: algorithms and numerical checks | `app-alg.tex` |
| Appendix R2 | The computational record, exercise by exercise | `app-comp.tex`, `app-comp-design.tex`, with the tables of `comp-record-data.tex` |
| Appendix R3 | The scan of small random two-sided games and the search of small games | `app-scan.tex` |
| Appendix R4 | Sources and computation of every figure and table of the paper, with its notes, its file and its page in the PDF of the figures, and the paper's captions as they stood before they were shortened | `c-data.tex`, `../replication/from-the-paper/table-sources.tex` |
| Appendix R5 | Numerical checks of proofs and the registered comparisons, each as it stood in a proof appendix of the paper | `app-numchecks.tex` |

Cross-references between the two documents are generated at each build, in both directions, and never typed.
`paper1a/replication/paper-labels.tex` holds the numbers of the paper that Part II prints. The paper reads the
numbers of Part II in the same way. `paper1a/replication/build_record.py` builds both together in the author's
repository. Part II cannot be rebuilt from this package alone, because the bibliography and the text of the paper
are not in it. Its figures and tables are rebuilt by the master script with `--figures`.

`paper1a/replication/from-the-paper/caption-sources.tex` holds the Source sentences of the paper's captions as they
stood, with the scripts and seeds that the captions no longer print.
