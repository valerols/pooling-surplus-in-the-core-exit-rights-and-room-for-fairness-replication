# {{TITLE}}

{{AUTHOR}}. Package release {{RELEASE}}, tracing version {{PAPER_VERSION}} of the working paper.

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
it gives both, for example "{{REF:fig:band}}, item `fig-band`" here, and "Theorem 5 (thm:band)" in the heads of the
scripts, in the records and in their notes. The numbers are those of version {{PAPER_VERSION}} of the working paper,
which this release traces (Section 7 says more).

**If you want to redo a long computation from its seeds**, Section 5.2 gives the command for each saved record.

## 1. Overview

The paper "{{PAPER_TITLE}}" is a theory paper. It uses no data. Its computations do three things. They simulate
random games to illustrate theorems. They check steps of proofs numerically. And for a few propositions they are a
step of the proof (Section 5.3).

This package holds the code and the saved records behind every number, figure and table that the paper generates,
in the main text and in the appendices:

- {{N_ITEMS}} items, each a script that writes one group of printed numbers, with {{N_MACROS}} generated values, of
  which the paper and Part II print {{N_MACROS_PRINTED}};
- {{N_FLOATS}} figures and tables;
- {{N_RECORDS}} record entries (files and folders) in `paper1a/results/`.

One master script, `run_all.py`, regenerates everything. In its quick mode it starts from the
saved records and must reproduce every generated file byte for byte, in about {{QUICK_MINUTES}} minutes on four
cores. In its full mode four items also redo their own simulations from their seeds.

The folders keep the paths of the author's research repository, so that the scripts run unchanged and every file
name printed in the paper is the same name here.

| Folder | What it holds |
|---------|------------------------------------|
| `paper1a/code/` | The scripts ({{N_CODE}} files, counted together with those of `lib/`). `paper1a/code/checks/` holds the numerical checks of proofs and the certificates, `paper1a/code/sims/` the simulations of the tightness study |
| `lib/` | The library the scripts import: the game, the exact separation oracle, the fairness budget |
| `paper1a/results/` | The saved records ({{N_RECORD_FILES}} files), as committed. `INDEX.md` there grades each as authoritative, diagnostic, superseded or test |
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
| Twelve values printed in panel (b) of {{REF:fig:intro-room}} | `paper1a/cited/energy-keyfig-data.tex` | Yes, as copied | Copied from the author's working paper "Room for Fairness in Energy Communities: The Fairness Budget in Household Data from Three Cities" (2026). They are observed values computed there from public household data. They are an illustration in this paper, not a test of its theory, and they are not recomputed here. No household-level datum is in this package |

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
the quick mode {{QUICK_MINUTES}} minutes, in a fresh copy of the package.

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

{{ITEMS_TABLE}}

The vocabulary of the last column is that of the paper's Appendix A. Certified: enclosed with rigorous error
control. Computed: from an exact formula or program, in floating point, without a rigorous error bound. Estimated:
from simulations, with a Monte Carlo standard error. Fitted: a form fitted to computed or simulated values.

### 5.2 The saved records, and how each was computed

`paper1a/results/` holds {{N_RECORDS}} record entries. {{N_RECORDS_USED}} of them are read or written by an item.
The others are diagnostics, rechecks and earlier runs. They are kept and graded in `results/INDEX.md`, not removed,
so that nothing is left out to make a result look better.

{{N_RECORDS_HOW}} records are read by an item and written by none. They are the computations behind the paper's
numbers that the master script does not repeat, most of them long. The table gives, for each, the scripts, the
commands and where each command is documented. It is `paper1a/replication/records.toml`, and the checks require a
row for every such record.

- For {{N_HOW_RUN}} records the command was written into the record by the run itself, or is in the README or the
  `repro.py` of the record folder, with its run time.
- For {{N_HOW_FOLDER}} recheck records, each an independent recheck (a recomputation of a result with code written
  apart from the code that first computed it), the scripts are kept in the record folder and are run one by one.
- For {{N_HOW_HEAD}} records the command is the usage line at the head of the script. The seeds are fixed in the
  script, so a rerun draws the same games. The arguments of the committed run are not stored in the record itself.
- For {{N_HOW_NONE}} records no command line is recorded. The table says what is known.

The older records do not store software versions, and Part II says so where it uses them.
A rerun gives the same draws. Budgets agree up to the solver tolerances stated in Part II, Appendix R2.

Where each command is run: a command that names a path starting with `paper1a/` is run from the top folder of the
package. A command of a record whose scripts are kept in its record folder (the column "Where the command is
documented" says so) is run from that folder, `paper1a/results/<folder>/`. Every other command is run from
`paper1a/code/`. A `repro.py` takes the step to run as its argument, and its head lists the steps
(`python paper1a/results/<folder>/repro.py` alone prints the usage and stops).

{{RECORDS_HOW_TABLE}}

### 5.3 Computer-assisted proof steps

Eleven results of the paper have a proof that uses a computation, ten propositions and one remark. Nine propositions
have a step that is a certified computation. The tenth, {{REF:prop:approach-plateau-order}}, uses constants that are
closed forms, certified in ball arithmetic in all its parts and marked as such in its proof. The remark,
{{REF:rem:approach-three-cuts}}, shows in part (b) that profiles with three tied cuts exist, and certifies the
inequalities of one instance in ball arithmetic. The last column names the independent recheck of each.
For the constants of the tenth proposition, the certificate also recomputes every constant with a second library from
the same formulas, which guards against an error of arithmetic but not against a mistyped formula.

| Result (LaTeX label) | What is certified | Script | Record | Independent recheck |
|-----------------|-----------------|--------------|----------------|--------------|
| {{REF:prop:bracket}} | The constant below which a mirroring cut exists with probability tending to one, and the equality that defines it | `checks/certify_bracket.py` (python-flint, ball arithmetic) | `results/bracket_certified.json`, `results/bracket-certificate/` | `checks/check_bracket.py` (floating point), `results/threshold-recheck/recheck_enclose.py` |
| {{REF:prop:linear}} | The bound on the constant above which the budget is positive for every target | `checks/thresholdproof_certify_upper.py`, Part B (the bound) | `results/threshold/upper_certified.json` | `checks/recheck_linear_bound.py`, `results/threshold-recheck/` |
| {{REF:prop:linear-floor}} | The enclosure of the floor of that constant | `checks/thresholdproof_certify_upper.py`, Part A (the enclosure; the script runs both parts) | the same file | `results/threshold-recheck/recheck_enclose.py` |
| {{REF:prop:threeway}} | The equality for the three-way constant and the bound on the local constant; for types that differ, also the bound (9/4) x_three < 1 from the enclosure of x_three = 2 theta_three s0 J_a | `checks/certify_threeway_infimum.py`, `checks/certify_threeway_constant.py`, `checks/certify_threeway_ja.py`; for x_three `checks/sharp_certify_constants.py` | `results/threeway_infimum_certified.json`, `results/threeway_constant_certified.json`, `results/threeway_ja_certified.json`, `results/threeway-infimum-certificate/`; for x_three `results/sharp/constants_certified.json` | `checks/recheck_threeway_infimum.py`; for x_three `results/sharp-recheck/` |
| {{REF:prop:variances-sharp}} | Part (d): where the infimum that defines theta_var sits, for the 600 staircase intervals of ratio 5.8, the symmetric intervals up to [1/5, 9/5] and twelve further intervals; the enclosures of m_crit and K_crit; the upper bounds on theta_var/theta_low for three laws with equal masses | `checks/certify_variance_infimum.py` (python-flint, ball arithmetic) | `results/variance-infimum/certificate.json` | `results/types-extensions-recheck/recheck.py` (m_crit and K_crit with other cut points, the bound at a = 0.81 by another formula for P_2, the coverage of the staircase in exact rationals) |
| {{REF:prop:cover-second-limit}} | Part (d): the lower bound on the integral 2 int Delta_zeta at zeta = 1/20, and with it the bound on the limit of the second-moment constants of regular covers | `checks/cover_face_limit_certify.py` (python-flint, ball arithmetic) | `results/threshold-location/cover_face_limit_certified.json` | `results/threshold-location-recheck/certify_recheck.py` (an independent certificate) |
| {{REF:prop:c4-relab}} | Part (e): the lower bound on c_erf, the enclosure of J_{4,1} and the inequality (N1) at off-mass 0.00177, so that the inequality (C_4) holds near the relabellings | `checks/fourway_certify.py`, Parts A and B (python-flint, ball arithmetic) | `results/thresholdproof-c4/c4_certified.json` | `results/thresholdproof-c4-recheck/recheck_certify.py` (another formula for p_4) |
| {{REF:prop:c4-indep}} | The upper bound on the integral of c_{r0} and the inequality (N2) at r0 = 0.13, so that (C_4) holds near independence | `checks/fourway_certify.py`, Part C (the script runs all parts) | the same file | `results/thresholdproof-c4-recheck/recheck_certify.py` (a sharper bound on each cell) |
| {{REF:prop:two-level}} | Part (b): certified upper bounds on theta_q, and with them the ceiling of two-level schemes | `checks/certify_bracket.py` and `checks/certify_threeway_constant.py` (q = 2, 3), `checks/certify_covers.py` (theta_7 and theta_{7,2}), `results/thresholdproof-second-moment-recheck/recheck_theta_k_upper.py` (q = 4, 5, 6, 8) | `results/bracket_certified.json`, `results/threeway_constant_certified.json`, `results/thresholdproof-second-moment/covers_certified.json`, `results/thresholdproof-second-moment-recheck/theta_k_upper.json` | the weaker bounds for q from 4 to 39 of `checks/certify_covers.py`, and the computed ceilings of `checks/covers_checks.py` |
| {{REF:prop:approach-plateau-order}} | Constants of the order of the plateau, closed forms certified in ball arithmetic, in parts (a) to (d) and in part (e) | `results/plateau-order/certify_constants.py`, `results/plateau-finite-lower/certify_constants.py` | `results/plateau-order/certify.json`, `results/plateau-finite-lower/certify.json` | `results/plateau-order-recheck/`, `results/plateau-finite-lower-recheck/` |
| {{REF:rem:approach-three-cuts}} | Part (b): the weights of one profile of five members at tau = 1 and F = 7/10, their strict order and positivity, that no weight equals the average 1/5, that the three cuts are admissible and that their ratios equal 7/10, in balls of 200 bits | `checks/exactness_ties_constants_checks.py`, block A3 (python-flint, ball arithmetic) | `results/exactness-ties-constants/checks.json` | `checks/exactness_ties_constants_recheck.py` (mpmath at 50 digits, not certified), `results/exactness-refinements-2-recheck/` |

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
python run_all.py --mode quick      about {{QUICK_MINUTES}} minutes: every item, from the saved records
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
quick run ends with a summary line that begins "run_all quick: {{N_ITEMS}} of {{N_ITEMS}} items ok" and says that every generated
file is byte-equal.

If the versions of numpy or scipy differ from Section 4.1, the last printed digit of a few computed values can
differ. The script then reports the file and the first differing line, and the comparison fails as it should.

## 7. List of tables, figures and programs

Each figure and table of the paper and of Part II of this README, with the number and title a reader sees in the
PDF, then its LaTeX label and its item. The label is the name the scripts and the sources use, the number is the
name the reader of the PDF uses, and the row says that the two name the same thing.

**Which numbers.** The numbers are those of version {{PAPER_VERSION}} of the working paper (`fairness-limits.tex`,
the version posted for readers), which this release traces (`package.toml`). A number that starts with R belongs to
Part II of this README, whose numbering does not depend on the paper's. The journal version of the paper
(`fairness-limits-te.tex`) holds the same figures, tables and results. Where it numbers one of them differently, its
number follows in brackets. {{JOURNAL_DIFFER_SENTENCE}} Another version of the paper can number differently:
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

{{FLOATS_TABLE}}

{{N_INLINE}} of these are typeset inside a larger LaTeX file (a section of the paper, or an appendix of Part II),
not in a file of their own, so `figures.tex` does not compile them: {{INLINE_LABELS}}. Their numbers are generated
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

{{RULES_TABLE}}

## 10. Licence

Code: BSD 3-Clause (`LICENSE`). Records, generated files and documents: Creative Commons Attribution 4.0
International (`LICENSE-RECORDS`).

## 11. How to cite

Cite the paper, and the package with the release used:

{{AUTHOR}} (2026). {{TITLE}}. Release {{RELEASE}}. {{URL}}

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
