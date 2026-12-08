# Printed numbers of each version of the paper

A PDF of the paper says "Figure 9" or "Theorem 3". The scripts and the sources of this package name the same
figure by its LaTeX label (`fig:band`), which does not change when the paper is renumbered. Each folder here
belongs to one version of the working paper and holds `printed.csv`: for every label of that version, the printed
number ("Figure 9"), the document that prints it (the working paper, or Part II of the package's README for numbers
that start with R), the page, the number and page in the journal version of the paper, the title, the label and,
for a figure or a table, its item.

`../package.toml` names the version that this release traces (`working_paper_version`). The tables of the README,
`../trace/figures-tables.csv` and `../trace/items.csv` print the numbers of that version, and `check_package.py`
(T14) fails when they differ from its `printed.csv`.

So a reader of an older PDF finds an item in two steps. Look up the printed number in the folder of that version
to get the label. Then look up the label in `../trace/figures-tables.csv` of any later release.

A folder is written once, from the build of the posted PDF, and is never edited afterwards. After
`build_record.py` has built the paper, in the author's repository:

```
python paper1a/replication/make_trace.py --version <name of the version>
```

Then name the version in `../package.toml`.

The folders:

- `wp-draft-2026-12-02`: the build, after the appendices on computing and five numerical
  passages moved to Part II of the README. No version of the paper has been posted yet, so this draft folder is
  written again from each build until the first posting (`make_trace.py --version wp-draft-2026-12-02`). The folder
  of a posted version is never rewritten.
- `wp-draft-2026-12-01`: the build, before those moves, kept as it was written. It is in an
  older format (label, item, printed number, page), and its numbers are not those of the paper the current release
  traces: for example the census table is Table 4 there and Table R9 of the README now.
