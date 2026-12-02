# Record `floored-exit-costs-recheck`

Read or written by the items: `num-comp-record` (Table R1 (`tab:comp-inventory`), Table R2 (`tab:comp-tightness`), Figure R6 (`fig:comp-runtime`), Table R3 (`tab:comp-checks`)), `num-exit-costs`.

Scripts: `paper1a/results/floored-exit-costs-recheck/recheck_limit.py`, `paper1a/results/floored-exit-costs-recheck/recheck_small.py`, `paper1a/results/floored-exit-costs-recheck/recheck_thm5.py`.

Commands:

    python recheck_small.py recheck_small_out.json
    python recheck_limit.py
    python recheck_thm5.py recheck_thm5_out.json

The computation is described in Part II of the package's README (Appendix R2, and Appendix R5 for the
numerical checks of proofs). `paper1a/replication/trace/records.csv` lists every record.
