# Record `tightness-pivot-sharpened`

Read or written by the items: `num-certificates` (Table 4 (`tab:words`), Table 10 (`tab:pivot-floor`), Table 11 (`tab:pivot-random`), Figure R11 (`fig:pivot-floor`)), `num-comp-record` (Table R1 (`tab:comp-inventory`), Table R2 (`tab:comp-tightness`), Figure R6 (`fig:comp-runtime`), Table R3 (`tab:comp-checks`)).

Scripts: `paper1a/code/checks/pivotfloor_sharpen.py`, `paper1a/code/checks/pivotfloor_sharpen_sim.py`.

Commands:

    python checks/pivotfloor_sharpen.py fixed --procs 3
    python checks/pivotfloor_sharpen.py random --procs 3
    python checks/pivotfloor_sharpen_sim.py fixed 100
    python checks/pivotfloor_sharpen_sim.py random 300

The computation is described in Part II of the package's README (Appendix R2, and Appendix R5 for the
numerical checks of proofs). `paper1a/replication/trace/records.csv` lists every record.
