# Record `tightness-usable-constants`

Read or written by the items: `num-certificates` (Table 4 (`tab:words`), Table 10 (`tab:pivot-floor`), Table 11 (`tab:pivot-random`), Figure R11 (`fig:pivot-floor`)), `num-comp-record` (Table R1 (`tab:comp-inventory`), Table R2 (`tab:comp-tightness`), Figure R6 (`fig:comp-runtime`), Table R3 (`tab:comp-checks`)).

Scripts: `paper1a/code/checks/usable_core.py`, `paper1a/code/checks/usable_cut.py`, `paper1a/code/checks/usable_truth.py`.

Commands:

    python checks/usable_truth.py run
    python checks/usable_truth.py summary
    python checks/usable_cut.py --all

The computation is described in Part II of the package's README (Appendix R2, and Appendix R5 for the
numerical checks of proofs). `paper1a/replication/trace/records.csv` lists every record.
