# Record `thresholdproof-second-moment`

Read or written by the items: `num-comp-record` (Table R1 (`tab:comp-inventory`), Table R2 (`tab:comp-tightness`), Figure R6 (`fig:comp-runtime`), Table R3 (`tab:comp-checks`)), `num-thresholdproof` (Table 2 (`tab:covers`)).

Scripts: `paper1a/code/checks/certify_covers.py`, `paper1a/code/checks/covers_checks.py`, `paper1a/code/checks/second_moment_probe.py`.

Commands:

    python checks/certify_covers.py
    python checks/covers_checks.py
    python checks/second_moment_probe.py 4 4 120
    python checks/second_moment_probe.py 5 3 120

The computation is described in Part II of the package's README (Appendix R2, and Appendix R5 for the
numerical checks of proofs). `paper1a/replication/trace/records.csv` lists every record.
