# Record `many-levels-recheck`

Read or written by the items: `num-comp-record` (Table R1 (`tab:comp-inventory`), Table R2 (`tab:comp-tightness`), Figure R6 (`fig:comp-runtime`), Table R3 (`tab:comp-checks`)), `num-welfare-levels`.

Scripts: `paper1a/results/many-levels-recheck/limit_game_recheck.py`, `paper1a/results/many-levels-recheck/summarize.py`.

Commands:

    python limit_game_recheck.py cells.jsonl <specs>
    python summarize.py cells.jsonl > summary.txt

The computation is described in Part II of the package's README (Appendix R2, and Appendix R5 for the
numerical checks of proofs). `paper1a/replication/trace/records.csv` lists every record.
