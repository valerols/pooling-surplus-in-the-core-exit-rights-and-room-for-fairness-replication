# Record `fixed-n-approach-recheck`

Read or written by the items: `num-approach` (Table R6 (`tab:approach-long`)), `num-comp-record` (Table R1 (`tab:comp-inventory`), Table R2 (`tab:comp-tightness`), Figure R6 (`fig:comp-runtime`), Table R3 (`tab:comp-checks`)), `num-exactness`.

Scripts: `paper1a/results/fixed-n-approach-recheck/recheck_boundary.py`, `paper1a/results/fixed-n-approach-recheck/recheck_lemma_c.py`, `paper1a/results/fixed-n-approach-recheck/recheck_sim.py`, `paper1a/results/fixed-n-approach-recheck/recheck_structure.py`.

Commands:

    python recheck_structure.py
    python recheck_lemma_c.py
    python recheck_boundary.py
    python recheck_sim.py run <n> <tau> <T> <N>, once for each file sim_n<n>_tau<tau>_T<T>.npz of the folder, with N the number of rows of the file (about 20 minutes in all on 4 cores)
    python recheck_sim.py report

The computation is described in Part II of the package's README (Appendix R2, and Appendix R5 for the
numerical checks of proofs). `paper1a/replication/trace/records.csv` lists every record.
