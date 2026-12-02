# Record `threshold`

Read or written by the items: `num-comp-record` (Table R1 (`tab:comp-inventory`), Table R2 (`tab:comp-tightness`), Figure R6 (`fig:comp-runtime`), Table R3 (`tab:comp-checks`)), `num-thresholdproof` (Table 2 (`tab:covers`)), `num-threshold` (Figure 6 (`fig:threshold`), Table 1 (`tab:words`), Figure 9 (`fig:band`), Figure 12 (`fig:floor`), Figure 13 (`fig:phase`), Figure 14 (`fig:threshold-glove`), Figure 15 (`fig:threeway`), Table 2 (`tab:covers`), Figure R1 (`fig:locate`), Figure R8 (`fig:bracket`), Figure R9 (`fig:theta-theory`), Figure R15 (`fig:moments`)).

Scripts: `paper1a/code/checks/thresholdproof_certify_upper.py`, `paper1a/code/checks/thresholdproof_cover_constants.py`, `paper1a/code/checks/thresholdproof_lemma_checks.py`, `paper1a/code/checks/thresholdproof_odd_checks.py`.

Commands:

    python checks/thresholdproof_certify_upper.py --target 1.098
    python checks/thresholdproof_cover_constants.py
    python checks/thresholdproof_lemma_checks.py
    python checks/thresholdproof_odd_checks.py

The computation is described in Part II of the package's README (Appendix R2, and Appendix R5 for the
numerical checks of proofs). `paper1a/replication/trace/records.csv` lists every record.
