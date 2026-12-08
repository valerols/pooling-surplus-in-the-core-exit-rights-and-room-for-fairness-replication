"""Replica: counts read from the records of replica_search.py, for the note replication.md.

Reads paper1a/results/replication/search_{main,wide}.jsonl and their summaries, recomputes every violation flag
from the stored budgets (exact rationals), and writes summary_counts.json. No random draw, no solver.
"""
from __future__ import annotations

import json
from fractions import Fraction as Fr
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "results" / "replication"


def main():
    res = {"script": "paper1a/code/checks/replica_summary.py", "plans": {}}
    for plan in ("main", "wide"):
        s = json.loads((OUT / f"search_{plan}.json").read_text())
        c = {"planned_games": s["planned_games"], "completed_games": s["completed_games"], "games": 0, "budgets": 0,
             "pairs_of_sizes_compared": 0, "violations_recomputed": 0, "below_limit_recomputed": 0,
             "games_with_strict_drop_between_nondividing_sizes": 0, "targets_with_a_zero_entry": 0,
             "aff_targets_planned": sum(x["planned"] for x in s["cells"] if x["target"] == "aff"),
             "aff_targets_replaced_by_needs": sum(x["fallback_targets"] for x in s["cells"]),
             "games_by_number_of_distinct_budgets": {}, "games_FK_differs_from_FD": 0,
             "games_FD_strictly_between_0_and_1": 0, "by_n": {}}
        with (OUT / f"search_{plan}.jsonl").open() as fh:
            for line in fh:
                r = json.loads(line)
                F = [Fr(x) for x in r["F"]]
                FD = Fr(r["F_D"])
                K = len(F)
                n = len(r["p"])
                c["games"] += 1
                c["budgets"] += K
                c["by_n"][str(n)] = c["by_n"].get(str(n), 0) + 1
                c["pairs_of_sizes_compared"] += K * (K - 1) // 2
                c["violations_recomputed"] += sum(F[j] > F[k] for k in range(K) for j in range(k + 1, K))
                c["below_limit_recomputed"] += sum(f < FD for f in F)
                c["games_with_strict_drop_between_nondividing_sizes"] += any(
                    F[j - 1] < F[k - 1] for k in range(2, K + 1) for j in range(k + 1, K + 1) if j % k)
                c["targets_with_a_zero_entry"] += any(Fr(x) == 0 for x in r["p"])
                d = str(len(set(F)))
                c["games_by_number_of_distinct_budgets"][d] = c["games_by_number_of_distinct_budgets"].get(d, 0) + 1
                c["games_FK_differs_from_FD"] += F[-1] != FD
                c["games_FD_strictly_between_0_and_1"] += 0 < FD < 1
        assert c["games"] == s["completed_games"] and c["violations_recomputed"] == s["totals"]["violations"]
        c["games_by_number_of_distinct_budgets"] = dict(sorted(c["games_by_number_of_distinct_budgets"].items()))
        res["plans"][plan] = c
    (OUT / "summary_counts.json").write_text(json.dumps(res, indent=1) + "\n", newline="\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
