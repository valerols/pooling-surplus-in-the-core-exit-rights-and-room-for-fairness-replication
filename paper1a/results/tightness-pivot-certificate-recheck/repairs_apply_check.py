"""Independent check of a working note: the exact old and new texts of the recheck's repairs, and a check that each old
text occurs exactly once in the note at a1ff857 and that all apply in sequence. The note itself is not changed."""
R = [
("R1", "K is k = floor(n/2) members of weight two.",
 "K is k = floor(n/2) members of weight two, fixed before the positions are drawn, so every floor below holds for\na venture with exactly floor(n/2) members of weight two. The floor depends on k through rho and the member events,\nand for some k there is none (at tau = 1/16 and T = 8,760: none for k = 7 and 8 at n = 10, none for k = 2 and\nk >= 14 at n = 20; record `paper1a/results/tightness-pivot-certificate-recheck/k_scan*.jsonl`)."),
("R2", "   2 <= k <= n - 2. The data's communities are not covered by any statement here.",
 "   2 <= k <= n - 2, with the floor of the realised k. A floor at level 0.95 for random weights is then the smallest\n   per-k floor over the k that are allowed, with the probability of the other k added to the failure probability.\n   The table does not give it, since it is computed at k = floor(n/2) only. The data's communities are not covered\n   by any statement here."),
("R3", "Annals of Statistics 11, Section 3.4)",
 "Annals of Statistics 11, 286-295, where the normal case is stated in the abstract)"),
("R4", "My own simulation at n = 10 (below) estimates the exact r at 0.701 (0.002) for T = 8,760 and tau = 1/16, so the floor\n0.487 is at 69 percent of the mean of r there, and at 77 percent (0.534 against 0.694 (0.001)) at tau = 1.",
 "My own simulation at n = 10 (below) estimates the mean of r, with F computed exactly by a linear program in each\nsimulated venture, at 0.701 (0.002) for T = 8,760 and tau = 1/16. The computed floor 0.487 holds with probability at\nleast 0.95 and is a different kind of quantity from a mean: it is 69 percent of the estimated mean there, and\n77 percent (0.534 against 0.694 (0.001)) at tau = 1. The smallest r among the 200 simulated ventures of these two\ncells is 0.618 and 0.642."),
("R5", "shows that the loss is large when", "suggests that the loss is large when"),
("R6", "**Reading.** At T = 8,760 the floor is", "**Reading.** At T = 8,760 the computed floor is"),
("R7", "and the event of Theorem 8 holds, as it must in at least 95\npercent.",
 "and the event of Theorem 8 holds in all\n1,200, which is consistent with its computed probability of at least 0.95."),
("R8a", "Lemma 4 in the unchecked note a working note", "Lemma 4 in a working note"),
("R8b", "from the unchecked note a working note", "from a working note"),
("R9", "so the derivative is at most zero and E f(Y) <= E f(Y').",
 "so the derivative is at most zero on (0, 1). Since E f(Y(s)) is continuous on [0, 1] by dominated convergence,\nE f(Y) <= E f(Y')."),
]
if __name__ == '__main__':
    s = open('/home/user/wt-pivotfloor/a working note').read()
    for name, old, new in R:
        c = s.count(old)
        print(name, 'occurrences of old text:', c)
        assert c == 1
        s = s.replace(old, new)
    print('all repairs apply in sequence to the note at a1ff857 (checked on a copy in memory; the note is unchanged)')
