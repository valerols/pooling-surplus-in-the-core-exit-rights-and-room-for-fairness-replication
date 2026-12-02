"""Independent check of general-market: exact small games for Lemmas 1 to 5, including games WITH ties in the grand coalition
(which the author's script skipped), every optimal system k* used as a dual-price split, and K = 2.
Integer arithmetic only. Also a direct test of the counterexample 'no floor without (G4)' (Section 6.2 item 4).
Master seed 7700123 (recheckor's own). Usage: python3 -I recheck_exact_lemmas.py"""
import itertools, json, random, sys

MASTER = 7700123
rng = random.Random(MASTER)
out = dict(master_seed=MASTER, games=0, games_with_tie=0, coalitions=0, splits_checked=0,
           lemma1_fail=0, lemma2_fail=0, lemma2_checks_tie_games=0, lemma3_low_fail=0, lemma3_up_fail=0,
           lemma3_sq_fail=0, lemma4_cases=0, lemma4_fail=0, lemma5_fail=0, k2_equality_fail_distinct=0,
           k2_equality_fail_tie=0, k2_tie_cases=0)
examples = {}

def qsum(q, S, k):
    return sum(q[i][k] for i in S)

for g in range(6000):
    K = rng.choice([2, 2, 3, 3, 4, 5])
    n = rng.randint(2, 7)
    hi = rng.choice([3, 6, 12])
    q = [[rng.randint(0, hi) for _ in range(K)] for _ in range(n)]
    N = list(range(n))
    qN = [qsum(q, N, k) for k in range(K)]
    m = min(qN)
    opt = [k for k in range(K) if qN[k] == m]
    distinct = len(set(qN)) == K
    out['games'] += 1
    if not distinct:
        out['games_with_tie'] += 1
    D = lambda S, j, k: qsum(q, S, k) - qsum(q, S, j)
    coalitions = [S for r in range(1, n) for S in itertools.combinations(N, r)]
    for kstar in opt:
        out['splits_checked'] += 1
        for S in coalitions:
            out['coalitions'] += 1
            vS = min(qsum(q, S, k) for k in range(K))
            iota = qsum(q, S, kstar) - vS
            if iota != max(qsum(q, S, kstar) - qsum(q, S, k) for k in range(K)) or iota < 0:
                out['lemma1_fail'] += 1
            for j, k in itertools.combinations(range(K), 2):
                if all(min(qN[j], qN[k]) < qN[l] for l in range(K) if l not in (j, k)):
                    rhs = abs(D(S, j, k)) if D(S, j, k) * D(N, j, k) < 0 else 0
                    if not distinct:
                        out['lemma2_checks_tie_games'] += 1
                    if iota < rhs:
                        out['lemma2_fail'] += 1
                        examples.setdefault('lemma2', dict(q=q, S=S, kstar=kstar, pair=(j, k)))
            if K == 2:
                rhs = abs(D(S, 0, 1)) if D(S, 0, 1) * D(N, 0, 1) < 0 else 0
                if D(N, 0, 1) != 0:
                    if iota != rhs:
                        out['k2_equality_fail_distinct'] += 1
                else:
                    out['k2_tie_cases'] += 1
                    if iota != rhs:
                        out['k2_equality_fail_tie'] += 1
                        examples.setdefault('k2_tie', dict(q=q, S=S, kstar=kstar, iota=iota, rhs=rhs))
            if distinct:
                ylow = 0; yup = 0; ysq = 0
                for j, k in itertools.combinations(range(K), 2):
                    term = abs(D(S, j, k)) if D(S, j, k) * D(N, j, k) < 0 else 0
                    Ojk = all(max(qN[j], qN[k]) < qN[l] for l in range(K) if l not in (j, k))
                    ylow += term if Ojk else 0
                    yup += term
                    ysq += term * term
                if not (ylow <= iota): out['lemma3_low_fail'] += 1
                if not (iota <= yup): out['lemma3_up_fail'] += 1
                if not (iota * iota <= ysq): out['lemma3_sq_fail'] += 1
                if iota > ylow:
                    out['lemma4_cases'] += 1
                    j = kstar
                    ok = False
                    for k in range(K):
                        if k == j: continue
                        if not (D(S, j, k) < 0 < D(N, j, k) and iota == abs(D(S, j, k))): continue
                        for l in range(K):
                            if l in (j, k): continue
                            if 0 < D(N, j, l) <= D(N, j, k):
                                ok = True
                    if not ok:
                        out['lemma4_fail'] += 1
                        examples.setdefault('lemma4', dict(q=q, S=S))
    V = m
    for kstar in opt:
        Pi_marg = sum(V - min(qsum(q, [x for x in N if x != i], k) for k in range(K)) - q[i][kstar] for i in N)
        Pi_form = sum(max(0, max((q[i][k] - q[i][kstar]) - (qN[k] - qN[kstar]) for k in range(K))) for i in N)
        if Pi_marg != Pi_form:
            out['lemma5_fail'] += 1

ce = dict()
q = [[5, 5, 1], [3, 7, 2], [7, 3, 1], [4, 6, 3]]
N = list(range(4))
Pi = 0
qN = [qsum(q, N, k) for k in range(3)]
ks = qN.index(min(qN))
for i in N:
    Pi += max(0, max((q[i][k] - q[i][ks]) - (qN[k] - qN[ks]) for k in range(3)))
ce['q'] = q; ce['qN'] = qN; ce['kstar'] = ks; ce['Pi'] = Pi
ce['pair12_tie_in_N'] = qN[0] == qN[1]
ce['additive'] = all(min(qsum(q, S, k) for k in range(3)) == qsum(q, S, 2)
                     for r in range(1, 5) for S in itertools.combinations(N, r))
out['counterexample_no_G4'] = ce
q2 = [[0, 10, 4], [10, 0, 4], [5, 5, 4], [5, 5, 4]]
qN2 = [qsum(q2, N, k) for k in range(3)]
ks2 = qN2.index(min(qN2))
Pi2 = sum(max(0, max((q2[i][k] - q2[i][ks2]) - (qN2[k] - qN2[ks2]) for k in range(3))) for i in N)
out['contrast_grand_coalition_only'] = dict(q=q2, qN=qN2, kstar=ks2, Pi=Pi2,
    additive=all(min(qsum(q2, S, k) for k in range(3)) == qsum(q2, S, 2) for r in range(1, 5) for S in itertools.combinations(N, r)))
out['examples'] = examples
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else 'recheck_exact_lemmas.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
