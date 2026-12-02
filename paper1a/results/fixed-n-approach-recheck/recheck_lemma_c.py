"""Independent check, check of Lemma C by enumeration, n = 2 to 5.  Written by the independent checker; imports recheck_structure only.

For every minimal balanced collection: can its support be split into two chains (two families totally ordered by
inclusion)?  This holds iff the graph that joins two groups when neither contains the other is bipartite.
Lemma C says that a minimal balanced collection with this property is a partition into two groups.
A failure would be a collection with three or more groups whose support splits into two chains.
"""
import itertools, json
import recheck_structure as A

def bipartite(sub):
    k = len(sub); adj = {i: [j for j in range(k) if j != i and not (sub[i] <= sub[j] or sub[j] <= sub[i])] for i in range(k)}
    col = {}
    for s in range(k):
        if s in col: continue
        col[s] = 0; stack = [s]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in col: col[v] = 1 - col[u]; stack.append(v)
                elif col[v] == col[u]: return False
    return True

out = {}; lines = []
for n in range(2, 6):
    MB = A.minimal_balanced(n)
    two = [sub for sub, lam in MB if bipartite(sub)]
    bad = [sub for sub in two if not (len(sub) == 2 and not (sub[0] & sub[1]))]
    cuts = 2 ** (n - 1) - 1
    lines.append(f"n = {n}: {len(MB)} minimal balanced collections, {len(two)} with support in two chains, "
                 f"{cuts} partitions into two groups, counterexamples to Lemma C: {len(bad)}")
    out[n] = {"collections": len(MB), "two_chain": len(two), "partitions": cuts, "counterexamples": len(bad)}
open("lemma_c_recheck.txt", "w").write("\n".join(lines) + "\n"); open("lemma_c_recheck.json", "w").write(json.dumps(out, indent=1))
print("\n".join(lines))
