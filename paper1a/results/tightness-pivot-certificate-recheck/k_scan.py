"""Independent check of a working note: the floor of Theorem 8 for every number k of weight-two members,
2 <= k <= n - 2 (the note's table uses k = floor(n/2) only).

gamma and q_groups do not depend on k (Theorem 6 does not use the weights), so they are taken from the note's record
(and were recomputed independently in my_quad_cells*.jsonl). For each k, rho (level 0.002) and the member events are
evaluated with the note's own functions aux and member_expo of paper1a/code/checks/pivotfloor_table.py (the recheckor's
my_quad.py agreed with them to 4e-6 in T log M for these moments at k = floor(n/2), and is too slow for a bisection
over rho). The floor is gamma/(1 + gamma rho) if q_groups + 0.002 + q_members <= 0.05. COMPUTED, not certified.

Usage: python k_scan.py OUT.jsonl TAU N T
"""
import json, math, sys
sys.path.insert(0, '../../code/checks')
from pivotfloor_table import aux, member_expo

path, tau, n, T = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
fn = '../tightness-pivot-certificate/table_tau%s.jsonl' % ('0.0625' if tau == 0.0625 else '1')
rec = [json.loads(l) for l in open(fn) if json.loads(l)['n'] == n and json.loads(l)['T'] == T][0]
gam, qg = rec['full']['gamma'], rec['full']['fail_groups']
with open(path, 'a') as fh:
    for k in range(2, n - 1):
        ax = aux(n, T, tau, k, gam)
        eK, eKc = member_expo(n, T, tau, k, gam, -gam)
        qm = k * math.exp(min(eK, 50)) + (n - k) * math.exp(min(eKc, 50))
        total = qg + 0.002 + qm
        ok = math.isfinite(ax['rho']) and total <= 0.05
        out = dict(n=n, tau=tau, T=T, k=k, gamma=gam, q_groups=qg, rho=ax['rho'], rho_means=ax['rho_means'],
                   q_members=qm, total=total, floor=gam / (1 + gam * ax['rho']) if ok else None)
        fh.write(json.dumps(out) + '\n'); fh.flush()
        print(out, flush=True)
