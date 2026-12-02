"""Independent check of a working note: exact check of the covariances of Lemma 3 (parts 1, 3, 4) by linear algebra.

eps ~ N(0, tau I_n), a ~ N(0, 1). R = (I - J/n) eps. For a set C of size j: S_C = 1_C' R, rho = (I_C - J_C/j) R_C.
The script forms the exact covariance matrices with rational arithmetic and checks Var R_i = tau (1 - 1/n),
Cov = -tau/n, Cov(R, eps_bar) = 0, Var S_C = j tau (1 - j/n), Var rho_i = tau (1 - 1/j), Cov(rho_i, rho_k) = -tau/j,
Cov(rho, S_C) = 0, and for part 4 Cov(rho_K, rho'_K') = 0, Cov(rho', S) = 0. No randomness.
"""
from fractions import Fraction as Fr
import itertools


def check(n, j, tau=Fr(1)):
    I = [[Fr(int(r == c)) for c in range(n)] for r in range(n)]
    P = [[I[r][c] - Fr(1, n) for c in range(n)] for r in range(n)]
    cov = lambda A, B: [[tau * sum(A[r][m] * B[c][m] for m in range(n)) for c in range(len(B))] for r in range(len(A))]
    CR = cov(P, P)
    assert all(CR[i][i] == tau * (1 - Fr(1, n)) for i in range(n))
    assert all(CR[i][k] == -tau / n for i in range(n) for k in range(n) if i != k)
    ebar = [[Fr(1, n)] * n]
    assert all(x == 0 for x in cov(P, ebar)[0] + [r[0] for r in cov(P, ebar)])
    C = list(range(j))
    Svec = [[sum(P[i][m] for i in C) for m in range(n)]]
    rho = [[P[i][m] - Fr(1, j) * Svec[0][m] for m in range(n)] for i in C]
    assert cov(Svec, Svec)[0][0] == j * tau * (1 - Fr(j, n))
    Cr = cov(rho, rho)
    assert all(Cr[a][a] == tau * (1 - Fr(1, j)) for a in range(j))
    assert all(Cr[a][b] == -tau / j for a in range(j) for b in range(j) if a != b)
    assert all(r[0] == 0 for r in cov(rho, Svec))
    if 2 <= j <= n - 2:
        Kc = list(range(j, n))
        rhop = [[P[l][m] + Fr(1, n - j) * Svec[0][m] for m in range(n)] for l in Kc]
        assert all(x == 0 for row in cov(rho, rhop) for x in row)
        assert all(r[0] == 0 for r in cov(rhop, Svec))
        Cp = cov(rhop, rhop)
        assert all(Cp[a][a] == tau * (1 - Fr(1, n - j)) for a in range(n - j))


count = 0
for n in range(3, 13):
    for j in range(2, n):
        check(n, j)
        count += 1
print(f'Lemma 3 covariances: all identities hold exactly for {count} pairs (n, j), 3 <= n <= 12, 2 <= j <= n - 1.')
