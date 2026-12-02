"""Independent check of Corollary 11 (cor:joint) (7 Nov 2026): deterministic checks of the algebra reconstructed from statements only.
Exact formulas: h from Lemma gn(a), F_inf from Proposition gnw(a), phi_n from Proposition isolation-exact.
Deterministic (no random draws except the weight vectors, seed 20261107). Run: python check_cor_joint_algebra.py"""
import math, random
random.seed(20261107)
def h(s, tau): return (s*math.sqrt(1+tau) - math.sqrt(s*s + s*tau))/math.sqrt(2*math.pi)
worst = {}
def upd(k, v):
    worst[k] = max(worst.get(k, -1e300), v)
for tau in [0.01, 0.0625, 0.25, 1.0, 4.0, 25.0]:
    beta = math.sqrt(1+tau) - 1; c0 = tau/(2*math.sqrt(2*math.pi))
    for n in [2, 3, 5, 10, 31, 100, 317, 1000]:
        hn = h(n, tau)
        upd('h/n upper viol', hn/n - beta/math.sqrt(2*math.pi))
        upd('h/n lower viol', (beta - tau/(2*n))/math.sqrt(2*math.pi) - hn/n)
        upd('Step2 h>=beta n/2 viol', beta*n/2 - hn)
        if n >= tau/beta: upd('repair2 h>=beta n/(2sqrt2pi) viol', beta*n/(2*math.sqrt(2*math.pi)) - hn)
        for rep in range(200):
            w = [random.uniform(1, 1+random.choice([0.3, 1, 3])) for _ in range(n)]
            if rep % 3 == 0: w = [random.choice([1.0, 2.0]) for _ in range(n)]
            W = sum(w); wb = W/n
            MAD = sum(abs(x/wb - 1) for x in w)/n
            if MAD < 1e-12: continue
            ws = sorted(w, reverse=True); A = [x for x in w if x > wb]; ts = len(A)
            if ts == 0 or ts == n: continue
            phi = lambda s: s*hn/n - h(s, tau)
            dA = hn*(sum(A)/W - ts/n)
            upd('d(A)=h MAD/2 err', abs(dA - hn*MAD/2))
            E = hn - h(ts, tau) - h(n-ts, tau); D = hn*sum(A)/W - h(ts, tau)
            upd('E=phi+phi err', abs(E - phi(ts) - phi(n-ts)))
            upd('D=d+phi err', abs(D - dA - phi(ts)))
            admissible = hn*sum(A)/W > hn - h(n-ts, tau)
            if n > 2*tau/(beta*MAD) and n >= tau/beta and not admissible: upd('admissibility claim viol', 1)
            if n >= tau/beta:
                upd('C3 bound viol', n*E/D - (tau/(beta*MAD) + tau**2/(beta**2*MAD*n)))
            best = 1.0; P = 0.0
            for t in range(1, n):
                P += ws[t-1]
                Pt = hn*P/W
                if Pt > hn - h(n-t, tau):
                    best = min(best, (hn - h(n-t, tau) - h(t, tau))/(Pt - h(t, tau)))
            if admissible: upd('F_inf<=E/D viol', best - E/D)
            Lb = hn*MAD; Pib = (n-1)*hn - n*h(n-1, tau)
            kap = 2/(math.sqrt(1+tau/(n-1)) + math.sqrt(1+tau/n))
            upd('Pibar=c0 kappa err', abs(Pib - c0*kap))
            upd('r_inf>1 viol', best*Lb/(2*Pib) - 1)
for k, v in worst.items(): print(f'{k:40s} {v: .3e}  ({"OK" if v <= 1e-9 else "VIOLATED"})')
