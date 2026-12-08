"""Independent check of Lemma 139 (lem:variances-closed) and Step 2 of the proof of Proposition 7 (prop:variances-inexact)
(paper1a/theory/a-beyond-normal.tex). Numerical attempts to break the closed forms (a) to (c), the bound (d) and the
limit of Step 2, plus a symbolic check of the bracket identity of Step 2. Evidence, not proof.
Master seed 20261207 (numpy default_rng). Independent check: a working note
Run from paper1a: python code/checks/check_review_variances.py (about one minute).
"""
import numpy as np, sympy as sp
f0=1/np.sqrt(2*np.pi)
rng=np.random.default_rng(20261207)
def closed(tau,S):
    n=len(tau); s=len(S); tS=tau[S].sum(); tN=tau.sum()
    AS=np.sqrt(s*s+tS); AN=np.sqrt(n*n+tN); BS=(s*n+tS)/AN
    NS=(n-s)**2*tS+s*s*(tN-tS)+tS*(tN-tS)
    return f0*(AS-BS), f0*NS/(AN**2*(AS+BS))
tau=np.array([0.,0.3,1.2,0.5,2.0]); n=len(tau); S=np.array([0,2,3]); M=2_000_000
a=rng.standard_normal(M); z=a[:,None]+rng.standard_normal((M,n))*np.sqrt(tau)
ZN=z.sum(1); x=np.where(ZN[:,None]<0,np.maximum(z,0),np.maximum(-z,0))
zS=z[:,S]; v=np.minimum(np.maximum(zS,0).sum(1),np.maximum(-zS,0).sum(1))
iota=x[:,S].sum(1)-v
print("MC iota",iota.mean(),"+-",iota.std()/np.sqrt(M),"closed",closed(tau,S))
beta=np.sqrt(1+tau)-1; AN=np.sqrt(n*n+tau.sum())
print("MC x*",x.mean(0)); print("closed x*",f0*(1+beta-(n+tau)/AN))
for tmax in [0.5,2.0,10.0]:
  for n in [2,3,5,10,100,1000,10000]:
    worst=0
    for rep in range(200):
        t=rng.uniform(0,tmax,n); t[rng.integers(n)]=rng.choice([0,tmax])
        if rep%3==0: t[:]=rng.choice([0,tmax],n)
        for i in [0,int(np.argmax(t)),int(np.argmin(t))]:
            S=np.delete(np.arange(n),i)
            worst=max(worst,n*abs(n*closed(t,S)[1]-f0*t[i]/2))
    print("tmax",tmax,"n",n,"n*err",round(worst,4))
q=np.array([.25,.25,.25,.25]); tc=np.array([.04,.04,.16,.16]); J=[2,3]
tb=(q*tc).sum(); qJ=q[J].sum(); tJ=(q[J]*tc[J]).sum()/qJ
rho=1-qJ**2*(tJ-tb)/((1-qJ)*tb)
for n in [40,400,4000,40000]:
    t=np.repeat(tc,n//4); B=np.arange(n//2)
    val=closed(t,B)[1]+sum(closed(t,np.delete(np.arange(n),i))[1] for i in [0])*len(B)
    print(n,val,f0*tb/2*rho)
qs,tbs,tJs=sp.symbols('q tb tJ')
br=qs**2*(tbs-qs*tJs)+(1-qs)**2*qs*tJs+(1-qs)*(tbs-qs*tJs)
print(sp.expand(br-((1-qs)*tbs-qs**2*(tJs-tbs))))
