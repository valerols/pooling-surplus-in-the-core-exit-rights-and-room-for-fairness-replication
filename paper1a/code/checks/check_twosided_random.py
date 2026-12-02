"""Random checks of the two-sided venture results (written by the proof independent check).

Draws 300 small ventures (3 or 4 members, 2 to 4 markets, s_t = 0 or > 0, eta = 1 or < 1, retention rho = 1 or < 1, with or without storage)
and checks: Lemma 1 (lem:value) (superadditivity, v >= 0, Equation 6 (eq:value) without storage), Theorem 1(b) (thm:existence(b)) (the split at the dual
prices adds up to V), Theorem 3(a) (thm:trade(a)) (iota(S) = c(S) - val(S) = x*(S) - v(S) >= 0), Theorem 2(c) (thm:duality(c)) against Program
Program 1 (prog:budget) for three members, and the two examples of thm:battery(a) (F 1 -> 11/15 and 0 -> 0.8).
Run: python checks/check_twosided_random.py   (about a minute)
"""
import numpy as np, itertools
from scipy.optimize import linprog
def cost(Z, K, b, s, eta, rho=1.0):
    T=len(Z);
    c=np.concatenate([b,-s,np.zeros(3*T)])
    Aeq=[];beq=[]
    for t in range(T):
        r=np.zeros(5*T); r[t]=1; r[T+t]=-1; r[2*T+t]=-1; r[3*T+t]=1; Aeq.append(r); beq.append(-Z[t])
    for t in range(T):
        r=np.zeros(5*T); r[2*T+t]=eta; r[3*T+t]=-1; r[4*T+t]=-1
        if t>0: r[4*T+t-1]=rho
        Aeq.append(r); beq.append(0)
    bounds=[(0,None)]*(4*T)+[(0,K)]*T
    res=linprog(c,A_eq=np.array(Aeq),b_eq=beq,bounds=bounds,method='highs')
    assert res.status==0; return res.fun
def dual(Z,K,b,s,eta,rho=1.0):
    T=len(Z)
    c=np.concatenate([np.array(Z,float),np.zeros(T),K*np.ones(T)])
    A=[];bb=[]
    for t in range(T):
        r=np.zeros(3*T); r[t]=1; A.append(r); bb.append(b[t])
        r=np.zeros(3*T); r[t]=-1; A.append(r); bb.append(-s[t])
        r=np.zeros(3*T); r[T+t]=eta; r[t]=-1; A.append(r); bb.append(0)
        r=np.zeros(3*T); r[t]=1; r[T+t]=-1; A.append(r); bb.append(0)
        r=np.zeros(3*T); r[T+t]=-1; r[2*T+t]=-1
        if t+1<T: r[T+t+1]=rho
        A.append(r); bb.append(0)
    bounds=[(None,None)]*(2*T)+[(0,None)]*T
    res=linprog(c,A_ub=np.array(A),b_ub=bb,bounds=bounds,method='highs')
    assert res.status==0
    return -res.fun, res.x[:T], res.x[2*T:]
def game(z,Kv,b,s,eta,rho=1.0):
    n=len(z); ci=[cost(z[i],Kv[i],b,s,eta,rho) for i in range(n)]
    v={}
    for r in range(1,n+1):
        for S in itertools.combinations(range(n),r):
            v[S]=sum(ci[i] for i in S)-cost(np.sum([z[i] for i in S],0),sum(Kv[i] for i in S),b,s,eta,rho)
    return ci,v
def budget(v,n,p):
    V=v[tuple(range(n))]; props=[S for S in v if len(S)<n]
    c=np.zeros(n+1); c[0]=1; A=[];bb=[]
    for S in props:
        r=np.zeros(n+1); r[0]=v[S]; 
        for i in S: r[1+i]=-1
        A.append(r); bb.append(0)
        r=np.zeros(n+1); r[0]=sum(p[i] for i in S)
        for i in S: r[1+i]=-1
        A.append(r); bb.append(sum(p[i] for i in S)-v[S])
    Ae=np.zeros((1,n+1)); Ae[0,0]=-V; Ae[0,1:]=1
    res=linprog(c,A_ub=A,b_ub=bb,A_eq=Ae,b_eq=[0],bounds=[(0,1)]+[(None,None)]*n,method='highs')
    assert res.status==0,(res.status,res.message,v)
    return 1-res.fun
rng=np.random.default_rng(1); worst=0; nb=0; nrho=0
for trial in range(300):
    n=int(rng.integers(3,5)); T=int(rng.integers(2,5))
    z=[np.round(rng.normal(0,1,T),2) for _ in range(n)]
    Kv=[float(rng.choice([0,0,rng.uniform(0,2)])) for _ in range(n)]
    s=np.round(rng.uniform(0,1,T),2)*rng.choice([0,1]); b=s+np.round(rng.uniform(0.05,1,T),2)
    eta=float(rng.choice([1.0,rng.uniform(0.3,1)]))
    rho=float(rng.choice([1.0,rng.uniform(0.3,1)]))
    ci,v=game(z,Kv,b,s,eta,rho); N=tuple(range(n)); V=v[N]
    cN,q,kap=dual(np.sum(z,0),sum(Kv),b,s,eta,rho)
    assert abs(cN-cost(np.sum(z,0),sum(Kv),b,s,eta,rho))<1e-6
    nrho+=rho<1 and sum(Kv)>0
    x=[ci[i]-(-q@z[i]-Kv[i]*kap.sum()) for i in range(n)]
    assert abs(sum(x)-V)<1e-6
    for S,val in v.items():
        iota=(sum(ci[i] for i in S)-val)-(-q@np.sum([z[i] for i in S],0)-sum(Kv[i] for i in S)*kap.sum())
        assert iota>-1e-6, (iota)
        assert abs(iota-(sum(x[i] for i in S)-val))<1e-6
        assert val>-1e-7
    for S in v:
        for S2 in v:
            if set(S)&set(S2): continue
            U=tuple(sorted(S+S2)); assert v[U]>=v[S]+v[S2]-1e-6
    if sum(Kv)==0:
        for S,val in v.items():
            sig=np.sum([np.maximum(z[i],0) for i in S],0); de=np.sum([np.maximum(-z[i],0) for i in S],0)
            assert abs(val-np.sum((b-s)*np.minimum(sig,de)))<1e-6
    if n==3 and V>1e-6:
        w=rng.uniform(0.1,1,3); p=V*w/w.sum()
        M=[V-v[tuple(j for j in N if j!=i)] for i in N]
        U=min([1]+[M[i]/p[i] for i in N if p[i]>M[i]+1e-12])
        pairs=[S for S in v if len(S)==2]; den=sum(max(sum(p[i] for i in S)-v[S],0) for S in pairs)
        r3=(2*V-sum(v[S] for S in pairs))/den if den>1e-12 else 9
        F=budget(v,3,p); assert abs(F-min(U,1,r3))<1e-5,(F,U,r3)
        nb+=1
print("random checks passed; n3 duality checks", nb, "; ventures with storage and retention below one", nrho)
b=np.ones(3); s=np.zeros(3)
for z,w in [([np.array([1,0,1.]),np.array([0,0,-2.]),np.array([1,-1,1.])],[1,1,2]),([np.array([0,0,0.]),np.array([1,1,-1.]),np.array([2,-2,0.])],[1,2,1])]:
    for K1 in [0,2]:
        ci,v=game(z,[K1,0,0],b,s,0.9); V=v[(0,1,2)]; p=V*np.array(w)/sum(w)
        print(K1, {k:round(val,4) for k,val in v.items() if len(k)>1}, "F=",round(budget(v,3,p),4))
