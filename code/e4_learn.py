# E4: learning on 20 random Garnet MDPs and the machine-maintenance MDP

import json, sys, time
from rc import *
from scipy.optimize import linprog
import scipy.sparse as sp
sg=.1;dl=.1
def lp_camdp(M,R,U,tau):
    """exact non-robust CAMDP via occupancy LP; transient states completed with the LP duals"""
    S,A=M.S,M.A;n=S*A;rows=np.repeat(np.arange(n),np.diff(M.ptr));Pm=sp.csr_matrix((M.p,(rows,M.idx)),shape=(n,S)).toarray()
    E=np.zeros((n,S));E[np.arange(n),np.repeat(np.arange(S),A)]=1
    o=linprog(-R.ravel(),A_ub=-U.ravel()[None],b_ub=[-tau],A_eq=np.r_[(E-Pm).T,np.ones((1,n))],b_eq=np.r_[np.zeros(S),1],method='highs')
    if o.status!=0: return None
    d_=np.maximum(o.x,0).reshape(S,A);m=d_.sum(1);lam=-o.ineqlin.marginals[0];h=-o.eqlin.marginals[:S]
    Q=(R.ravel()+lam*U.ravel()+Pm@h).reshape(S,A);pi=np.eye(A)[Q.argmax(1)]
    k=m>1e-9;pi[k]=d_[k]/m[k,None];return pi
def etaN(S,A,N): return np.sqrt((S*np.log(2)+np.log(S*A/dl))/(2*N))
def practical(S,A,N): return np.sqrt(np.log(2*S*A/dl)/(2*N))
def go(P,R,U,Ns,seeds,tag,inst):
    M=dense(P);S,A=R.shape
    r0=M.plan(R,U,sg,0,T=500,starts=6,constrained=False);i=np.argmax(r0[0]);u0=r0[1][i]
    r1=M.plan(U,R,sg,0,T=500,starts=6,constrained=False);um=r1[0].max();tau=u0+.5*(um-u0)
    ref=M.plan(R,U,sg,tau,T=800,starts=48,seed=999);gr=np.r_[ref[0],r0[0],r1[1]];gu=np.r_[ref[1],r0[1],r1[0]]
    ix,w,_=best_mix(gr,gu,tau);OPT=float(np.dot(w,gr[ix]));st,_=best_single(gr,gu,tau)
    out=dict(tag=tag,inst=inst,tau=tau,OPT=OPT,OPTst=float(gr[st]),umax=float(um),runs=[])
    true=lambda pis,w:(sum(a*M.ev(R,p,sg,tol=1e-10)[0] for a,p in zip(w,pis)),sum(a*M.ev(U,p,sg,tol=1e-10)[0] for a,p in zip(w,pis)))
    for N in Ns:
        for k in range(seeds):
            E=M.sample(N,np.random.default_rng([inst,N,k]));res={}
            g0=E.plan(R,U,sg,tau,T=600,starts=20,seed=k);H=min(g0[3],1/sg)
            for nm,dlt in [('relaxed',0.),('strict',H*practical(S,A,N)),('strict-th',H*etaN(S,A,N))]:
                g=g0 if dlt==0 else E.plan(R,U,sg,tau+dlt,T=600,starts=20,seed=k)
                ix,w,ok=best_mix(g[0],g[1],tau+dlt);a,b=true([g[2][i] for i in ix],w);res[nm]=(OPT-a,max(0,tau-b),ok)
            g=E.plan(R,U,sg,tau,seed=k,constrained=False);a,b=true([g[2][np.argmax(g[0])]],[1.]);res['rob-unc']=(OPT-a,max(0,tau-b),True)
            pi=lp_camdp(E,R,U,tau)
            if pi is None: res['nonrob']=(np.nan,np.nan,False)
            else: a,b=true([pi],[1.]);res['nonrob']=(OPT-a,max(0,tau-b),True)
            out['runs'].append(dict(N=N,k=k,**{m:[float(v[0]),float(v[1]),bool(v[2])] for m,v in res.items()}))
    return out
if __name__=='__main__':
    t=time.time();which=sys.argv[1];O=[]
    if which=='garnet':
        for s in range(20):
            P,R,U=gen.garnet(10,3,4,seed=1000+s);O.append(go(P,R,U,[30,100,300,1000,3000,10000],5,'garnet',s));o=O[-1]
            print(s,'tau %.3f OPT_TS %.4f OPT_st %.4f'%(o['tau'],o['OPT'],o['OPTst']),round(time.time()-t),flush=True);json.dump(O,open(gen.output('KB2','r_garnet.json'),'w'))
    else:
        P,R,U=gen.machine(8);O.append(go(P,R,U,[30,100,300,1000,3000,10000],20,'machine',0));json.dump(O,open(gen.output('KB2','r_machine.json'),'w'));o=O[0]
        print('machine tau %.3f OPT_TS %.4f OPT_st %.4f'%(o['tau'],o['OPT'],o['OPTst']),round(time.time()-t))
