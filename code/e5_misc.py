# E1 span; planner validation on HELD-OUT seeds; prevalence of TS advantage; hardness gadget

import json, time
from gadgets import *
out={};t=time.time()
# E1: span vs 1/sigma, and contraction rate of robust RVI
rng=np.random.default_rng(0);doms={'multi':gen.multichain(6,2,seed=1),'garnet':gen.garnet(10,3,4,seed=1000)[:2],'machine':gen.machine(8)[:2]}
sig=[.02,.05,.1,.2,.3,.5];E={}
for k,(P,R) in doms.items():
    S,A=R.shape;M=dense(P);pol=np.r_[rng.dirichlet(np.ones(A)*.3,size=(150,S)),np.eye(A)[rng.integers(A,size=(150,S))]]
    E[k]=[max(span(M.ev(R,p,s)[1]) for p in pol) for s in sig]
out['span']=dict(sig=sig,**E);print({k:np.round(np.array(v)*np.array(sig),3) for k,v in E.items()})
# grid on tiny MDPs, seeds never used for tuning
g=np.linspace(0,1,41);X=np.array(np.meshgrid(g,g,g,indexing='ij')).reshape(3,-1).T;PI=np.stack([X,1-X],-1)
rows=[];adv=[]
for seed in range(200,240):
    P,R,U=gen.garnet(3,2,2,seed=seed);M=dense(P);s=.1;gr,gu=batch(M,R,U,PI,s,tol=1e-8)
    u0=gu[gr.argmax()];tau=u0+.5*(gu.max()-u0);i,_=best_single(gr,gu,tau);ix,w,_=best_mix(gr,gu,tau);ts=float(np.dot(w,gr[ix]))
    p=M.plan(R,U,s,tau,T=600,starts=20,seed=seed);jx,v,ok=best_mix(p[0],p[1],tau);pt=float(np.dot(v,p[0][jx]))
    H=frontier(gr,gu);o=np.argsort(-gu);best=np.maximum.accumulate(gr[o]);gap=np.interp(gu[o],gu[H][::-1],gr[H][::-1])-best
    rows.append((seed,tau,float(gr[i]),ts,pt,ok));adv.append(float(gap.max()))
d_=np.array([r[4]-r[3] for r in rows]);print('planner TS - grid TS: min %.4f median %.4f max %.4f feasible %d/40'%(d_.min(),np.median(d_),d_.max(),sum(r[5] for r in rows)))
adv=np.array(adv);print('max frontier gap TS-stationary: median %.4f, >0.01: %d/40, >0.03: %d/40, max %.4f'%(np.median(adv),(adv>.01).sum(),(adv>.03).sum(),adv.max()),round(time.time()-t))
out['val']=rows;out['adv']=adv.tolist()
# hardness gadget: V(k)=max g_u s.t. mean x>=k/n  (multistart projected ascent + all vertices)
from scipy.optimize import minimize
s=1/64;hard={}
for name,nb in GR.items():
    n=len(nb);M,r,u=hard_instance(nb,s);ds=hard_const(s)[1];al=alpha(nb);Vk=[]
    vert=np.array([[b>>i&1 for i in range(n)] for b in range(1<<n)],float);pv=np.stack([hard_pi(x) for x in vert]);_,gv=batch(M,r,u,pv,s)
    for k in range(1,n+1):
        m=vert.sum(1)==k;b=gv[m].max();rg=np.random.default_rng(k)
        def f(x): return -M.ev(u,hard_pi(np.clip(x,0,1)),s,tol=1e-12)[0]*1e3
        for q in range(6):
            x0=rg.uniform(size=n);x0*=k/x0.sum();o=minimize(f,np.clip(x0,0,1),bounds=[(0,1)]*n,constraints={'type':'ineq','fun':lambda x:x.sum()-k},method='SLSQP',options=dict(maxiter=60,ftol=1e-10))
            if o.x.sum()>=k-1e-7: b=max(b,-o.fun/1e3)
        Vk.append(float((Phi(k/n,s)-b)*6*n/(ds*s)))
    hard[name]=dict(n=n,alpha=al,cost=Vk);print(name,'alpha',al,np.round(Vk,2),round(time.time()-t),flush=True)
out['hard']=hard;
for kb,ks in dict(KB4=('adv','hard'),KB5=('span',),KB6=('val',)).items(): json.dump({k:out[k] for k in ks},open(gen.output(kb,'r_misc.json'),'w'))
