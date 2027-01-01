# E2: time-sharing vs stationary (exhaustive grid on tiny MDPs) + epoch-based robust DP

import rcamdp as old, json
from rc import *
def grid(m): 
    g=np.linspace(0,1,m);X=np.array(np.meshgrid(g,g,g,indexing='ij')).reshape(3,-1).T
    return np.stack([X,1-X],-1)
out={}
for seed,sg in [(12,.2),(23,.1)]:
    P,R,U=gen.garnet(3,2,2,seed=seed);M=dense(P);PI=grid(81);gr,gu=batch(M,R,U,PI,sg)
    H=frontier(gr,gu)
    o=np.argsort(-gu);best=np.maximum.accumulate(gr[o]);gap=np.interp(gu[o],gu[H][::-1],gr[H][::-1])-best;k=np.argmax(gap);tau=gu[o][k]
    ix,w,_=best_mix(gr,gu,tau);print(seed,sg,'tau %.4f stationary %.4f TS %.4f'%(tau,best[k],np.dot(w,gr[ix])),PI[ix][:,:,0],w)
    # epoch DP: robust value of the cyclic schedule, worst state, vs cycle length
    def L_(pi,c,v): return (pi*(c+old.robust_backup(P,v,sg)[0])).sum(1)
    dp=[]
    for Mlen in [10,20,50,100,200,500,1000,2000]:
        m=[int(round(w[0]*Mlen))];m.append(Mlen-m[0]);res=[]
        for c,g in ((R,gr),(U,gu)):
            v=np.zeros(3);cyc=max(4,4000//Mlen)
            for _ in range(cyc):
                for i in (1,0):
                    for _ in range(m[i]): v=L_(PI[ix[i]],c,v)
            tgt=(m[0]*g[ix[0]]+m[1]*g[ix[1]])/Mlen
            res.append(max(abs(v/(cyc*Mlen)-tgt)))
        dp.append((Mlen,max(res),2/(sg*Mlen)));print('  M',Mlen,'err %.5f bound %.5f'%dp[-1][1:])
    sub=np.random.default_rng(0).choice(len(gr),6000,replace=False)
    out[f'{seed}']=dict(sg=sg,tau=tau,st=best[k],ts=float(np.dot(w,gr[ix])),mix=[[gr[i],gu[i]] for i in ix],w=list(w),dp=dp,
        cloud=np.c_[gu[sub],gr[sub]].round(5).tolist(),hull=np.c_[gu[H],gr[H]].tolist(),pareto=np.c_[gu[o],best][::50].tolist())
json.dump(out,open(gen.output('KB4','r_ts.json'),'w'))
