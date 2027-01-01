# E3: statistical separation on the lower-bound family (plug-in learner, exact planning).
# Metric: gap to the TRUE Pareto frontier at the achieved utility level (scalar calibration noise only slides along the frontier).
from gadgets import *
import json,time
eps=.5
def xprefix(order,k):
    n=len(order);x=np.zeros(n);f=int(np.floor(k));x[order[:f]]=1
    if f<n: x[order[f]]=k-f
    return x
def bis(fn,tau,n,it=30):       # largest k with fn(k)>=tau, fn decreasing
    lo,hi=0.,float(n)
    for _ in range(it):
        k=(lo+hi)/2
        if fn(k)>=tau: lo=k
        else: hi=k
    return lo
def one(n,sg,N,sd,mode):
    rng=np.random.default_rng([n,N,sd,int(1/sg)])
    th=gen.lb_theta(n,rng);q=gen.lb_q(th,eps)
    M,r,u=lb_instance(n,sg,q);E=M.sample(N,rng)
    def emp(row,base):
        ix,p=E.rows[row*2];v=np.zeros(n);k=(ix>=base)&(ix<base+n);v[ix[k]-base]=p[k];return v
    qh=emp(0,LB0);ph=emp(1,LB0+n);s=sg if mode=='rc' else 0.
    wr=ph*sg if mode=='rc' else ph*sg+qh/4;wu=ph*sg+qh/4
    key=np.where(wr>0,wu/np.maximum(wr,1e-300),np.where(wu>0,1e300,1.));order=np.lexsort((rng.random(n),key))
    best=np.argsort(th,kind='stable')     # true optimal order: cheap leaves (theta=-1) first
    if mode=='rc':
        fr=lambda x:lb_gr(x.mean(),sg);fu=lambda x:lb_gu(x.mean(),q@x,sg)
    else:
        fr=lambda x:M.ev(r,lb_pi(n,x),0.,tol=1e-10)[0];fu=lambda x:M.ev(u,lb_pi(n,x),0.,tol=1e-10)[0]
    tau=fu((th<0).astype(float))
    x=xprefix(order,bis(lambda k:E.ev(u,lb_pi(n,xprefix(order,k)),s,tol=1e-9)[0],tau,n,22))
    gap=fr(xprefix(best,bis(lambda k:fu(xprefix(best,k)),fu(x),n)))-fr(x)
    out=[gap,max(fr((th<0).astype(float))-fr(x),tau-fu(x),0)]
    return out
if __name__=='__main__':
    out=[];t=time.time();NS=[100,300,1000,3000,10000,30000,100000,300000,1000000]
    for mode,sg,ns in [('rc',1/16,[8,32,128,512]),('rc',1/50,[8,32,128,512]),('nr',1/16,[8,512])]:
        for n in ns:
            for N in NS:
                Z=np.array([one(n,sg,N,sd,mode) for sd in range(40)]);out.append(dict(mode=mode,sg=sg,n=n,N=N,m=Z.mean(0).tolist(),s=(Z.std(0)/np.sqrt(40)).tolist()))
            print(mode,round(sg,4),n,'pareto',[round(o['m'][0]*1e3,2) for o in out[-9:]],round(time.time()-t),flush=True)
    json.dump(out,open(gen.output('KB3','r_sep.json'),'w'))
