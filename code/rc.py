import numpy as np, ctypes as C, os, sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data'))
import generate as gen   # data/generate.py
L=C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'librc.so'))
D=np.ctypeslib.ndpointer(np.float64,flags='C'); I=np.ctypeslib.ndpointer(np.int32,flags='C'); d=C.c_double
L.reval.argtypes=[C.c_int,C.c_int,I,I,D,D,D,d,D,D,d,C.c_int,C.POINTER(d)]
L.plan.argtypes=[C.c_int,C.c_int,I,I,D,D,D,d,d,C.c_int,C.c_int,d,d,d,C.c_ulonglong,C.c_int,D,D,D,C.POINTER(d)]
class Model:
    """CSR transition model; rows k=s*A+a given as list of (idx,prob)."""
    def __init__(s,S,A,rows):
        s.S,s.A,s.rows=S,A,rows
        s.ptr=np.zeros(S*A+1,np.int32); s.ptr[1:]=np.cumsum([len(r[0]) for r in rows])
        s.idx=np.concatenate([np.asarray(r[0]) for r in rows]).astype(np.int32)
        s.p=np.concatenate([np.asarray(r[1],float) for r in rows])
    def ev(s,c,pi,sigma,tol=1e-11,maxit=200000):
        h=np.zeros(s.S);f=np.zeros(s.S*s.A);g=d()
        s.it=L.reval(s.S,s.A,s.ptr,s.idx.copy(),s.p.copy(),np.ascontiguousarray(c,float).ravel(),np.ascontiguousarray(pi,float).ravel(),sigma,h,f,tol,maxit,C.byref(g))
        return g.value,h
    def sample(s,N,rng): return Model(s.S,s.A,gen.sample_rows(s.rows,N,rng))
    def ends(s,R,U,sigma):
        """exact deterministic optimal policies for r alone and for u alone (ties broken by the other criterion)"""
        P=gen.to_dense(s.S,s.A,s.rows);out=[]
        for a,b in ((R,U),(U,R)): out.append(np.eye(s.A)[gen.robust_opt(P,b,sigma,gen.robust_opt(P,a,sigma)[1])[1].argmax(1)])
        return out
    def _ral(s,R,U,sigma,tau,T,starts,eta,rho,beta,seed,constrained):
        n=T*starts;GR=np.zeros(n);GU=np.zeros(n);PI=np.zeros((n,s.S,s.A));H=d()
        L.plan(s.S,s.A,s.ptr,s.idx.copy(),s.p.copy(),np.ascontiguousarray(R,float).ravel(),np.ascontiguousarray(U,float).ravel(),sigma,tau,T,starts,eta,rho,beta,seed+1,int(constrained),GR,GU,PI,C.byref(H))
        return GR,GU,PI,H.value
    def plan(s,R,U,sigma,tau,T=400,starts=6,eta=None,rho=50.,beta=2.,seed=0,constrained=True,tails=True,spread=True):
        """RAL-NPG candidates (g_r, g_u, policies, largest span). With eta=None and sigma>0 the constrained starts are split over step sizes
        1, 10, 100 (small rewards need large steps) and, if spread, over two kinds of target: tau itself, and levels spread between
        g_u of the reward-optimal policy and max g_u, since the two policies of the best mix often sit far from tau.
        A given eta means every start uses that step and aims at tau. tails adds the end points of the frontier."""
        if not constrained or sigma==0: return s._ral(R,U,sigma,tau,T,starts,eta or 1.,rho,beta,seed,constrained)
        E=s.ends(R,U,sigma);r,u=[[s.ev(c,p,sigma) for p in E] for c in (R,U)];lo,hi=u[0][0],u[1][0]
        if eta is not None: G=[(eta,tau)]
        elif spread: G=[(1.,tau),(10.,lo+.5*(hi-lo)),(100.,tau),(100.,lo+.25*(hi-lo)),(10.,tau),(1.,lo+.75*(hi-lo))]
        else: G=[(1.,tau),(100.,tau),(10.,tau)]
        out=[s._ral(R,U,sigma,t,T,m,e,rho,beta,seed+1000003*q,True) for q,(e,t) in enumerate(G) if (m:=(starts+len(G)-1-q)//len(G))]
        if tails:
            # RAL-NPG iterates cluster around their target, so best_mix may not span the frontier. Add both end points (max r alone, max u alone):
            # the unconstrained runs towards them, then the exact optima as the last two candidates.
            k=(T,min(starts,6),eta or 1.,rho,beta,seed,False);a=s._ral(R,U,sigma,0,*k);b=s._ral(U,R,sigma,0,*k)
            out+=[a,(b[1],b[0],b[2],b[3]),(np.array([x[0] for x in r]),np.array([x[0] for x in u]),np.array(E),max(span(x[1]) for x in r+u))]
        return (*[np.concatenate([o[i] for o in out]) for i in range(3)],max(o[3] for o in out))
def dense(P):
    S,A,_=P.shape
    return Model(S,A,gen.to_rows(P))
def span(h): return float(h.max()-h.min())
L.batch.argtypes=[C.c_int,C.c_int,I,I,D,D,D,d,C.c_int,D,d,D,D]
def batch(M,R,U,PI,sigma,tol=1e-9):
    n=len(PI);a=np.zeros(n);b=np.zeros(n)
    L.batch(M.S,M.A,M.ptr,M.idx.copy(),M.p.copy(),np.ascontiguousarray(R,float).ravel(),np.ascontiguousarray(U,float).ravel(),sigma,n,np.ascontiguousarray(PI,float).ravel(),tol,a,b);return a,b
def frontier(gr,gu):
    """indices of the upper-right concave envelope, ordered by decreasing gu (increasing gr)"""
    H=[]
    for i in np.lexsort((-gr,-gu)):
        if H and gr[i]<=gr[H[-1]]: continue
        while len(H)>=2:
            a,b=H[-2],H[-1]
            if (gr[b]-gr[a])*(gu[b]-gu[i])<=(gr[i]-gr[b])*(gu[a]-gu[b]): H.pop()
            else: break
        H.append(i)
    return np.array(H)
def best_mix(gr,gu,tau):
    """max sum w g_r s.t. sum w g_u>=tau : returns (indices, weights, feasible)"""
    H=frontier(gr,gu)
    if gu[H[0]]<tau: return [int(np.argmax(np.where(gu>=gu.max()-1e-6,gr,-9)))],[1.],False   # safest policy; among numerical ties, the best reward
    if gu[H[-1]]>=tau: return [H[-1]],[1.],True
    k=np.nonzero(gu[H]>=tau)[0][-1];a,b=H[k],H[k+1];w=(tau-gu[b])/(gu[a]-gu[b])
    return [a,b],[w,1-w],True
def best_single(gr,gu,tau):
    f=gu>=tau
    return (int(np.argmax(np.where(f,gr,-9))),True) if f.any() else (int(np.argmax(gu)),False)
