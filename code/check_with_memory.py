"""Kiểm tra KB40: lõi C của Sauté (saute.c) so với bản Python độc lập (đối thủ giải bằng quy hoạch tuyến tính), và quãng T bước xấu nhất so với phép tính trực tiếp.
Chạy: python3 check_with_memory.py (vài giây; cần libsaute.so)."""
from e26_with_memory import *
from scipy.optimize import linprog
def tvlp(p,H,sg):
    n=len(p); r=linprog(np.r_[H,np.zeros(n)],A_ub=np.r_[np.c_[np.eye(n),-np.eye(n)],[np.r_[np.zeros(n),np.ones(n)]]],b_ub=np.r_[p,sg],A_eq=[np.r_[np.ones(n),np.zeros(n)]],b_eq=[1.]); return r.fun     # q <= p + d, sum d <= sigma
rng=np.random.default_rng(0); worst_=0.
for trial in range(12):
    S,A,T=3,2,5; sg=[0.,.1,.25][trial%3]; P=rng.dirichlet(np.ones(S),(S,A)); R=rng.random((S,A)); U=rng.random((S,A)); M=dense(P); dz=.25; K=int(T*.5/dz)+1; pen=[0.,1.][trial%2]; safe=np.array([0,1,0],np.int32); u=flat(U)
    pol=np.zeros(T*K*S,np.int8); W=rng.random((K+1,S)); V=W.copy(); X=W.copy(); Z.saute(S,A,M.ptr,M.idx,M.p,sg,flat(R),u,K,dz,pen,safe,0,T,W,pol,1); Y=X.copy(); Z.saute(S,A,M.ptr,M.idx,M.p,sg,flat(U),u,K,dz,0.,safe,0,T,Y,pol,0)
    def nxt(V,k,s,a):
        if k==K: return V[K]
        y=k-(1-U[s,a])/dz
        if y<-1e-9: return V[K]
        y=max(y,0); j=min(int(y),K-2); return (1-(y-j))*V[j]+(y-j)*V[j+1]
    pl=np.zeros((T,K+1,S),int); 
    for t in range(T-1,-1,-1):
        n=V.copy()
        for k in range(K+1):
            for s in range(S):
                q=[(R[s,a] if k<K else -pen)+tvlp(P[s,a],nxt(V,k,s,a),sg) if k<K or a==safe[s] else -9e9 for a in range(A)]; n[k,s]=max(q); pl[t,k,s]=int(np.argmax(q))
        V=n
    for t in range(T-1,-1,-1): X=np.array([[U[s,pl[t,k,s]]+tvlp(P[s,pl[t,k,s]],nxt(X,k,s,pl[t,k,s]),sg) for s in range(S)] for k in range(K+1)])
    worst_=max(worst_,abs(V-W).max(),abs(X-Y).max())
print(f'C so với Python + LP, 12 bài: lệch nhiều nhất {worst_:.1e}', 'ĐẠT' if worst_<1e-8 else 'HỎNG')
# hàng đợi ảo lập với đúng sigma và đúng P phải trùng chính sách nhớ nợ, và không vượt OPT_H
for n in ('crs','queue_L5'):
    P,R,U,tau=problem(n,0,.1,.5); M=dense(P); from e8_memory import best; o=best()[n,0,.1,.5]
    for s0 in (1e-3,.1):
        c=Debt(M,R,U,tau,s0,300.); c.sigma=.1; g=worst(M,R,c)[0]; h=worst(M,U,c)[0]; print(f'{n} lập với sigma={s0}: J_r {g:.5f} <= OPT {o:.5f}, J_u - tau = {h-tau:+.1e}', 'ĐẠT' if g<=o+1e-6 else 'HỎNG')
