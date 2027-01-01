"""Kiểm tra Định lý 29 và cận trên theo khối (ceiling) bằng mã Python viết riêng, không dùng mã C của lá chắn khi chấm.
MDP ngẫu nhiên nhỏ; luật NGẪU NHIÊN trong số hành động được phép (định lý đúng với mọi luật), và luật tối ưu của mã C."""
from shield import *
rng=np.random.default_rng(29); sg=.1; worst_gap=np.inf; dv=dw=0; nb=0; tight=0
def tvmin(p,H):
    o=np.argsort(-H); q=p.copy(); left=sg
    for j in o:
        x=min(q[j],left); q[j]-=x; left-=x
    q[H.argmin()]+=sg-left; return q@H
def step(P,c,h,f,ell,K,dz,W,pol):
    S=len(h); v=np.zeros((K,S)); B=(K-1)*dz
    for k in range(K):
        for s in range(S):
            a,th=pol[k][s]; z=k*dz+ell[s,a]; assert z<=B+1e-8
            t=min(1.,max(0.,(B-z)/max(f[s,a]-h.min(),1e-12))) if th else 0.
            y=np.maximum(0,z-t*(h-f[s,a]))/dz; assert y.max()<=K-1+1e-7; y=np.minimum(y,K-1); j=np.minimum(y.astype(int),K-2); w=y-j; H=(1-w)*W[j,np.arange(S)]+w*W[j+1,np.arange(S)]; v[k,s]=c[s,a]+tvmin(P[s,a],H)
    return v
for it in range(24):
    S,A=int(rng.integers(3,6)),int(rng.integers(2,4)); P=rng.dirichlet(np.full(S,.4),(S,A)); R,U=rng.random((S,A)),rng.random((S,A)); M=dense(P); gu=solve(M,U,sg)[0]; tau1=gu*rng.uniform(.7,1); B=rng.uniform(.3,5); K=9
    s=Shield(M,R,U,tau1,sg,B,K=K).solve(3000,1e-9); h,f,ell=s.h,s.f.reshape(S,A),s.ell.reshape(S,A); assert (ell.min(1)<=1e-9).all() and h.max()<=0
    f2=np.array([[tvmin(P[x,a],h) for a in range(A)] for x in range(S)]); assert abs(f-f2).max()<1e-9
    rnd=[[(int(rng.choice([a for a in range(A) if k*s.dz+ell[x,a]<=B+1e-9])),int(rng.integers(2))) for x in range(S)] for k in range(K)]
    opt=[[(int(p)//2,int(p)%2) for p in row] for row in s.pol.reshape(K,S)]
    for pol in (rnd,opt):
        W=np.zeros((K,S)); 
        for T in range(1,61):
            W=step(P,U,h,f,ell,K,s.dz,W,pol)
            sl=(W-T*tau1+(B-np.arange(K)*s.dz)[:,None]-h[None]).min(); worst_gap=min(worst_gap,sl); assert sl>-1e-8       # hụt <= B - Z + sp, đúng ở từng (mức nợ, trạng thái)
    dw=max(dw,abs(W.min()/60-s.window(60)))
    V=np.zeros((K,S)); lo,hi=-9,9
    for _ in range(8000):
        N=step(P,R,h,f,ell,K,s.dz,V,opt); lo=max(lo,(N-V).min()); hi=min(hi,(N-V).max()); V=N-N.max()
        if hi-lo<1e-7: break
    dv=max(dv,abs(lo-s.lo))
    T=40; tau=tau1-(B-h.min())/T; c=ceiling(M,R,U,tau,sg,T); assert c>=s.lo-1e-7; nb+=1; tight=max(tight,s.lo/c)
print(f'Định lý 29: 48 luật x 60 độ dài quãng, khoản dư nhỏ nhất so với cận {worst_gap:.2e} (không được âm)')
print(f'C so với Python: trung bình quãng lệch {dw:.1e}, J_r lệch {dv:.1e}'); print(f'Cận trên theo khối: cận trên không thấp hơn J_r ở cả {nb} bài; tỷ số gần nhất {tight:.4f}')
