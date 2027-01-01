"""Kiểm tra e23_continuous.py và e22_bound.py bằng cách tính độc lập.  python3 check_cont.py [cont] [bound]"""
import sys
from e23_continuous import *
def step(p,s,a,rng):                                   # viết lại động học, không dùng cont.c
    if p==0:
        y=max(s[0]-.08*a,0); return np.array([min(1,y+rng.choice([0,.04,.08,.16,.32],p=[.2,.3,.25,.15,.1]))]),min(.08*a,s[0])/.24*(.4+.6*s[0]),np.clip(1-np.clip((s[0]-.6)/.3,0,1)-np.clip((.25-s[0])/.25,0,1),0,1)
    z=[(s[i]*(.1 if rng.random()<.9 else 1)) if a==i+1 else min(1,s[i]+rng.choice([.02,.08,.2],p=[.5,.35,.15])) for i in (0,1)]
    return np.array(z),sum(.5*np.clip((1-s[i])/.3,0,1) for i in (0,1) if a!=i+1),sum(.5*np.clip((.8-s[i])/.4,0,1) for i in (0,1))
def cont():
    rng=np.random.default_rng(0); bad=0
    for name,q in PROB.items():
        # 1. bảng trong C khớp với bản viết lại: so kỳ vọng của một hàm trơn bằng mô phỏng
        Z=rng.random((20,q['d'])); X,w,m,R,U=table(q,Z); f=lambda x: np.sin(3*x).sum(-1); e=0
        for i in range(20):
            for a in range(q['A']):
                S=[step(q['p'],Z[i],a,rng) for _ in range(4000)]; e=max(e,abs(np.mean([f(x[0]) for x in S])-(f(X[i*q['A']+a])*w[i*q['A']+a]).sum())); bad+=abs(S[0][1]-R[i,a])>1e-12 or abs(S[0][2]-U[i,a])>1e-12
        print(name,'lệch kỳ vọng lớn nhất',round(e,4)); bad+=e>.08
        # 2. ccheck: cận dưới (trên) không lớn (nhỏ) hơn phần dư tính thẳng ở điểm ngẫu nhiên
        for K in (5,17):
            for _ in range(3):
                h=rng.random(K**q['d'])*5; x=rng.random(); sg=q['sigma']; F=rng.random((q['A'],K**q['d']))*5; np_=32; act=np.zeros(np_**q['d'],np.int32); L.cpolicy(q['p'],q['d'],q['A'],K,flat(F),x,np_,act)
                lo=L.ccheck(q['p'],q['d'],q['A'],K,h,x,sg,np_,act.ctypes.data,512); up=L.ccheck(q['p'],q['d'],q['A'],K,h,x,sg,1,None,512)
                Z=rng.random((20000,q['d'])); X,w,m,R,U=table(q,Z); it=lambda y: (h[(ww:=weights(y,K))[0]]*ww[1]).sum(-1); H=it(X); o=np.argsort(-np.where(w>0,H,-9),1); H=np.take_along_axis(H,o,1); p=np.take_along_axis(w,o,1); c=np.cumsum(p,1)
                D=((1-x)*R+x*U)+(((p-np.clip(sg-(c-p),0,p))*np.where(p>0,H,0)).sum(1)+sg*h.min()).reshape(R.shape)-it(Z)[:,None]; j=(Z*np_).astype(int); a=act[j[:,0]] if q['d']==1 else act[j[:,0]*np_+j[:,1]]; d1=D[np.arange(len(Z)),a].min(); d2=D.max()
                bad+=lo>d1+1e-9 or up<d2-1e-9; print(f'  K={K} cận dưới {lo:.3f} <= {d1:.3f}, cận trên {up:.3f} >= {d2:.3f}')
    return bad
def simulate(name='ho',K=17,V=100.,T=200000):
    """chạy thật trên bài liên tục trước đối thủ nhắm vào r hoặc u: trung bình phải >= cận đã chứng nhận (trừ nhiễu)"""
    q=PROB[name]; sg=q['sigma']; r=ref(name); tau=r['tau']; tab=table(q,grid(K,q['d'])); R,U=tab[3:]; M=model(q,K,tab[0],tab[1]); ctl=control(q,K,M,R,U,tau,V); g=grade(q,K,ctl,tau,V); y,xs,vs,act,_=ctl; bad=0; rng=np.random.default_rng(1); Z=grid(K,q['d'])
    for tgt,c in (('r',R),('u',U)):
        v=solve(M,c,sg)[1]; low=Z[int(np.argmin(v))]; s=np.full(q['d'],.5); Y=0.; tot=np.zeros(2)
        for t in range(T):
            k=min(np.searchsorted(y,Y,'right')-1,len(y)-1)
            if k<len(y)-1 and rng.random()<(Y-y[k])/(y[k+1]-y[k]): k+=1                    # làm tròn ngẫu nhiên về một mức
            j=np.minimum((s*q['np']).astype(int),q['np']-1); a=act[k][j[0] if q['d']==1 else j[0]*q['np']+j[1]]; X,w,m,rr,uu=table(q,s[None]); X,w=X[a],w[a]; H=(v[(ww:=weights(X,K))[0]]*ww[1]).sum(-1); rem=sg; p=w.copy()
            for i in np.argsort(-H): z=min(p[i],rem); p[i]-=z; rem-=z
            i=rng.choice(CM+1,p=np.r_[p,sg-rem]/(p.sum()+sg-rem)); tot+=rr[0,a],uu[0,a]; Y=max(0.,(y[k] if k<len(y)-1 else Y)+tau-uu[0,a]); s=low.copy() if i==CM else X[i]
        tot/=T; print(f"  {name} đối thủ nhắm {tgt}: r {tot[0]:.4f} (cận {g['rho']:.4f}), u {tot[1]:.4f} (tau {tau}), nợ cuối {Y:.0f}, OPT_H <= {r['ub']:.4f}"); bad+=tot[0]<g['rho']-.01 or tot[1]<tau-Y/T-.005
    return bad
def bound():
    """nhánh cận trên MDP 3 trạng thái, 2 hành động: so với vét lưới 61^3 chính sách"""
    from e22_bound import Prob,bnb
    bad=0; g=np.linspace(0,1,61); X=np.array(np.meshgrid(g,g,g,indexing='ij')).reshape(3,-1).T; PI=np.stack([X,1-X],-1)
    for t in range(8):
        P,R,U=gen.garnet(3,2,2,seed=500+t); sg=.1; pb=Prob(P,R,U,sg); a,b=batch(pb.M,R,U,PI,sg)
        for lam in (.3,1.):
            v=(a+lam*b).max(); r=bnb(pb,lam,-9.,1e-4,60); bad+=r[0]<v-1e-6 or r[0]>max(r[1],v)+1.2e-4; print(f'  bài {t} lam {lam}: lưới {v:.5f}, tìm được {r[1]:.5f}, cận trên {r[0]:.5f}, {r[2]} hộp')
        tau=float(np.quantile(b,.7)); v=a[b>=tau].max(); r=bnb(pb,0.,-9.,1e-4,60,need=tau,mix=.5); bad+=r[0]<v-1e-6 or r[0]>max(r[1],v)+1.2e-4; print(f'  bài {t} một chính sách, tau {tau:.3f}: lưới {v:.5f}, tìm được {r[1]:.5f}, cận trên {r[0]:.5f}, {r[2]} hộp')
    return bad
if __name__=='__main__':
    n=0
    for x in sys.argv[1:] or ['cont','simulate','bound']: n+=globals()[x]()
    print('ĐẠT' if n==0 else 'HỎNG',int(n),'lỗi')
