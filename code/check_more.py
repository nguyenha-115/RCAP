"""Kiểm tra bằng số cho Mục 6.9 và Phụ lục A.12-A.17 của báo cáo (Định lý 18 đến 25).

  python3 check_more.py [hạt giống] [tên phép kiểm]     # mỗi phép dừng ngay (assert) nếu một bất đẳng thức của chứng minh sai
"""
import sys, itertools
from certify import *
from e16_mix import walk
from scipy.optimize import linprog

def random_mdp(rng,S=5,A=3,conc=.5): return Model(S,A,gen.to_rows(rng.dirichlet(np.full(S,conc),(S,A)))),rng.random((S,A)),rng.random((S,A))

# ---------- A.12 và A.14: chứng chỉ, khoảng hai phía, chính sách không nhớ có chứng nhận ----------
def certificate(rng,reps=400):
    """tỷ lệ chứng chỉ vượt gain thật không quá delta; tương tự với cận trên của OPT_H, cận dưới của J_r và lịch luân phiên có chứng nhận"""
    d_=.1; bad=dict(lcb=0,chinh_sach=0,ub=0,lr=0,mix=0); n=dict.fromkeys(bad,0)
    for t in range(reps):
        M,R,U=random_mdp(rng); sg=.15; g=solve(M,U,sg)[0]; tau=g-.05; N=int(rng.choice([30,100,300])); E1,E2=M.sample(N,rng),M.sample(N,rng); one=np.eye(M.A)
        lcb,a=safe_policy(E1,E2,N,U,sg,d_); n['lcb']+=1; bad['lcb']+=lcb>M.ev(U,one[a],sg)[0]+1e-9
        pi=rng.dirichlet(np.ones(M.A),M.S); n['chinh_sach']+=1; bad['chinh_sach']+=policy_bound(E1,E2,N,U,pi,sg,d_)>M.ev(U,pi,sg)[0]+1e-9
        n['ub']+=1; bad['ub']+=upper_bound(E1,E2,N,R,U,tau,sg,d_)<optimum(M,R,U,tau,sg)[0]-1e-9
        P=[one[a]]+[rng.dirichlet(np.ones(M.A)*.3,M.S) for _ in range(6)]; gr,gu=[np.array([E1.ev(c,p,sg)[0] for p in P]) for c in (R,U)]
        pis,w,ok,_b=walk(E1,E2,N,R,U,sg,tau,(gr,gu,np.array(P)),d_)
        if ok: n['mix']+=1; bad['mix']+=sum(x*M.ev(U,p,sg)[0] for x,p in zip(w,pis))<tau-1e-9
        if t%10==0: q=Net(E1,R,U,tau,sg,20.,safe=a,buf=30); n['lr']+=1; bad['lr']+=lower_bound(E1,E2,N,R,q,sg,d_)>worst(M,R,q)[1]+1e-7
    print('chứng chỉ (delta = 0,1), số lần sai / số lần thử:',{k:f'{bad[k]}/{n[k]}' for k in bad})
    for k in bad: assert bad[k]<=d_*n[k]+3*np.sqrt(d_*n[k]),k          # cho phép dao động 3 độ lệch chuẩn
def bets(rng,reps=4000):
    """hệ số cược chọn từ một nửa đầu rất lệch: giá trị nhỏ hiếm gặp nên thường vắng mặt trong nửa sau. Cận phải vẫn đúng cho mọi nửa đầu"""
    d_=.01; N=20; p=np.array([.01,.99]); h=np.array([0.,1.]); worst_=0
    for q in (.0003,.0005,.02,.3):
        E1=Model(2,1,[([0,1],[1-q,q])]*2); bad=0
        for _ in range(reps): x=rng.binomial(N,p[1])/N; bad+=tests(E1,Model(2,1,[([0,1],[1-x,x]) if x<1 else ([1],[1.])]*2),N,.0001,[0],h,0.,np.log(1/d_))[0]>p@h-.0001+1e-9
        worst_=max(worst_,bad/reps)
    print(f'cận bằng đặt cược khi nửa đầu lệch hẳn: tỷ lệ sai nhiều nhất {worst_:.4f}, cho phép {d_}'); assert worst_<=d_+3*np.sqrt(d_/reps)
def needed(rng):
    """Định lý 18(c): cặp mô hình P, P' của trạng thái trung tâm b và trạng thái x"""
    lo=9.
    for q in (.02,.05,.125):
        for sg in (q/4,q):
            for z in (.02,.01,.003):
                D_=5*z; X=lambda p: 1/(sg+p); k=lambda p: X(p)/(X(p)+1/q); f=lambda p: Model(2,1,[([0,1],[1-q-sg,q+sg]),([0,1],[p,1-p])]).ev(np.array([[0.],[1.]]),np.ones((2,1)),sg)[0]
                assert abs(f(q*(1-D_))-k(q*(1-D_)))<1e-8 and f(q*(1+D_))<k(q*(1-D_))-z; a,b=q*(1-D_),q*(1+D_); kl=a*np.log(a/b)+(1-a)*np.log((1-a)/(1-b)); lo=min(lo,q*z*z/kl/2); assert kl<=5.01*q*D_**2
    print(f'Định lý 18(c): 1/(2 KL) >= {lo:.5f}/(q zeta^2), phát biểu dùng {1/252:.5f}')

# ---------- A.7: mọi quãng T bước ----------
def windows(rng,reps=12):
    tight=0
    for t in range(reps):
        M,R,U=random_mdp(rng); sg=float(rng.choice([.2,.4])); g,_h,a=solve(M,U,sg); tau=g-float(rng.uniform(.05,.15)); c=Net(M,R,U,tau,sg,float(rng.choice([2.,8.])),buf=300,cap=1.,grow=0.); k=M.ev(U,np.eye(M.A)[a],sg)[0]-tau
        dd=1+1/sg; BB=c.B+dd+dd**2/k*np.log(1+3.6*dd**2/k**2); K=len(c.act)
        for T in (1,10,100,1000):
            h=np.zeros(M.S*K); L.mfinite(M.S,M.A,M.ptr,M.idx,M.p,flat(U),sg,K,c.act.ravel(),flat(c.nx),T,h); h=h.reshape(K,M.S)[c.y<=c.y[-1]-T-1] if T<=10 else h.reshape(K,M.S)[c.y<=(c.B+c.y[-1])/2]
            z=float((T*tau-h).max()); assert z<=BB; tight=max(tight,z/BB)
        lr=worst(M,R,c)[0]; assert lr>=c.opt-(.5+1/sg)/c.V-3/(sg*c.V)-1e-7
    print(f'Lưới an toàn: tổng hụt xấu nhất trên mọi quãng / cận = {tight:.3f}; J_r của lưới hai mốc không thấp hơn cận của Mệnh đề 11(b)')

# ---------- A.15: cận dưới ----------
def family(n,sg,q,mu,qj,cr=.5,cu=.5):
    """m=0, a=1, y0=2, z1=3, z0=4, t=5, y_j=6.., l_j=6+n.."""
    S=2*n+6; m,a,y0,z1,z0,t=range(6); y=np.arange(6,6+n); l=y+n; P=np.zeros((S,2,S)); R=np.zeros((S,2)); U=np.zeros((S,2))
    P[m,:,a]=q; P[m][:,y]=mu*sg*qj; P[m,:,y0]=(1-mu)*sg; P[m,:,m]+=1-q-sg
    P[a,:,t]=sg; P[a,:,z0]=(1-sg)/2; P[a][:,l]=(1-sg)/(2*n); P[y0,:,t]=sg; P[y0,:,z1]=1-sg
    for j in range(n): P[y[j],:,t]=sg; P[y[j],:,z1]=.75*(1-sg); P[y[j],:,l[j]]=.25*(1-sg); P[l[j],:,t]=sg; P[l[j],1,z1]=1-sg; P[l[j],0,z0]=1-sg
    for z in (z1,z0): P[z,:,t]=sg; P[z,:,m]=q; P[z,:,z]=1-sg-q
    P[t,:,m]=q; P[t,:,t]=1-q; X=[a,y0,*y,*l]; R[X]=cr; U[X]=cu; R[[z1,t]]=1; U[[z0,t]]=1; return dense(P),R,U
def closed(sg,q,mu,xb,qx,cr=.5,cu=.5):
    Dr=2+sg/q+q*(3-sg)/2; gr=(q*cr*(3-sg)/2+q*(1-sg)**2*xb/(2*(q+sg)))/Dr
    Du=2+sg/q+sg+(q-sg)*(3-sg)/2+mu*sg*(1-sg)/4; h=1/(q+sg)
    gu=((q-sg)*(cu*(3-sg)/2+(1-sg)*h/2*(1+(1-sg)*(1-xb)))+sg*cu+mu*sg*(1-sg)/4*(cu+(1-sg)*(1-qx)*h))/Du; return gr,gu
def levels(sg,q,mu,ep):
    """phần thưởng và tiện ích ở a, y, l: 1/2 khi q = sigma; khi q > sigma thì lấy đúng bằng gain của lời giải tốt x*"""
    if q==sg: return .5,.5
    h=1/(q+sg); w=2+sg/q; return q*(1-sg)**2*h/4/w,((q-sg)*(1-sg)*h/2*(1+(1-sg)/2)+mu*sg*(1-sg)**2/4*(1+ep)/2*h)/w
def lowerbound(rng):
    e=0; sp=0; cr=9; rat=0; cb=9
    for q in (.02,.05,.1,.125):
        for sg in (q,q/2,q/5):
            for mu in (1.,.2,.03):
                n=6; ep=.4; th=np.array([1,-1]*3); qj=(1+ep*th)/n; cc=levels(sg,q,mu,ep); M,R,U=family(n,sg,q,mu,qj,*cc)
                for x in ((th<0)*1.,np.zeros(n),rng.random(n),rng.random(n),np.ones(n)):
                    pi=np.zeros((M.S,2)); pi[:,0]=1; pi[-n:,1]=x; pi[-n:,0]=1-x; a,b=closed(sg,q,mu,x.mean(),qj@x,*cc); (gr,h1),(gu,h2)=[M.ev(c,pi,sg,tol=1e-13) for c in (R,U)]
                    assert gr<=a+1e-9 and gu<=b+1e-9; sp=max(sp,q*max(span(h1),span(h2)))      # luôn là cận trên
                    if np.array_equal(x,(th<0)*1.): e=max(e,abs(gu-b),abs(gr-a))                       # đúng bằng ở x*
                    elif not x.any() and q==sg: e=max(e,abs(gu-b))                                      # và, khi q = sigma, đúng bằng cho u ở x = 0 (biên Slater)
                Dr,Du=2+sg/q+q*(3-sg)/2,2+sg/q+sg+(q-sg)*(3-sg)/2+mu*sg*(1-sg)/4; c_r=q*(1-sg)**2/(2*(q+sg)*Dr); al=(q-sg)*(1-sg)**2/(2*(q+sg)*Du); be=mu*sg*(1-sg)**2/(4*(q+sg)*Du); cr=min(cr,c_r); cb=min(cb,be*q/(mu*sg)); rat=max(rat,1+(al+be)/c_r)
    print(f'Định lý 23(a),(b): công thức đóng lệch {e:.1e}; q x độ trải <= {sp:.2f}; c_r >= {cr:.4f}; beta q/(mu sigma) >= {cb:.4f}; 1+(alpha+beta)/c_r <= {rat:.2f}'); assert e<1e-8 and cr>=.059 and cb>=.028 and rat<=2.7
    w=9
    for q in (.02,.05,.125):
        for sg in (q,q/3):
            for z1 in (.05,.2,.5):
                for D_ in (.05,.02,.005):
                    X=lambda p: 1/(sg+p); k=lambda p: X(p)/(X(p)+1/q); k0,k1=k(q*(1-D_)),k(q*(1+D_)); ze=k0*z1; tau=k0-ze; P=np.zeros((2,2,2)); P[0,:]=[1-q-sg,q+sg]; P[1,0]=[q*(1-D_),1-q*(1-D_)]; P[1,1]=[q*(1+D_),1-q*(1+D_)]
                    if k1<=tau+1e-6: continue
                    R=np.array([[0,0],[1.,0]]); U=np.array([[0,0],[1-2*z1,1.]]); o=optimum(dense(P),R,U,tau,sg)[0]; P[1,1]=P[1,0]; o2=optimum(dense(P),R,U,tau,sg)[0]; assert abs(o2-k0/2)<1e-6; w=min(w,(o2-o)*ze/D_)
    print(f'Định lý 23(c): chọn nhầm hành động an toàn thì mất ít nhất {w:.4f} Delta/zeta, phát biểu dùng 0,016'); assert w>=.016

# ---------- A.16: NP-khó với sai số hằng ----------
def sat_mdp(F,nv,sg,r0,c0=.5):
    """F: danh sách mệnh đề, mỗi mệnh đề ba số +-i (i = 1..nv). Công thức được nhân đôi, bản hai đổi dấu mọi biến. E1=0, E2=1, t=2, rồi mệnh đề, rồi biến"""
    G=F+[tuple(-(abs(l)+nv)*(1 if l>0 else -1) for l in c) for c in F]; m=len(G); S=3+m+2*nv; P=np.zeros((S,3,S)); R=np.full((S,3),c0); U=R.copy(); R[0]=0; U[0]=1; R[1]=1; U[1]=0; R[2]=U[2]=1
    for e in (0,1): P[e,:,2]=sg; P[e][:,3:3+m]=r0/m; P[e,:,e]=1-r0-sg
    P[2,:,2]=1
    for j,c in enumerate(G):
        for a,l in enumerate(c): P[3+j,a,1 if l>0 else 0]=1-sg; P[3+j,a,2+m+abs(l)]=sg
    for v in range(2*nv): P[3+m+v,0,1]=1; P[3+m+v,1:,0]=1
    return dense(P),R,U,G
def sat_formula(sg,r0,p,s,c0=.5): h=1/(r0+sg); return (c0*(1+p*sg)+p*(1-2*sg)*h+sg*(1-sg)*h*s)/(1/r0+1+p*sg)
def sat_eps(sg,r0,th):
    k,a,D_=sg*(1-sg)/(r0+sg),(1-2*sg)/(r0+sg),1/r0+1+sg/2; return .5*(k*(1-th)/D_-sg*(k*(1-th))**2/(8*(a+k)*D_**2))
def hardness(rng):
    F8=[tuple(s*i for s,i in zip(e,(1,2,3))) for e in itertools.product((1,-1),repeat=3)]
    for sg,r0 in ((.1,.31),(.05,.22),(.2,.42),(.02,.14)):
        for F,yes in ((F8[:7],True),(F8,False)):
            nv=3; M,R,U,G=sat_mdp(F,nv,sg,r0); m=len(G); Gy=sat_formula(sg,r0,.5,.5); best=-9
            def points(cp,x): 
                pi=np.zeros((M.S,3)); pi[:,0]=1; pi[3:3+m]=cp; pi[3+m:]=0; pi[3+m:,0]=x; pi[3+m:,1]=1-x; pos=np.array([[l>0 for l in c] for c in G]); X=np.array([[x[abs(l)-1] for l in c] for c in G]); p=(cp*pos).sum()/m; sP=(cp*pos*X).sum()/m; sN=(cp*~pos*(1-X)).sum()/m
                gr,gu=[M.ev(c,pi,sg,tol=1e-13)[0] for c in (R,U)]; assert gr<=sat_formula(sg,r0,p,sP)+1e-9 and gu<=sat_formula(sg,r0,1-p,sN)+1e-9; return gr,gu,sP+sN
            for x in itertools.product((0.,1.),repeat=nv):
                xx=np.r_[x,1-np.array(x)]; cp=np.zeros((m,3))
                for j,c in enumerate(G): ok=[a for a,l in enumerate(c) if (xx[abs(l)-1]==1)==(l>0)]; cp[j,ok[0] if ok else 0]=1
                gr,gu,s=points(cp,xx); best=max(best,min(gr,gu)); 
                if yes and s==1: assert abs(gr-Gy)<1e-9 and abs(gu-Gy)<1e-9
            top=max(sum(points(rng.dirichlet(np.full(3,.2),m),(rng.random(2*nv)<.5)*1.)[:2]) for _ in range(150))
            if yes: assert best>=Gy-1e-9
            else: e=sat_eps(sg,r0,7/8); assert top<=2*Gy-2*e+1e-9 and best<=Gy-e+1e-9; print(f'Định lý 24: sigma={sg}: công thức thỏa được đạt đúng {Gy:.5f}; không thỏa được thì hụt ít nhất {e:.5f} (đo được {Gy-best:.5f})')
    for sg in np.linspace(.005,.2,79):
        r=float(np.round(np.sqrt(sg),3)); g=sat_formula(sg,r,.5,.5); h=1/(r+sg); assert 1-r-sg>=0 and g<=.5<=g+sg*h and (1-g)/sg>=max(h,.5-g+(1-2*sg)*h+sg*(.5-g+(1-sg)*h)) and sat_eps(sg,r,7/8)>=sg/45
    print('Định lý 24: mọi điều kiện đúng và eps >= sigma/45 với sigma trong [0,005; 0,2]')

# ---------- A.17: học ngoài tập TV ----------
def balls(rng,reps=60):
    """dạng đối ngẫu của kỳ vọng xấu nhất cho chi bình phương và Wasserstein, và sai số khi thay p bằng mẫu"""
    mx=0
    for _ in range(reps):
        S=5; p=rng.dirichlet(np.ones(S)); v=rng.random(S)*3; k=float(rng.uniform(.02,.5)); x=rng.random(S); C_=abs(x[:,None]-x[None])
        A_=np.zeros((S,S*S)); [A_.__setitem__((i,slice(i*S,(i+1)*S)),1) for i in range(S)]; lp=linprog(np.tile(v,S),A_ub=C_.ravel()[None],b_ub=[k],A_eq=A_,b_eq=p).fun
        l=np.linspace(0,30,30001); phi=(v[None,None]+l[:,None,None]*C_[None]).min(2) if S<4 else np.array([(v[None]+q*C_).min(1) for q in l[::10]]); w1=float((phi@p-(l if S<4 else l[::10])*k).max()); assert abs(w1-lp)<2e-2 and w1<=lp+1e-9
        b=np.linspace(v.min(),v.max(),4001); T=np.minimum(v[None],b[:,None]); m=T@p; c2=float((m-np.sqrt(k*np.maximum((T**2)@p-m*m,0))).max())
        from scipy.optimize import minimize
        r=minimize(lambda q: q@v,p,jac=lambda q: v,bounds=[(0,1)]*S,constraints=[dict(type='eq',fun=lambda q: q.sum()-1),dict(type='ineq',fun=lambda q: k-((q-p)**2/p).sum())],method='SLSQP',options=dict(ftol=1e-12,maxiter=500)); assert c2<=r.fun+1e-4 and (not r.success or abs(c2-r.fun)<5e-3); mx=max(mx,abs(c2-r.fun) if r.success else 0)
    print(f'Định lý 25: đối ngẫu chi bình phương và Wasserstein khớp lời giải trực tiếp (lệch tối đa {mx:.1e})')
if __name__=='__main__':
    rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0); names=sys.argv[2:] or ['bets','certificate','needed','windows','lowerbound','hardness','balls']
    for f in names: globals()[f](rng)
    print('ĐẠT')
