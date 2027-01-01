"""E23: RCAP-M trên không gian trạng thái liên tục với hàm giá trị xấp xỉ (KB38), theo Mệnh đề 26.

  python3 e23_continuous.py --jobs 6         # ghi ../output/KB38/r_continuous.jsonl
  python3 e23_continuous.py --summary

Hàm giá trị là hàm nội suy đa tuyến tính trên K nút mỗi chiều. Mẫu chỉ lấy tại các nút: N trạng thái kế tiếp cho mỗi (nút, hành động). Nội suy trạng thái kế tiếp về các nút cho
một MDP hữu hạn, giải như thường. Ở trạng thái bất kỳ, chính sách chơi hành động tham lam theo giá trị nội suy; nó không đổi trong từng ô vuông cạnh 1/np.
Chấm trên bài liên tục THẬT, không qua mô phỏng: bất đẳng thức (6.9a) được kiểm tra cho mọi trạng thái bằng lưới ô cạnh 1/nv cộng cận Lipschitz trong ô (ccheck trong cont.c), ở mọi mức nợ.
"""
import argparse,json,os,time
from certify import *
from e6_bench import read,gen
L.ctab.argtypes=[C.c_int,C.c_int,C.c_int,C.c_int,D,D,D,I,D,D]; L.ctab.restype=None
L.cpolicy.argtypes=[C.c_int,C.c_int,C.c_int,C.c_int,D,d,C.c_int,I]; L.cpolicy.restype=None
L.ccheck.argtypes=[C.c_int,C.c_int,C.c_int,C.c_int,D,d,d,C.c_int,C.c_void_p,C.c_int]; L.ccheck.restype=d
CM=9; PROB=dict(ho=dict(p=0,d=1,A=4,sigma=.02,np=512,nv=16384,fine=513,Ks=(9,17,33,65,129)),may=dict(p=1,d=2,A=3,sigma=.02,np=128,nv=512,fine=65,Ks=(9,17,33,65)))
def grid(K,dim): g=np.linspace(0,1,K); return g[:,None] if dim==1 else np.stack(np.meshgrid(g,g,indexing='ij'),-1).reshape(-1,2)
def table(q,Z):
    n,A,dm=len(Z),q['A'],q['d']; X=np.zeros(n*A*CM*dm); w=np.zeros(n*A*CM); m=np.zeros(n*A,np.int32); R=np.zeros(n*A); U=np.zeros(n*A)
    L.ctab(q['p'],dm,A,n,flat(Z),X,w,m,R,U); return X.reshape(n*A,CM,dm),w.reshape(n*A,CM),m,R.reshape(n,A),U.reshape(n,A)
def weights(x,K):
    """trọng số nội suy: (chỉ số nút, trọng số) của từng điểm, mỗi điểm 2^d nút"""
    f=x*(K-1); i=np.minimum(f.astype(int),K-2); f=f-i
    if x.shape[-1]==1: i,f=i[...,0],f[...,0]; return np.stack([i,i+1],-1),np.stack([1-f,f],-1)
    a,b=i[...,0],i[...,1]; s,t=f[...,0],f[...,1]; return np.stack([a*K+b,a*K+b+1,a*K+K+b,a*K+K+b+1],-1),np.stack([(1-s)*(1-t),(1-s)*t,s*(1-t),s*t],-1)
def model(q,K,X,W):
    """MDP hữu hạn trên các nút: mỗi trạng thái kế tiếp chia khối lượng cho các nút quanh nó"""
    S=K**q['d']; ix,wt=weights(X,K); rows=[]
    for k in range(len(X)): y=np.bincount(ix[k].ravel(),(wt[k]*W[k][:,None]).ravel(),S); z=np.nonzero(y>1e-15)[0]; rows.append((z,y[z]/y[z].sum()))
    return Model(S,q['A'],rows)
def backup(M,v,sigma):
    """f(v; P_sa) ở từng (nút, hành động), trả về dạng (A, nút) để nội suy"""
    o=np.zeros((M.S,M.A)); mn=v.min()
    for k,(i,p) in enumerate(M.rows): H=v[i]; j=np.argsort(-H); c=np.cumsum(p[j]); rem=np.clip(sigma-(c-p[j]),0,p[j]); o[k//M.A,k%M.A]=((p[j]-rem)*H[j]).sum()+sigma*mn
    return o.T
class Fast:
    """backup nhanh bằng mảng đệm"""
    def __init__(s,M):
        m=max(len(i) for i,_ in M.rows); s.M=M; s.i=np.zeros((len(M.rows),m),int); s.p=np.zeros((len(M.rows),m))
        for k,(i,p) in enumerate(M.rows): s.i[k,:len(i)]=i; s.p[k,:len(i)]=p
    def __call__(s,v,sigma): H=v[s.i]; o=np.argsort(-H,1); H=np.take_along_axis(H,o,1); p=np.take_along_axis(s.p,o,1); c=np.cumsum(p,1); return (((p-np.clip(sigma-(c-p),0,p))*H).sum(1)+sigma*v.min()).reshape(s.M.S,s.M.A).T
def sampled(q,tab,N,rng):
    """N mẫu cho mỗi (nút, hành động): trả về tần suất trên các giá trị của nhiễu"""
    X,w,m,R,U=tab; return np.stack([np.r_[rng.multinomial(N,w[k,:m[k]]/w[k,:m[k]].sum()),np.zeros(CM-m[k])]/N for k in range(len(X))])
_ref={}
def ref(name):
    """trên bài thật: ngưỡng tau (mức 75% giữa u của lời giải chỉ tối ưu r và u lớn nhất, tính trên lưới mịn) và cận trên đúng của OPT_H cho bài liên tục"""
    if name in _ref: return _ref[name]
    f=gen.output('KB38',f'ref_{name}.json')
    if os.path.exists(f): _ref[name]=json.load(open(f)); return _ref[name]
    q=PROB[name]; sg=q['sigma']; K=q['fine']; tab=table(q,grid(K,q['d'])); M=model(q,K,tab[0],tab[1]); R,U=tab[3:]; one=np.eye(q['A']); lo=M.ev(U,one[solve(M,R,sg)[2]],sg)[0]; hi=solve(M,U,sg)[0]; tau=round(lo+.75*(hi-lo),3)
    opt,lam,zeta=optimum(M,R,U,tau,sg,16,4); x=lam/(1+lam); ub=np.inf
    for x in np.unique(np.clip([x-.01,x-.003,x,x+.003,x+.01],0,.99)): h=solve(M,(1-x)*R+x*U,sg)[1]; ub=min(ub,(L.ccheck(q['p'],q['d'],q['A'],K,flat(h-h.min()),x,sg,1,None,q['nv'])-x*tau)/(1-x))
    _ref[name]=dict(tau=tau,umin=lo,umax=hi,opt_grid=opt,lam=lam,zeta=zeta,ub=ub); json.dump(_ref[name],open(f,'w')); return _ref[name]
def control(q,K,M,R,U,tau,V,fine=1.,grow=.04):
    """các mức nợ, hàm giá trị và chính sách ở từng mức; mức cuối chơi chính sách chỉ lo ràng buộc (x = 1). Nợ vượt mức cuối thì vẫn chơi chính sách đó."""
    sg=q['sigma']; opt,lam,zeta=optimum(M,R,U,tau,sg,16,4); F=Fast(M); y=[0.]; top=2.5*V/max(zeta,.02); act=[]; vs=[]; xs=[]; h=None; np_=q['np']
    while y[-1]<top: w=fine if y[-1]<2*V*max(lam,0)+20 else min(1/sg,max(fine,grow*y[-1])); y.append(y[-1]+w)
    for k,yk in enumerate(y):
        x=yk/(V+yk); xx=1. if k==len(y)-1 else x; _g,h,_a=solve(M,(1-xx)*R+xx*U,sg,h,1e-9); a=np.zeros(np_**q['d'],np.int32); L.cpolicy(q['p'],q['d'],q['A'],K,flat(F(h,sg)),xx,np_,a); act.append(a); vs.append(h-h.min()); xs.append(x)
    return np.array(y),xs,vs,act,dict(opt_hat=opt,lam_hat=lam,zeta_hat=zeta)
def grade(q,K,ctl,tau,V):
    """Cận dưới đúng của J_r trên bài liên tục thật (Mệnh đề 26, dạng từng mức nợ), và điều kiện cho J_u >= tau. -inf: không chứng nhận được."""
    y,xs,vs,act,_=ctl; sg=q['sigma']; n=len(y); w=np.diff(y); G=[(V+y[k])*vs[k] for k in range(n)]
    res=np.array([L.ccheck(q['p'],q['d'],q['A'],K,flat(vs[k]),xs[k],sg,q['np'],act[k].ctypes.data,q['nv']) for k in range(n)])
    for k in range(1,n): z=G[k]-G[k-1]; G[k]=G[k]-(z.max()+z.min())/2                                        # cộng hằng số vào từng G để bước nhảy giữa hai mức nhỏ nhất
    La=np.array([abs(G[k+1]-G[k]).max()/w[k] for k in range(n-1)]); up,dn=np.r_[La,np.ptp(G[-1])/y[-1]],np.r_[La[0],La]; W=np.maximum(np.r_[w,w[-1]],np.r_[w[0],w])
    cost=W/2+np.maximum(up,dn); low=((V+y)*res-y*tau-cost)/V; rho=float(low.min()); return dict(rho=rho,safe=bool(low[-1]>=1.),top=float(low[-1]),worst_level=int(low.argmin()),Lam=float(La.max()),res0=float(res[0]),levels=n)
def fallback_cert(q,K,E1tab,v,a,N2,tau,rng,delta=.1):
    """chứng chỉ từ mẫu mới cho chính sách dự phòng: N2 mẫu tại tâm MỖI ô chính sách. Phần dư thật nhỏ nhất nằm trong một ô cố định, nên mỗi ô được dùng nguyên delta (Hệ quả của Định lý 18)."""
    np_=q['np']; dm=q['d']; g=(np.arange(np_)+.5)/np_; Z=g[:,None] if dm==1 else np.stack(np.meshgrid(g,g,indexing='ij'),-1).reshape(-1,2); X,w,m,_R,U=table(q,Z); A=q['A']; sg=q['sigma']; k=np.arange(len(Z))*A+a
    Ks=K-1; H=v if dm==1 else v.reshape(K,K); dl=.5/np_; assert dl<=1/Ks
    if dm==1: t=abs(np.diff(H))*Ks; t=np.pad(t,1); S=np.max([t[:-2],t[1:-1],t[2:]],0)
    else:
        p=abs(np.diff(H,axis=0))*Ks; r=abs(np.diff(H,axis=1))*Ks; t=np.maximum(p[:,1:],p[:,:-1])+np.maximum(r[1:],r[:-1]); t=np.pad(t,1); S=np.max([t[1+i:Ks+1+i,1+j:Ks+1+j] for i in (-1,0,1) for j in (-1,0,1)],0)
    def low(x,s):                                                              # giá trị nội suy tại x, hạ (s=-1) hoặc nâng (s=+1) theo độ dốc trong ô
        i,wt=weights(x,K); c=np.minimum((x*Ks).astype(int),Ks-1); L_=S[c[...,0]] if dm==1 else S[c[...,0],c[...,1]]; return np.clip((v[i]*wt).sum(-1)+s*L_*dl,v.min(),v.max())
    f=low(X[k],-1.); P=w[k]; n1=np.stack([rng.multinomial(N2,p/p.sum()) for p in P]); n2=np.stack([rng.multinomial(N2,p/p.sum()) for p in P]); mn=v.min(); l=np.log(2/delta)
    o=np.argsort(-f,1); fo=np.take_along_axis(f,o,1); c=np.cumsum(np.take_along_axis(n1/N2,o,1),1); b=np.take_along_axis(fo,np.argmax(c>sg,1)[:,None],1)          # mức cắt chọn từ nửa thứ nhất
    y=np.minimum(f,b); mean=(y*n2).sum(1)/N2; var=((y-mean[:,None])**2*n2).sum(1)/(N2-1); rg=b[:,0]-mn; beta=np.sqrt(2*var*l/N2)+7*rg*l/(3*(N2-1)); beta=np.minimum(beta,rg*np.sqrt(np.log(2/delta)/(2*N2)))
    lcb=U[np.arange(len(Z)),a]-(4. if q['p']==0 else 2.5)*dl+mean-beta-sg*(b[:,0]-mn)-low(Z,1.); return float(lcb.min())
def run(task):
    name,K,N,k,V=task; q=PROB[name]; sg=q['sigma']; r=ref(name); tau=r['tau']; t0=time.time(); rng=np.random.default_rng([38,q['p'],K,N,k]); tab=table(q,grid(K,q['d'])); R,U=tab[3:]
    W=sampled(q,tab,N,rng) if N else tab[1]; M=model(q,K,tab[0],W); ctl=control(q,K,M,R,U,tau,V); plan=time.time()-t0; t0=time.time(); g=grade(q,K,ctl,tau,V); lcb=fallback_cert(q,K,None,ctl[2][-1],ctl[3][-1],max(N//2,2),tau,rng) if N else None
    true=L.ccheck(q['p'],q['d'],q['A'],K,flat(ctl[2][-1]),1.,sg,q['np'],ctl[3][-1].ctypes.data,q['nv'])
    return dict(name=name,K=K,knots=K**q['d'],N=N,k=k,V=V,sigma=sg,**r,**g,**ctl[4],lcb=lcb,safe_low=true,cert=None if lcb is None else bool(lcb>=tau),plan=plan,t_grade=time.time()-t0)
def summary(rows):
    for n in PROB:
        X=[r for r in rows if r['name']==n]
        if X: r=X[0]; print(f"{n}: sigma={r['sigma']} tau={r['tau']} (u từ {r['umin']:.4f} đến {r['umax']:.4f}), OPT_H trên lưới mịn {r['opt_grid']:.5f}, cận trên đúng {r['ub']:.5f}, lam {r['lam']:.3f}")
        for K,N,V in sorted({(r['K'],r['N'],r['V']) for r in X}):
            Y=[r for r in X if (r['K'],r['N'],r['V'])==(K,N,V)]; print(f"  K={K:<4d} nút={Y[0]['knots']:<5d} N={N:<6d} V={V:<5.0f} {len(Y)} lần | J_r >= tb {np.mean([r['rho'] for r in Y]):.4f} (nhỏ nhất {min(r['rho'] for r in Y):.4f}), thua <= {100*(1-np.mean([r['rho'] for r in Y])/Y[0]['ub']):.1f}% | J_u>=tau đúng {sum(r['safe'] for r in Y)}/{len(Y)} | dự phòng >= {min(r['safe_low'] for r in Y)-Y[0]['tau']:+.4f} | chứng nhận từ mẫu {sum(bool(r['cert']) for r in Y)} | Lam {np.mean([r['Lam'] for r in Y]):.1f} mức {Y[0]['levels']} | giây {np.mean([r['plan'] for r in Y]):.0f}+{np.mean([r['t_grade'] for r in Y]):.0f}")
if __name__=='__main__':
    import multiprocessing
    ap=argparse.ArgumentParser(); ap.add_argument('names',nargs='*'); ap.add_argument('--K',type=int,nargs='*'); ap.add_argument('--N',type=int,nargs='*',default=[0,100,1000,10000]); ap.add_argument('--V',type=float,nargs='*',default=[300.]); ap.add_argument('--seeds',type=int,default=5); ap.add_argument('--jobs',type=int,default=6); ap.add_argument('--summary',action='store_true'); ap.add_argument('--out',default=gen.output('KB38','r_continuous.jsonl')); a=ap.parse_args(); kk=lambda r: (r['name'],r['K'],r['N'],r['k'],r['V']); old={kk(r):r for r in read(a.out)}
    if not a.summary:
        for n in a.names or PROB: ref(n)
        T=[(n,K,N,k,V) for V in a.V for n in a.names or PROB for K in a.K or PROB[n]['Ks'] for N in a.N for k in range(a.seeds if N else 1)]
        with multiprocessing.Pool(a.jobs) as p:
            for r in p.imap_unordered(run,T,chunksize=1):
                old[kk(r)]=r
                with open(a.out+'.moi','w') as f: f.writelines(json.dumps(x,default=float)+'\n' for x in old.values())
                os.replace(a.out+'.moi',a.out)
    summary(list(old.values()))
