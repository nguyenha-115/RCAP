"""E11: RCAP-M trên MDP cỡ 1.000 trạng thái (KB25).

  python3 e11_large.py                         # ba bài, N = 0 (biết P), 100, 1000, 10000; ghi ../output/KB25/r_large.jsonl
  python3 e11_large.py fleet --N 0 1000 --seeds 2
  python3 e11_large.py --rcap                  # chạy thêm RCAP nới lỏng (biết P) để so chất lượng và thời gian
  python3 e11_large.py --summary

Ở cỡ này hệ (s, mức nợ) có hơn một trăm nghìn trạng thái, không giải chính xác được bằng LU dải. Thay vào đó, với MỌI hàm thử h(s,y),
  J_r >= min_{s,y} [ r + min_q E h(s', y') - h(s,y) ],
nên chỉ cần một h tốt là có cận dưới đúng cho phần thưởng xấu nhất. Hàm thử: h(s,y) = (độ lệch bền vững của r + (y/V)u dưới chính sách ở mức y) - y^2/(2V),
rồi lặp giá trị thêm vài trăm tới vài nghìn bước (cận chỉ có thể tăng). An toàn dài hạn suy từ Mệnh đề 11: đủ kiểm g_u(chính sách dự phòng) >= tau trên mô hình thật.
"""
import argparse, json, os, time
from memory import *
L.mlow.argtypes=[C.c_int,C.c_int,I,I,D,D,d,C.c_int,I,D,D,C.c_long,D,D]; L.mlow.restype=None

def fleet(n=3,L=10):
    """đội n máy, mỗi máy có mức mòn 0..L-1 (L-1 là hỏng). Hành động 0: chạy tất cả; i: dừng máy i để thay. Thưởng: tỉ lệ máy cho ra sản phẩm; tiện ích: tỉ lệ máy còn ở vùng an toàn"""
    S=L**n; A=n+1; rows=[]; R=np.zeros((S,A)); U=np.zeros((S,A)); W=np.stack(np.unravel_index(np.arange(S),(L,)*n),1)
    for s in range(S):
        for a in range(A):
            out=[((),1.)]
            for i,w in enumerate(W[s]):
                nx=[(0,.9),(w,.1)] if a==i+1 else ([(w,1.)] if w==L-1 else [(w+1,q:=.15+.05*w),(w,1-q)])
                out=[(t+(x,),p*q_) for t,p in out for x,q_ in nx]
            d={}
            for t,p in out: k=int(np.ravel_multi_index(t,(L,)*n)); d[k]=d.get(k,0)+p
            rows.append((np.array(sorted(d)),np.array([d[k] for k in sorted(d)]))); R[s,a]=np.mean([w<L-1 and a!=i+1 for i,w in enumerate(W[s])]); U[s,a]=np.mean(W[s]<=2)
    return Model(S,A,rows),R,U

def queues(L=31):
    """hai hàng đợi, sức chứa L mỗi hàng, một máy phục vụ. Hành động 0: nghỉ; 1, 2: phục vụ hàng 1 chậm, nhanh; 3, 4: hàng 2 chậm, nhanh. Thưởng: hàng ngắn; tiện ích: tiết kiệm năng lượng"""
    S=(L+1)**2; A=5; sv=[(None,0.),(0,.45),(0,.85),(1,.45),(1,.85)]; rows=[]; R=np.zeros((S,A)); U=np.tile([1.,.6,0.,.6,0.],(S,1))
    for s in range(S):
        x=divmod(s,L+1)
        for a,(i,q) in enumerate(sv):
            d={}
            for m in (0,1):
                for e1 in (0,1):
                    for e2 in (0,1):
                        p=(q if m else 1-q)*(.2 if e1 else .8)*(.2 if e2 else .8)
                        if p==0: continue
                        y=[x[0]-(m if i==0 else 0),x[1]-(m if i==1 else 0)]; y=[min(max(y[0],0)+e1,L),min(max(y[1],0)+e2,L)]; k=y[0]*(L+1)+y[1]; d[k]=d.get(k,0)+p
            rows.append((np.array(sorted(d)),np.array([d[k] for k in sorted(d)]))); R[s,a]=1-sum(x)/(2*L)
    return Model(S,A,rows),R,U

def garnet(S=1000,A=10,b=10,seed=0):
    rng=np.random.default_rng(seed); rows=[]
    for _ in range(S*A): i=rng.choice(S,b,replace=False); o=np.argsort(i); rows.append((i[o],rng.dirichlet(np.ones(b))[o]))
    return Model(S,A,rows),rng.uniform(0,1,(S,A)),rng.uniform(0,1,(S,A))
CASES=dict(garnet=garnet,fleet=fleet,queues=queues); SIGMA=dict(garnet=.1,fleet=.1,queues=.02)     # hai hàng đợi: với sigma = 0,1 đối thủ giữ cả hai hàng gần đầy suốt, nên dùng 0,02

def only(M,a):
    """mô hình một hành động: hàng (s, a[s])"""
    k=np.arange(M.S)*M.A+a; n=np.diff(M.ptr)[k]; j=np.repeat(M.ptr[k]-np.r_[0,np.cumsum(n)[:-1]],n)+np.arange(n.sum()); m=Model.__new__(Model)
    m.S,m.A,m.ptr,m.idx,m.p=M.S,1,np.r_[0,np.cumsum(n)].astype(np.int32),M.idx[j].copy(),M.p[j].copy(); return m
def threshold(M,R,U,sigma,level=.5):
    lo=M.ev(U,np.eye(M.A)[solve(M,R,sigma)[2]],sigma)[0]; hi=solve(M,U,sigma)[0]; return lo+level*(hi-lo),lo,hi
def certify(M,R,U,ctl,most=4000,block=250,tol=2e-4):
    """cận dưới của J_r khi chạy ctl trên mô hình thật M: (cận tốt nhất, cận ngay từ hàm thử, số bước). Lặp từng khối `block` bước tới khi một khối nâng cận thêm chưa tới tol"""
    S,K,V=M.S,len(ctl.act),ctl.V; n=np.arange(S); h=np.zeros((K,S)); x=np.zeros(S); last=None
    for k in range(K):
        a=ctl.act[k]; y=ctl.y[k]
        if last is None or (a!=last).any(): m=only(M,a); last=a
        c=(R[n,a]+y/V*U[n,a])/(1+y/V); L.rvi(S,1,m.ptr,m.idx,m.p,c,ctl.sigma,x,np.zeros(S,np.int32),1e-9,100000); h[k]=(x-x.mean())*(1+y/V)-y*y/(2*V)
    h=h.ravel().copy(); lo,hi=np.zeros(block),np.zeros(block); best=first=-np.inf; t=0
    while t<most:
        L.mlow(S,M.A,M.ptr,M.idx,M.p,flat(R),ctl.sigma,K,ctl.act.ravel(),flat(ctl.nx),h,block,lo,hi); t+=block; old=best; best=max(best,float(lo.max())); first=max(first,float(lo[0])) if t==block else first
        if best-old<tol: break
    return best,first,t

def run(name,N,k,sigma,level,V,fine):
    M,R,U=CASES[name](); S,A=R.shape; tau,lo,hi=threshold(M,R,U,sigma,level); t0=time.time(); opt,lam,zeta=optimum(M,R,U,tau,sigma); t_opt=time.time()-t0
    t0=time.time(); E=M.sample(N,np.random.default_rng([25,N,k])) if N else M; t_s=time.time()-t0
    t0=time.time(); a,rho=fallback(E,U,tau,sigma); c=Debt(E,R,U,tau,sigma,V,fine=fine,safe=a,buf=60); plan=time.time()-t0; g=M.ev(U,np.eye(A)[a],sigma)[0]
    out=dict(name=name,S=S,A=A,N=N,k=k,sigma=sigma,level=level,tau=tau,umin=lo,umax=hi,opt=opt,lam=lam,zeta=zeta,V=V,levels=len(c.y),policies=c.size(),plan=plan,safe_true=g,rho=rho,t_sample=t_s,t_opt=t_opt)
    t0=time.time(); out['gr_low'],out['gr_low0'],out['steps']=certify(M,R,U,c); out['t_eval']=time.time()-t0
    if N:
        E1,E2,n1,n2=halves(E,N,np.random.default_rng([26,N,k])); a1=fallback(E1,U,tau,sigma)[0]; out.update(lcb2=split_bound(E1,E2,n2,U,sigma,a1),split_true=M.ev(U,np.eye(A)[a1],sigma)[0])
    return out

def rcap(name,sigma,level,T,starts):
    """RCAP nới lỏng khi biết P, ít điểm khởi đầu: chỉ để so với cận trên OPT_H"""
    M,R,U=CASES[name](); tau,_lo,_hi=threshold(M,R,U,sigma,level); t0=time.time(); g=M.plan(R,U,sigma,tau,T=T,starts=starts,seed=0); ix,w,ok=best_mix(g[0],g[1],tau); j,ok1=best_single(g[0],g[1],tau)
    return dict(name=name,N=0,k=0,sigma=sigma,level=level,method='rcap',T=T,starts=starts,tau=tau,gr=float(np.dot(w,g[0][ix])),gu=float(np.dot(w,g[1][ix])),ok=bool(ok),single=float(g[0][j]) if ok1 else None,sec=time.time()-t0)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('names',nargs='*'); ap.add_argument('--N',type=int,nargs='*',default=[0,100,1000,10000]); ap.add_argument('--seeds',type=int,default=2); ap.add_argument('--sigma',type=float,help='mặc định: xem SIGMA')
    ap.add_argument('--level',type=float,default=.5); ap.add_argument('--V',type=float,default=100.); ap.add_argument('--fine',type=float,default=1.); ap.add_argument('--rcap',action='store_true'); ap.add_argument('--T',type=int,default=300); ap.add_argument('--starts',type=int,default=4)
    ap.add_argument('--summary',action='store_true'); ap.add_argument('--out',default=gen.output('KB25','r_large.jsonl')); a=ap.parse_args(); names=a.names or list(CASES)
    rows=[json.loads(l) for l in open(a.out)] if os.path.exists(a.out) else []
    if not a.summary:
        kk=lambda r: (r['name'],r['N'],r['k'],r['sigma'],r['level'],r.get('method','')); done={kk(r) for r in rows}
        for name in names:
            sg=a.sigma or SIGMA[name]
            for N,k in ([(0,0)] if a.rcap else [(N,k) for N in a.N for k in range(a.seeds if N else 1)]):
                if (name,N,k,sg,a.level,'rcap' if a.rcap else '') in done: continue
                r=rcap(name,sg,a.level,a.T,a.starts) if a.rcap else run(name,N,k,sg,a.level,a.V,a.fine); rows.append(r)
                with open(a.out,'a') as f: f.write(json.dumps(r,default=float)+'\n')
                print({x:(round(y,5) if isinstance(y,float) else y) for x,y in r.items()},flush=True)
    for r in rows:
        if r.get('method')=='rcap': print(f"{r['name']:8s} sigma={r['sigma']} RCAP biết P: J_r {r['gr']:.4f}, J_u-tau {r['gu']-r['tau']:+.4f}, {r['sec']:.0f} s")
        else: print(f"{r['name']:8s} S={r['S']} sigma={r['sigma']} N={r['N']:<6d} OPT_H {r['opt']:.4f} J_r >= {r['gr_low']:.4f} (hụt <= {100*(1-r['gr_low']/r['opt']):.2f}%) dự phòng {r['safe_true']-r['tau']:+.4f} chứng chỉ {max(r.get('lcb2',-9),-9)-r['tau']:+.3f} lập kế hoạch {r['plan']:.0f} s, chấm {r['t_eval']:.0f} s")
