"""E15: RCAP-M đúng như lý thuyết (hai mốc nợ, chính sách dự phòng chọn từ nửa đầu mẫu, một chứng chỉ duy nhất) và chứng chỉ bằng hàm thế (certify.py).

  python3 e15_certified.py bench --jobs 6     # đúng 1.455 bộ mẫu của KB7; ghi ../output/KB29/r_certified.jsonl
  python3 e15_certified.py seq   --jobs 6     # lấy mẫu tuần tự cho tới khi được chứng nhận; ghi ../output/KB30/r_sequential.jsonl
  python3 e15_certified.py lower              # số mẫu mà MỌI cách chứng nhận đều cần, cho từng bài; ghi ../output/KB30/r_lower.json
  python3 e15_certified.py bench --summary    # chỉ in bảng
"""
import sys,argparse,os,time,json
from certify import *
from e6_bench import load,problem,read,key,pending,execute,gen
from e8_memory import best
DELTA=.1; VL=300.

def bench(task):
    """lcb: cận dưới của g_u thật của chính sách dự phòng (delta = 0,1). gr, gu: giá trị thật khi phần tự do lập từ toàn bộ mẫu.
    gr1, gu1: khi cả bộ điều khiển lập từ nửa đầu; [lr, ub]: khoảng chứa J_r của nó và OPT_H, đúng với xác suất >= 1 - delta (mỗi đầu delta/2)"""
    name,i,N,k,sg,lv=task; t=time.time(); P,R,U,tau=problem(name,i,sg,lv); M=dense(P); S,A=R.shape; E=dense(load(name)[f'Phat_N{N}'][i,k]); E1,E2,_n1,n2=halves(E,N,np.random.default_rng([7,i,N,k]))
    lcb,a=safe_policy(E1,E2,n2,U,sg,DELTA); q=Net(E,R,U,tau,sg,VL,safe=a); r,u=worst(M,R,q),worst(M,U,q); q1=Net(E1,R,U,tau,sg,VL,safe=a); r1,u1=worst(M,R,q1),worst(M,U,q1); t1=time.time()
    ub=upper_bound(E1,E2,n2,R,U,tau,sg,DELTA/2); lr=lower_bound(E1,E2,n2,R,q1,sg,DELTA/2)
    return dict(name=name,i=i,N=N,k=k,sigma=sg,level=lv,tau=tau,lcb=lcb,cert=bool(lcb>=tau),safe_true=M.ev(U,np.eye(A)[a],sg)[0],gr=r[0],gu=u[0],gr1=r1[0],gu1=u1[0],err=max(x[1]-x[0] for x in (r,u,r1,u1)),
                B=q.B,levels=len(q.y),zeta_hat=q.zeta,lam_hat=q.lam,ub=ub,lr=lr,sec_plan=t1-t,sec=time.time()-t)

def merge(E,n,F,m):
    rows=[]
    for (i,p),(j,q) in zip(E.rows,F.rows): x=np.bincount(np.r_[i,j],np.r_[np.asarray(p)*n,np.asarray(q)*m],E.S)/(n+m); y=np.nonzero(x)[0]; rows.append((y,x[y]))
    return Model(E.S,E.A,rows)
def seq(task):
    """mỗi đợt lấy thêm số mẫu bằng số đang có: chọn chính sách và hàm thế từ mẫu cũ, kiểm tra trên đợt mới với xác suất sai delta/(j(j+1)); dừng khi đạt"""
    name,i,k,sg,lv,cap=task; t=time.time(); P,R,U,tau=problem(name,i,sg,lv); M=dense(P); S,A=R.shape; rng=np.random.default_rng([20261229,i,k]); n=5; E=M.sample(n,rng); j=0; ok=False
    while 2*n<=cap and not ok: j+=1; F=M.sample(n,rng); lcb,a=safe_policy(E,F,n,U,sg,DELTA/(j*(j+1))); ok=lcb>=tau; E=merge(E,n,F,n); n*=2
    q=Net(E,R,U,tau,sg,VL,safe=a); r,u=worst(M,R,q),worst(M,U,q)
    return dict(name=name,i=i,N=0,k=k,sigma=sg,level=lv,tau=tau,n=n,cert=bool(ok),safe_true=M.ev(U,np.eye(A)[a],sg)[0],gr=r[0],gu=u[0],sec=time.time()-t)

def kl_row(ix,P,h,c,sg,mn):
    """p' gần P nhất theo KL(P||p') sao cho f(h; p') <= c. Trả về (KL, p' trên ix, phần dồn vào trạng thái có h nhỏ nhất, hệ số đối ngẫu)"""
    H=h[ix]; o=np.argsort(-H)
    def cut(q): cum=np.cumsum(q[o]); return H[o][np.searchsorted(cum,sg)] if cum[-1]>sg else mn     # mức cắt tối ưu
    val=lambda q,b: float(q@np.minimum(H,b))+(1-q.sum())*mn-sg*(b-mn)
    b=cut(P)
    if val(P,b)<=c: return 0.,P,0.,0.
    if c<=mn: return np.inf,P,0.,0.
    for _ in range(100):
        x=np.minimum(H,b)-c-sg*(b-mn); hi=1/(c+sg*(b-mn)-mn); lo=0.; top=hi; g=lambda l: float(P@(x/(1+l*x)))
        if x.min()*top>-1+1e-12 and g(top)>=0: l=top                       # nghiệm ở biên: phải dồn thêm khối lượng vào trạng thái xấu nhất
        else:
            for _ in range(80):
                m=(lo+hi)/2; lo,hi=(m,hi) if g(m)>0 else (lo,m)
            l=lo
        q=P/(1+l*x); b2=cut(q)
        if val(q,b2)<=c+1e-10: break
        b=.5*(b+b2) if _>30 else b2
    return float(P@np.log(P/q)),q,max(0.,1-q.sum()),l
def lower(name,i,sg,lv,rounds=60):
    """Số mẫu mỗi cặp mà MỌI cách chứng nhận đúng với xác suất >= 1 - delta đều cần để chứng nhận được với xác suất >= 1/2 ở bài này: kl(1/2, delta) chia cho tổng
    KL(P||P') trên mọi cặp, với P' là một mô hình mà ở đó không chính sách dừng nào đạt ngưỡng. P' nào cũng cho một cận đúng; ở đây tìm P' gần P nhất."""
    P,R,U,tau=problem(name,i,sg,lv); M=dense(P); S,A=U.shape; tgt=tau-1e-7; im=int(np.argmin(U.max(1))); eye=np.eye(S)[im]; lo,hi=0.,1.
    if U[im].max()>=tau: return 0.                                          # ở trạng thái nào cũng có hành động đạt ngưỡng ngay trong một bước: an toàn với mọi mô hình, không cần mẫu
    for _ in range(40): m=(lo+hi)/2; lo,hi=(m,hi) if solve(dense((1-m)*P+m*eye),U,sg)[0]>=tau-1e-5 else (lo,m)
    X=(1-hi)*P+hi*eye; h=solve(dense(X),U,sg,tol=1e-12)[1]; best=float(np.where(P>0,P*np.log(np.where(P>0,P,1)/np.maximum(X,1e-300)),0).sum()); keep=h     # mô hình trộn này đã là một P' hợp lệ
    def total(h,grad=False):
        mn=h.min(); j=int(np.argmin(h)); tot=0.; rows=[]; G=np.zeros(S)
        for k,(ix,p) in enumerate(M.rows):
            s,a=divmod(k,A); ix=np.asarray(ix); p=np.asarray(p,float); v,q,e,l=kl_row(ix,p,h,tgt+h[s]-U[s,a],sg,mn); tot+=v
            if not np.isfinite(tot): return (np.inf,rows,G)
            x=np.bincount(np.r_[ix,j],np.r_[q,e],S); y=np.nonzero(x)[0]; rows.append((y,x[y]/x.sum()))
            if l>0:
                w=x.copy(); rem=sg
                for t in np.argsort(-h): z=min(w[t],rem); w[t]-=z; rem-=z
                w[j]+=sg-rem; G+=l*w; G[s]-=l
        return tot,rows,G
    for t in range(rounds):                                                 # xen kẽ: h cố định thì tìm P' tối ưu, P' cố định thì lấy h là bias của nó; tổng KL không tăng
        tot,rows,_=total(h); g,h2,_a=solve(Model(S,A,rows),U,sg,h,1e-12) if np.isfinite(tot) else (9.,h,None)
        if g<tau and tot<best: gain=best-tot; best,h,keep=tot,h2,h
        else: break
        if gain<1e-7*best: break
    from scipy.optimize import minimize
    def fun(z):
        tot,_r,G=total(z); return (tot,G) if np.isfinite(tot) else (1e3,np.zeros(S))
    z=minimize(fun,keep,jac=True,method='L-BFGS-B',options=dict(maxiter=150)).x; tot,rows,_=total(z)
    if np.isfinite(tot) and tot<best and solve(Model(S,A,rows),U,sg,tol=1e-12)[0]<tau: best=tot
    return (.5*np.log(.5/DELTA)+.5*np.log(.5/(1-DELTA)))/best

def summary(mode,rows):
    top=best(); o=lambda r: top[r['name'],r['i'],r['sigma'],r['level']]
    for name in sorted({r['name'] for r in rows}):
        for N in sorted({r['N'] for r in rows if r['name']==name}):
            X=[r for r in rows if r['name']==name and r['N']==N]
            if mode=='bench': print(f"{name:14s} N={N:<6d} {len(X):3d} lần | chứng nhận {100*np.mean([r['cert'] for r in X]):3.0f}% | thưởng/OPT_H toàn mẫu {np.mean([r['gr']/o(r) for r in X]):.4f} nửa mẫu {np.mean([r['gr1']/o(r) for r in X]):.4f} | vi phạm {sum(min(r['gu'],r['gu1'])<r['tau']-1e-6 for r in X)} chứng nhận sai {sum(r['cert'] and r['safe_true']<r['tau']-1e-9 for r in X)} | khoảng [lr,ub] rộng {np.mean([r['ub']-r['lr'] for r in X]):.4f}, sai {sum(r['ub']<o(r)-1e-6 for r in X)}/{sum(r['lr']>r['gr1']+1e-6 for r in X)} | B {np.mean([r['B'] for r in X]):.0f}")
            else: print(f"{name:14s} {len(X):3d} lần | mẫu mỗi cặp tới lúc được chứng nhận: trung vị {np.median([r['n'] for r in X]):.0f}, nhiều nhất {max(r['n'] for r in X)} | chưa đạt {sum(not r['cert'] for r in X)} | chứng nhận sai {sum(r['cert'] and r['safe_true']<r['tau']-1e-9 for r in X)} | thưởng/OPT_H {np.mean([r['gr']/o(r) for r in X]):.4f} | vi phạm {sum(r['gu']<r['tau']-1e-6 for r in X)}")

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['bench','seq','lower']); ap.add_argument('names',nargs='*'); ap.add_argument('--jobs',type=int,default=max(1,os.cpu_count()-2)); ap.add_argument('--resume',action='store_true'); ap.add_argument('--summary',action='store_true')
    ap.add_argument('--sigma',type=float,default=.1); ap.add_argument('--level',type=float,default=.5); ap.add_argument('--cap',type=int,default=400000); ap.add_argument('--reps',type=int,default=0); ap.add_argument('--out'); a=ap.parse_args(); names=a.names or sorted(gen.SUITE)
    out=a.out or gen.output(*{'bench':('KB29','r_certified.jsonl'),'seq':('KB30','r_sequential.jsonl'),'lower':('KB30','r_lower.json')}[a.mode])
    if a.mode=='lower':
        res={f'{n}/{i}':lower(n,i,a.sigma,a.level) for n in names for i in range(len(load(n)['P']))}; json.dump(res,open(out,'w'),indent=0)
        for n in names: x=[v for q,v in res.items() if q.startswith(n+'/')]; print(f'{n:14s} cần ít nhất {np.min(x):.1f}..{np.max(x):.1f} mẫu mỗi cặp, trung vị {np.median(x):.1f}')
        sys.exit()
    if not a.summary:
        if a.mode=='bench': T=[(n,i,int(q[6:]),k,a.sigma,a.level) for n in names for q in load(n) if q.startswith('Phat_N') for i in range(len(load(n)['P'])) for k in range(load(n)[q].shape[1])]; kk=lambda t: (t[0],t[1],t[2],t[3],None,t[4],t[5])
        else: T=[(n,i,k,a.sigma,a.level,a.cap) for n in names for i in range(len(load(n)['P'])) for k in range(a.reps or (5 if len(load(n)['P'])>1 else 20))]; kk=lambda t: (t[0],t[1],0,t[2],None,t[3],t[4])
        done=pending(out,a.resume); T=[t for t in T if kk(t) not in done]; T.sort(key=lambda t: -load(t[0])['P'][0].size); execute(bench if a.mode=='bench' else seq,T,out,a.jobs)
    summary(a.mode,read(out))
