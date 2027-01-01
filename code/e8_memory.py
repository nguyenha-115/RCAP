"""E8: RCAP-M, chính sách nhớ một con số (memory.py), trên bộ chuẩn.

  python3 e8_memory.py known   --jobs 6     # biết đúng P: OPT_H và giá trị đạt được, 48 MDP x 9 tổ hợp (sigma, mức ngưỡng); ghi ../output/KB20/r_memory.jsonl
  python3 e8_memory.py learned --jobs 6     # học từ đúng các mẫu của KB7, sigma = 0,1, ngưỡng ở mức 50%; ghi ../output/KB21/r_memory.jsonl
  python3 e8_memory.py few     --jobs 6     # rất ít mẫu (N = 5, 10, 30), mẫu rút mới; ghi ../output/KB21/r_few.jsonl
  python3 e8_memory.py kb2     --jobs 6     # 20 bài Garnet và bài bảo trì máy ở mục 8.2 của báo cáo, đúng 720 mẫu của KB2; ghi ../output/KB21/r_kb2.jsonl
  python3 e8_memory.py learned --summary    # chỉ in bảng
"""
import sys, argparse, os, time
from memory import *
from e6_bench import load, problem, better_refs, read, key, pending, execute, gen
VS=(100.,300.,1000.); VL=300.

def known(task):
    """biết đúng P: giá trị tối ưu của mọi chính sách, và giá trị thật (chính xác) của chính sách một bộ đếm với ba mức V"""
    name,i,sg,lv=task; t=time.time(); P,R,U,tau=problem(name,i,sg,lv); M=dense(P); out=dict(name=name,i=i,N=0,k=0,sigma=sg,level=lv,tau=tau,V={})
    for V in VS:
        c=Debt(M,R,U,tau,sg,V); a,b=worst(M,R,c),worst(M,U,c)
        out.update(opt=c.opt,lam=c.lam,zeta=c.zeta); out['V'][str(int(V))]=dict(gr=a[0],gu=b[0],err=max(a[1]-a[0],b[1]-b[0]),levels=len(c.y),policies=c.size())
    return dict(out,sec=time.time()-t)

def learned(task):
    """học từ mẫu. fresh = True thì rút mẫu mới, nếu không dùng Phat đã lưu (đúng mẫu mà RCAP và RNPG đã dùng)"""
    name,i,N,k,sg,lv,fresh=task; t=time.time(); P,R,U,tau=problem(name,i,sg,lv); M=dense(P); S,A=R.shape
    E=M.sample(N,np.random.default_rng([20261227,i,N,k])) if fresh else dense(load(name)[f'Phat_N{N}'][i,k])
    t0=time.time(); a,rho=fallback(E,U,tau,sg); c=Debt(E,R,U,tau,sg,VL,safe=a); plan=time.time()-t0; r,u=worst(M,R,c),worst(M,U,c)
    out=dict(name=name,i=i,N=N,k=k,sigma=sg,level=lv,tau=tau,gr=r[0],gu=u[0],err=max(r[1]-r[0],u[1]-u[0]),zeta_hat=c.zeta,lam_hat=c.lam,plan=plan,levels=len(c.y),safe_true=M.ev(U,np.eye(A)[a],sg)[0],rho=rho,cert=bool(rho>=sg+tv_radius(S,A,N)))
    if N>=100:                                      # chứng chỉ tách mẫu: chọn chính sách trên nửa đầu, kiểm trên nửa sau
        E1,E2,n1,n2=halves(E,N,np.random.default_rng([7,i,N,k])); a1=fallback(E1,U,tau,sg)[0]; out.update(lcb2=split_bound(E1,E2,n2,U,sg,a1),split_true=M.ev(U,np.eye(A)[a1],sg)[0])
    return dict(out,sec=time.time()-t)

def kb2(task):
    """các bài ở mục 8.2; mẫu rút với cùng hạt giống như e4_learn.py"""
    name,i,N,k=task; t=time.time(); sg=.1; P,R,U=gen.machine(8) if name=='machine' else gen.garnet(10,3,4,seed=1000+i); M=dense(P); S,A=R.shape; I_=np.eye(A); lo=M.ev(U,I_[solve(M,R,sg)[2]],sg)[0]; tau=lo+.5*(solve(M,U,sg)[0]-lo)
    E=M.sample(N,np.random.default_rng([i,N,k])); a,rho=fallback(E,U,tau,sg); c=Debt(E,R,U,tau,sg,VL,safe=a); r,u=worst(M,R,c),worst(M,U,c)
    return dict(name=name,i=i,N=N,k=k,sigma=sg,level=.5,tau=tau,opt=optimum(M,R,U,tau,sg)[0],gr=r[0],gu=u[0],err=max(r[1]-r[0],u[1]-u[0]),safe_true=M.ev(U,I_[a],sg)[0],rho=rho,cert=bool(rho>=sg+tv_radius(S,A,N)),sec=time.time()-t)

def refs():
    rows=better_refs(read(gen.output('KB7','r_bench.jsonl')),gen.output('KB6','r_ref.jsonl')); return {(r['name'],r['i'],r['sigma'],r['level']):r['OPT'] for r in rows if r['N']==0}
def best(): return {(r['name'],r['i'],r['sigma'],r['level']):r['opt'] for r in read(gen.output('KB20','r_memory.jsonl'))}
def summary(mode,rows):
    ref=refs()
    if mode=='known':
        for sg in sorted({r['sigma'] for r in rows}):
            for lv in sorted({r['level'] for r in rows}):
                X=[r for r in rows if r['sigma']==sg and r['level']==lv]
                if X: print(f"sigma={sg} mức={lv}: {len(X)} MDP | "+' | '.join(f"V={v}: hụt thưởng tb {100*np.mean([(r['opt']-r['V'][v]['gr'])/max(r['opt'],1e-9) for r in X]):.2f}% lớn nhất {max(r['opt']-r['V'][v]['gr'] for r in X):.4f}, min(J_u-tau) {min(r['V'][v]['gu']-r['tau'] for r in X):+.1e}" for v in X[0]['V']))
        return
    if mode=='kb2':
        for name in sorted({r['name'] for r in rows}):
            for N in sorted({r['N'] for r in rows}):
                X=[r for r in rows if r['N']==N and r['name']==name]; print(f"{name:10s} N={N:<6d} {len(X)} lần | J_r/OPT_H trung bình {np.mean([r['gr']/r['opt'] for r in X]):.4f}, nhỏ nhất {min(r['gr']/r['opt'] for r in X):.4f} | J_r {np.mean([r['gr'] for r in X]):.4f}, OPT_H {np.mean([r['opt'] for r in X]):.4f} | vi phạm {sum(r['gu']<r['tau']-1e-6 for r in X)}, J_u-tau nhỏ nhất {min(r['gu']-r['tau'] for r in X):+.1e} | dự phòng an toàn thật {sum(r['safe_true']>=r['tau'] for r in X)} | chứng chỉ {100*np.mean([r['cert'] for r in X]):.0f}%")
        return
    top=best(); f=lambda X,q: np.mean([r['gr']/q[r['name'],r['i'],r['sigma'],r['level']] for r in X]) if all((r['name'],r['i'],r['sigma'],r['level']) in q for r in X) else np.nan
    for name in sorted({r['name'] for r in rows}):
        line=f'{name:14s}'
        for N in sorted({r['N'] for r in rows if r['name']==name}):
            X=[r for r in rows if r['name']==name and r['N']==N]
            line+=f"  N={N}: thưởng/TS {f(X,ref):.3f} thưởng/OPT_H {f(X,top):.3f} vp {sum(r['gu']<r['tau']-1e-6 for r in X)}/{len(X)} an toàn thật {sum(r['safe_true']>=r['tau'] for r in X)} cc {100*np.mean([r['cert'] or r.get('lcb2',-9)>=r['tau'] for r in X]):.0f}%"
        print(line)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['known','learned','few','kb2']); ap.add_argument('names',nargs='*')
    ap.add_argument('--jobs',type=int,default=max(1,os.cpu_count()-2)); ap.add_argument('--resume',action='store_true'); ap.add_argument('--summary',action='store_true')
    ap.add_argument('--sigma',type=float,nargs='*'); ap.add_argument('--N',type=int,nargs='*'); ap.add_argument('--level',type=float,nargs='*'); ap.add_argument('--reps',type=int,default=99,help='chỉ dùng các seed k < reps'); ap.add_argument('--out')
    a=ap.parse_args(); names=a.names or sorted(gen.SUITE); out=a.out or gen.output(*{'known':('KB20','r_memory.jsonl'),'learned':('KB21','r_memory.jsonl'),'few':('KB21','r_few.jsonl'),'kb2':('KB21','r_kb2.jsonl')}[a.mode])
    if a.mode=='kb2' and not a.summary:
        T=[(n,i,N,k) for n,m,q in (('garnet10',20,5),('machine',1,20)) for i in range(m) for N in (30,100,300,1000,3000,10000) for k in range(q)]; done=pending(out,a.resume); execute(kb2,[t for t in T if (*t,None,.1,.5) not in done],out,a.jobs)
    elif not a.summary:
        sgs=a.sigma or ([.02,.05,.1] if a.mode=='known' else [.1]); lvs=a.level or ([.25,.5,.75] if a.mode=='known' else [.5]); T=[]
        for n in names:
            z=load(n)
            for i in range(len(z['P'])):
                for sg in sgs:
                    for lv in lvs:
                        if a.mode=='known': T.append((n,i,sg,lv))
                        elif a.mode=='few': T+=[(n,i,N,k,sg,lv,True) for N in (5,10,30) for k in range(5)]
                        else: T+=[(n,i,int(q[6:]),k,sg,lv,False) for q in z if q.startswith('Phat_N') and (not a.N or int(q[6:]) in a.N) for k in range(min(a.reps,z[q].shape[1]))]
        kk=lambda t: (t[0],t[1],0,0,None,t[2],t[3]) if a.mode=='known' else (t[0],t[1],t[2],t[3],None,t[4],t[5])
        done=pending(out,a.resume); T=[t for t in T if kk(t) not in done]; T.sort(key=lambda t: -load(t[0])['P'][0].size); execute(known if a.mode=='known' else learned,T,out,a.jobs)
    summary(a.mode,read(out))
