"""E25 (KB39): lá chắn nợ đã bù bias (Định lý 29) và cận trên cho mọi chính sách, so với KB32.

  gcc -O3 -march=native -shared -fPIC -o libshield.so shield.c -lm
  python3 e25_shield.py known --jobs 6       # biết đúng P; ghi ../output/KB39/r_shield.jsonl
  python3 e25_shield.py learned --jobs 6     # chỉ có mẫu, bảo đảm với xác suất 1-delta; ghi ../output/KB39/r_shield_learned.jsonl
  python3 e25_shield.py known --summary

theorem: B lấy đúng theo định lý, B = T(tau1-tau) - sp(h). tuned: nâng B thêm chừng nào quãng xấu nhất, tính CHÍNH XÁC trên mọi trạng thái và mọi mức nợ, vẫn đạt tau."""
import argparse,json,os,time
from shield import *
from e6_bench import problem,read,pending,execute,gen
from e17_window import TS
FR={100:(.01,.03,.07,.15,.3,.45,.6,.8,.95),300:(.005,.01,.03,.07,.15,.3,.5,.7,.9),1000:(.002,.005,.01,.03,.07,.15,.3,.5),3000:(.001,.003,.01,.03,.07,.15),10000:(.0005,.001,.003,.01,.03,.1)}
key=lambda r:(r['name'],r['i'],r['N'],r['k'],r['c'],r['sigma'],r['level'])
def setup(name,i,T,sg,lv): P,R,U,tau=problem(name,i,sg,lv); M=dense(P); return M,R,U,tau,solve(M,U,sg)[0]-tau
def known(task):
    name,i,T,sg,lv,fr=task; t=time.time(); M,R,U,tau,room=setup(name,i,T,sg,lv); out=dict(name=name,i=i,N=0,k=fr,c=T,sigma=sg,level=lv,tau=tau,T=T)
    if fr==0:
        opt=optimum(M,R,U,tau,sg)[0]; return dict(out,opt=opt,ceiling=min(opt,ceiling(M,R,U,tau,sg,T,rounds=12 if T<=1000 else 5)),sec=time.time()-t)
    t1=tau+fr*room; q=potential(M,U,t1,sg); sp=-q[0].min(); B0=T*(t1-tau)-sp; out.update(tau1=t1,span=sp,B=B0); n=1500 if T<=1000 else 4000
    def run(B): s=Shield(M,R,U,t1,sg,B,K=121,h=q).solve(n,1e-5); return s,s.window(T)-tau
    B=B0
    if B0>.05: s,w=run(B0); out['theorem']=dict(gr=s.lo,up=s.hi,slack=w); B=B0+max(0.,T*w)
    B=max(B,.3); good=B0 if B0>.05 else 0.; bad=None
    for _ in range(6):                                        # nâng B theo khoản dư đo được; trượt thì chia đôi
        s,w=run(B)
        if w>=-1e-10:
            if 'tuned' not in out or s.lo>out['tuned']['gr']: out['tuned']=dict(gr=s.lo,up=s.hi,slack=w,B=B)
            good=B; B=B+max(T*w,.05*B) if bad is None else (B+bad)/2
        else: bad=B; B=(good+B)/2
        if bad is not None and bad-good<.03*bad: break
    return dict(out,sec=time.time()-t)
def learned(task):
    name,i,N,k,T,sg,lv=task; dl=.1; t=time.time(); M,R,U,tau,_=setup(name,i,T,sg,lv); rng=np.random.default_rng([39,N,k,i]); E1=M.sample(N//2,rng); E2=M.sample(N-N//2,rng); n2=N-N//2
    out=dict(name=name,i=i,N=N,k=k,c=T,sigma=sg,level=lv,tau=tau,T=T,ok=False); g=solve(E1,U,sg)[0]-tau; best=None
    if g>0:
        for fr in FR[T]:
            t1=tau+fr*g
            for m in (0,.02,.05,.1,.2,.35,.5,.7,.9):          # khoản dự phòng: chỉ xét trên nửa thứ nhất
                q=potential(E1,U,t1+m*(tau+g-t1),sg); h=q[0]; b=cuts(E1,h,sg); f=f_lower(E1,n2,h,b,sg,dl/1.5); B=T*(t1-tau)+h.min()
                if B<=.05: break
                if (h[:,None]-(U-t1+f.reshape(U.shape))).min(1).max()<=0:
                    s=Shield(E1,R,U,t1,sg,B,K=81,h=(h,None),f=f).solve(400,1e-4)
                    if best is None or s.lo>best[0]: best=(s.lo,t1,h,b,B)
                    break
    if best:
        _,t1,h,b,B=best; f=f_lower(E2,n2,h,b,sg,dl)
        if (h[:,None]-(U-t1+f.reshape(U.shape))).min(1).max()<=0:
            rows=[(j:=np.union1d(a[0],c[0]).astype(int),(np.bincount(np.searchsorted(j,a[0]),a[1],len(j))*(N//2)+np.bincount(np.searchsorted(j,c[0]),c[1],len(j))*n2)/N) for a,c in zip(E1.rows,E2.rows)]
            s=Shield(Model(M.S,M.A,rows),R,U,t1,sg,B,K=121,h=(h,None),f=f).solve(1500,1e-5); out.update(ok=True,B=B,tau1=t1,span=float(-h.min()),gr=s.value(R,M)[0],w=s.window(T,M))
    return dict(out,sec=time.time()-t)
def summary(mode,rows):
    ref={(r['name'],r['T']):r for r in read(gen.output('KB39','r_shield.jsonl')) if r['k']==0}
    old={(r['name'],r['T']):max([q['gr'] for q in r['V'].values()],default=None) for r in read(gen.output('KB32','r_window.jsonl'))}
    for n in sorted({r['name'] for r in rows}):
        for T in sorted({r['T'] for r in rows if r['name']==n}):
            X=[r for r in rows if r['name']==n and r['T']==T]; z=ref[n,T]; o=z['opt']
            if mode=='known':
                a,b=[max([r[m]['gr'] for r in X if m in r],default=None) for m in ('theorem','tuned')]; f=lambda x:'  –  ' if x is None else f'{x/o:.3f}'
                print(f"{n:14s} T={T:<6d} KB32 {f(old.get((n,T)))} | theo định lý {f(a)} | hiệu chỉnh {f(b)} | cận trên mọi chính sách {f(z['ceiling'])}")
            else:
                for N in sorted({r['N'] for r in X}): Y=[r for r in X if r['N']==N]; W=[r for r in Y if r['ok']]; print(f"{n:14s} T={T:<6d} N={N:<6d} bảo đảm được {len(W)}/{len(Y)}"+(f", J_r/OPT_H {np.mean([r['gr'] for r in W])/o:.3f}, dư ít nhất {min(r['w']-r['tau'] for r in W):.4f}" if W else ''))
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['known','learned']); ap.add_argument('names',nargs='*'); ap.add_argument('--jobs',type=int,default=6); ap.add_argument('--resume',action='store_true'); ap.add_argument('--summary',action='store_true')
    ap.add_argument('--T',type=int,nargs='*'); ap.add_argument('--N',type=int,nargs='*',default=[1000,10000]); ap.add_argument('--out'); a=ap.parse_args(); kn=a.mode=='known'
    names=a.names or [n for n in sorted(gen.SUITE) if n!='taxi']; out=a.out or gen.output('KB39','r_shield.jsonl' if kn else 'r_shield_learned.jsonl')
    if not a.summary:
        T=[(n,0,t,.1,.5,f) for n in names for t in (a.T or TS) for f in (0,*FR[t])] if kn else [(n,0,N,k,t,.1,.5) for n in names for N in a.N for k in range(5) for t in (a.T or (300,1000))]
        kk=(lambda t:(t[0],t[1],0,t[5],t[2],t[3],t[4])) if kn else (lambda t:t); done=pending(out,a.resume); T=[t for t in T if kk(t) not in done]; T.sort(key=lambda t:-(t[2] if kn else t[4])); execute(known if kn else learned,T,out,a.jobs,5)
    summary(a.mode,read(out))
