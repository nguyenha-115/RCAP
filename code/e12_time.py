"""E12: RCAP-M cần bao lâu để giữ được ràng buộc (KB26). Biết đúng P, sigma = 0,1.

  python3 e12_time.py                  # bốn bài x V = 30, 100, 300 x sàn nợ 0, V lam*/2 và V lam*; ghi ../output/KB26/r_time.json
  python3 e12_time.py --summary

Với mỗi cấu hình, tính CHÍNH XÁC bằng quy hoạch động (đối thủ thấy cả trạng thái lẫn số nợ):
  start[T]:  trung bình u xấu nhất của T bước đầu tiên, xuất phát từ mức nợ thấp nhất và trạng thái xấu nhất;
  window[T]: trung bình u xấu nhất của một quãng T bước bất kỳ về sau, tức là lấy min trên mọi trạng thái và mọi mức nợ;
  gr, gu:    giá trị dài hạn xấu nhất.
Dòng V = 0 là mốc so sánh: chính sách dừng tốt nhất mà RCAP tìm được khi biết P (J_u = tau).
"""
import argparse, json, os, time
from memory import *
from e6_bench import problem
CASES=dict(queue_L5=('queue_L5',0),crs=('crs',0),garnet=('garnet_S15A20',0),machine=None); TS=[10,30,100,300,1000,3000,10000,30000]

def case(name):
    if CASES[name] is None: P,R,U=gen.machine(8); return P,R,U,.5
    return problem(*CASES[name],.1,.5)
def run(name,V,share,sg=.1):
    P,R,U,tau=case(name); M=dense(P); t=time.time(); lam=optimum(M,R,U,tau,sg)[1]; c=Debt(M,R,U,tau,sg,V,fine=1.,floor=share*V*lam,buf=100); r,u=worst(M,R,c),worst(M,U,c)
    top=int(np.searchsorted(c.y,c.y[-1]/2)); h=np.zeros(M.S*len(c.act)); s=0; start,window=[],[]      # quãng bất kỳ: bỏ nửa trên của vùng đệm, nơi nợ bị cắt ở mức trên cùng
    for T in TS: L.mfinite(M.S,M.A,M.ptr,M.idx,M.p,flat(U),sg,len(c.act),c.act.ravel(),flat(c.nx),T-s,h); s=T; start.append(float(h[:M.S].min())/T); window.append(float(h[:top*M.S].min())/T)
    return dict(name=name,V=V,floor=c.y[0],share=share,tau=tau,opt=c.opt,lam=c.lam,zeta=c.zeta,gr=r[0],gu=u[0],T=TS,start=start,window=window,levels=len(c.y),sec=time.time()-t)

def stationary(name,sg=.1):
    P,R,U,tau=case(name); M=dense(P); t=time.time(); g=M.plan(R,U,sg,tau,T=600,starts=12,seed=0); j,ok=best_single(g[0],g[1],tau); pi=np.ascontiguousarray(g[2][j],float); h,f,tot,s,start=np.zeros(M.S),np.zeros(M.S*M.A),0.,0,[]; u=flat(U); x=d(); ix,p=M.idx.copy(),M.p.copy()
    for T in TS:
        for _ in range(T-s): L.reval(M.S,M.A,M.ptr,ix,p,u,pi.ravel(),sg,h,f,-1.,1,C.byref(x)); tot+=float(pi[0]@(u+f)[:M.A])      # h đã trừ h[0]; tot cộng dồn phần bị trừ
        s=T; start.append((tot+float(h.min()))/T)
    return dict(name=name,V=0.,floor=0.,share=0.,tau=tau,opt=optimum(M,R,U,tau,sg)[0],gr=M.ev(R,pi,sg)[0],gu=M.ev(U,pi,sg)[0],T=TS,start=start,window=start,sec=time.time()-t)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('names',nargs='*'); ap.add_argument('--summary',action='store_true'); ap.add_argument('--out',default=gen.output('KB26','r_time.json')); a=ap.parse_args()
    rows=json.load(open(a.out)) if os.path.exists(a.out) else []
    if not a.summary:
        done={(r['name'],r['V'],r['share']) for r in rows}
        for name in a.names or list(CASES):
            for V in (0.,30.,100.,300.):
                for share in (0.,.5,1.) if V else (0.,):
                    if (name,V,share) in done: continue
                    rows.append(run(name,V,share) if V else stationary(name)); json.dump(rows,open(a.out+'.moi','w')); os.replace(a.out+'.moi',a.out); print(name,V,share,f"{rows[-1]['sec']:.0f}s",flush=True)
    for r in rows: print(f"{r['name']:9s} V={r['V']:<4.0f} sàn {r['floor']:6.1f} | J_r {r['gr']:.4f} / OPT_H {r['opt']:.4f}, J_u-tau {r['gu']-r['tau']:+.1e} | hụt T bước đầu: "+' '.join(f"{t}:{max(0,r['tau']-x):.3f}" for t,x in zip(r['T'],r['start']))+' | quãng xấu nhất: '+' '.join(f"{t}:{max(0,r['tau']-x):.3f}" for t,x in zip(r['T'],r['window'])))
