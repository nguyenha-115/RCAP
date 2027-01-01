"""E20: RCAP-M ở cỡ 10.000 trạng thái (KB35), với chứng chỉ mới (certify.py). Ba bài của e11_large.py phóng to 10 lần.

  python3 e20_big.py                       # N = 0 (biết P), 100, 1000; ghi ../output/KB35/r_big.jsonl
  python3 e20_big.py fleet --N 0
  python3 e20_big.py --summary

Cách chấm như e11_large.py: phần thưởng chỉ có cận dưới (đúng với mọi hàm thử), tối ưu của mọi chính sách thì tính được chính xác, an toàn suy từ Mệnh đề 11(a)."""
import argparse,time,json,os
from e11_large import *
from certify import safe_policy
BIG=dict(fleet=lambda: fleet(4,10),garnet=lambda: garnet(10000,5,10,1),queues=lambda: queues(99))
def run(name,N,V,level=.5):
    sg=SIGMA[name]; M,R,U=BIG[name](); S,A=R.shape; one=lambda a: np.eye(A)[a]; tau,lo,hi=threshold(M,R,U,sg,level); t0=time.time(); opt,lam,zeta=optimum(M,R,U,tau,sg); t_opt=time.time()-t0; lcb=None
    E=M.sample(N,np.random.default_rng([35,N])) if N else M; t0=time.time()
    if N: E1,E2,_n,n2=halves(E,N,np.random.default_rng([36,N])); lcb,a=safe_policy(E1,E2,n2,U,sg,.1)
    else: a=solve(M,U,sg)[2]
    t_cert=time.time()-t0; t0=time.time(); c=Debt(E,R,U,tau,sg,V,fine=2.,grow=.08,safe=a,buf=30); plan=time.time()-t0; t0=time.time(); g=certify(M,R,U,c,most=3000,tol=5e-4)
    return dict(name=name,S=S,A=A,N=N,k=0,sigma=sg,level=level,tau=tau,umin=lo,umax=hi,opt=opt,lam=lam,zeta=zeta,V=V,levels=len(c.y),policies=c.size(),safe_true=M.ev(U,one(a),sg)[0],lcb=lcb,plan=plan,t_cert=t_cert,t_opt=t_opt,gr_low=g[0],steps=g[2],t_eval=time.time()-t0)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('names',nargs='*'); ap.add_argument('--N',type=int,nargs='*',default=[0,100,1000]); ap.add_argument('--V',type=float,default=100.); ap.add_argument('--summary',action='store_true'); ap.add_argument('--out',default=gen.output('KB35','r_big.jsonl')); a=ap.parse_args()
    rows=[json.loads(l) for l in open(a.out)] if os.path.exists(a.out) else []; done={(r['name'],r['N']) for r in rows}
    if not a.summary:
        for n in a.names or list(BIG):
            for N in a.N:
                if (n,N) in done: continue
                r=run(n,N,a.V); rows.append(r); open(a.out,'a').write(json.dumps(r,default=float)+'\n'); print({k:(round(v,5) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
    for r in rows: print(f"{r['name']:8s} S={r['S']} A={r['A']} sigma={r['sigma']} N={r['N']:<5d} OPT_H {r['opt']:.4f} J_r >= {r['gr_low']:.4f} (thua <= {100*(1-r['gr_low']/r['opt']):.2f}%) | dự phòng dư {r['safe_true']-r['tau']:+.4f}, chứng chỉ trừ ngưỡng {'–' if r['lcb'] is None else format(r['lcb']-r['tau'],'+.4f')} | lập kế hoạch {r['plan']:.0f} s, chứng chỉ {r['t_cert']:.0f} s")
