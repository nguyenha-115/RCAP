"""E18: cần nhớ bao nhiêu (KB33). Thay số nợ bằng K mức cách đều; giữa hai mức thì làm tròn ngẫu nhiên, nên bộ nhớ chỉ là một số nguyên từ 0 tới K-1.

  python3 e18_levels.py --jobs 6            # 10 bộ (MDP đầu tiên) x K = 2, 3, 4, 6, 8, 12, 16, 32; ghi ../output/KB33/r_levels.jsonl
  python3 e18_levels.py --summary

Mức k chơi chính sách tối ưu của r + k*step*u, mức cao nhất chơi chính sách dự phòng. Nợ bị cắt ở mức cao nhất nên ràng buộc hụt một chút: bù bằng cách tính nợ theo tau + x, với x nhỏ nhất
để J_u >= tau (tính chính xác trên hệ (trạng thái, mức nợ)). Với mỗi K, tìm trên lưới khoảng cách mức omega và bước hệ số `step`, giữ cặp có J_r lớn nhất."""
import argparse,os,time
from memory import *
from e6_bench import load,problem,read,key,pending,execute,gen,better_refs
from e8_memory import best,refs
KS=(2,3,4,6,8,12,16,32)

class Few:
    """bộ điều khiển K mức: y_k = k*omega, hành động act[k]"""
    def __init__(s,M,U,act,omega,tau,sigma):
        K=len(act); s.sigma=sigma; s.y=omega*np.arange(K); s.act=np.array(act,np.int32); t=np.clip(s.y[:,None]+tau-U[np.arange(M.S)[None],s.act],0,s.y[-1]); j=np.minimum((t/omega).astype(int),K-2); s.nx=j+t/omega-j; s.start=0
def run(task):
    name,i,K,sg,lv=task; t0=time.time(); P,R,U,tau=problem(name,i,sg,lv); M=dense(P); safe=fallback(M,U,tau,sg)[0]; one=np.eye(M.A); room=M.ev(U,one[safe],sg)[0]-tau; opt,lam,_z=optimum(M,R,U,tau,sg); memo={}; bst=None
    def act(l):
        l=round(l,9)
        if l not in memo: memo[l]=solve(M,(R+l*U)/(1+l),sg)[2]
        return memo[l]
    base=max(lam,.02)
    for step in [base*q for q in ((0.,.5,1.,2.) if K==2 else (.125,.25,.5,1.,2.,4.))]:
        A=[act(k*step) for k in range(K-1)]+[safe]
        if K==2: A[0]=act(step)
        for omega in (1.,3.,10.,30.,100.,300.):
            x=0.; ok=False
            for it in range(12):                                            # J_u tăng gần như tuyến tính theo x: lặp dây cung
                if x>=room: break
                c=Few(M,U,A,omega,tau+x,sg); u=worst(M,U,c)[0]; e=tau-u
                if e<=1e-7: ok=True; break
                x=max(x+1e-7,x+1.05*e)
            if ok:
                r=worst(M,R,c)[0]
                if bst is None or r>bst['gr']: bst=dict(gr=r,gu=u,step=step,omega=omega,x=x)
    return dict(name=name,i=i,N=0,k=0,c=K,K=K,sigma=sg,level=lv,tau=tau,opt=opt,safe=M.ev(R,one[safe],sg)[0],**(bst or dict(gr=M.ev(R,one[safe],sg)[0],gu=tau+room,step=None,omega=None,x=None)),sec=time.time()-t0)
def summary(rows):
    ref=refs(); print('J_r / OPT_H theo số mức nhớ K; K = 1 là lịch luân phiên tốt nhất đã biết (không nhớ), cột cuối là RCAP-M với V = 1000')
    top={(r['name'],r['i']):r['V']['1000']['gr']/r['opt'] for r in read(gen.output('KB20','r_memory.jsonl')) if r['sigma']==.1 and r['level']==.5}
    for n in sorted({r['name'] for r in rows}):
        X={r['K']:r for r in rows if r['name']==n and r['i']==0}; a=next(iter(X.values())); print(f"{n:14s} K=1: {ref[n,0,.1,.5]/a['opt']:.3f} | "+' '.join(f"{k}: {X[k]['gr']/X[k]['opt']:.3f}" for k in sorted(X))+f" | {top[n,0]:.3f}")
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('names',nargs='*'); ap.add_argument('--jobs',type=int,default=max(1,os.cpu_count()-2)); ap.add_argument('--resume',action='store_true'); ap.add_argument('--summary',action='store_true'); ap.add_argument('--K',type=int,nargs='*',default=KS); ap.add_argument('--out',default=gen.output('KB33','r_levels.jsonl')); a=ap.parse_args()
    if not a.summary:
        done=pending(a.out,a.resume); T=[t for n in (a.names or sorted(gen.SUITE)) for K in a.K if (*(t:=(n,0,K,.1,.5))[:2],0,0,K,.1,.5) not in done]; T.sort(key=lambda t: -load(t[0])['P'][0].size*t[2]); execute(run,T,a.out,a.jobs,5)
    summary(read(a.out))
