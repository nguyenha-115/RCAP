"""E19: phép thử độc lập (KB34). MDP mới, chưa dùng ở bất cứ bước thiết kế nào; sigma, mức ngưỡng và cỡ mẫu rút ngẫu nhiên cho từng bài.

  python3 e19_fresh.py --jobs 6            # 240 bài; ghi ../output/KB34/r_fresh.jsonl
  python3 e19_fresh.py --summary

Mọi lựa chọn được cố định TRƯỚC khi chạy, không chỉnh lại sau khi xem kết quả:
  * bài thứ t dùng hạt giống [34, t]: t chia 3 dư 0 là Garnet, dư 1 là bảo trì máy, dư 2 là hàng đợi; kích thước và xác suất chuyển rút ngẫu nhiên (hàm make);
  * RCAP-M: hai mốc nợ, V = 300, chính sách dự phòng chọn từ nửa đầu mẫu, chứng chỉ ở mức delta = 0,1. RNPG và POC: lam = 50, có siết 2/lam;
  * tiêu chí: (1) trong các lần được chứng nhận, tỷ lệ chính sách dự phòng không an toàn không quá 10%; mọi lần chính sách dự phòng an toàn thì J_u >= tau - 1e-6;
              (2) khi N >= 1.000, RCAP-M lấy được trung bình ít nhất 90% phần thưởng có thể thêm so với chính sách an toàn nhất, tức là (J_r - g_safe)/(OPT_H - g_safe) >= 0,9;
              (3) trung bình J_r cao hơn RNPG an toàn và POC an toàn, tính trên các bài mà cả ba cùng giữ được ràng buộc.
Phép chạy thử kịch bản dùng t = 9000 trở lên, không trùng với các bài được chấm."""
import argparse,os,time
from certify import *
from e6_bench import read,pending,execute,gen
import rnpg,poc

def make(t):
    rng=np.random.default_rng([34,t]); kind=('garnet','machine','queue')[t%3]
    if kind=='garnet': S=int(rng.integers(8,26)); A=int(rng.integers(3,13)); P,R,U=gen.garnet(S,A,int(rng.integers(3,7)),seed=10000+t,utility=str(rng.choice(['conflict','uniform'])))
    else:
        P,R,U=gen.machine(int(rng.integers(6,15))) if kind=='machine' else gen.queue(int(rng.integers(3,13)))
        P=P*rng.uniform(.5,1.5,P.shape); P=P/P.sum(-1,keepdims=True)              # đổi mọi xác suất chuyển, giữ nguyên các bước chuyển có thể có
    return kind,P,R,U,float(rng.choice([.02,.05,.1,.2])),float(rng.uniform(.2,.8)),int(rng.choice([30,100,300,1000,3000,10000])),rng
def run(t):
    t0=time.time(); kind,P,R,U,sg,lv,N,rng=make(t); M=dense(P); S,A=R.shape; one=np.eye(A); lo=M.ev(U,one[solve(M,R,sg)[2]],sg)[0]; _g,_h,au=solve(M,U,sg); hi=M.ev(U,one[au],sg)[0]; tau=lo+lv*(hi-lo)
    E=M.sample(N,rng); E1,E2,_n,n2=halves(E,N,rng); lcb,a=safe_policy(E1,E2,n2,U,sg,.1); q=Net(E,R,U,tau,sg,300.,safe=a); r,u=worst(M,R,q),worst(M,U,q); opt=optimum(M,R,U,tau,sg); t1=time.time(); res={}
    rnpg.LAM=50.
    for m,p in (('rnpg-safe',rnpg.rnpg(E,R,U,sg,tau,True,seed=t)),('poc-safe',poc.poc(E,R,U,sg,tau,True,seed=t,lam=50.))): res[m]=[float(M.ev(c,p,sg,tol=1e-10)[0]) for c in (R,U)]
    return dict(name=kind,i=t,N=N,k=0,sigma=sg,level=lv,S=S,A=A,tau=tau,umin=lo,umax=hi,opt=opt[0],lam=opt[1],lcb=lcb,cert=bool(lcb>=tau),safe_true=M.ev(U,one[a],sg)[0],gr_safe=M.ev(R,one[au],sg)[0],gr=r[0],gu=u[0],err=max(r[1]-r[0],u[1]-u[0]),res=res,sec_m=t1-t0,sec=time.time()-t0)
def summary(rows):
    ok=lambda r: r['gu']>=r['tau']-1e-6
    def line(X,n):
        C=[r for r in X if r['cert']]; f=[(r['gr']-r['gr_safe'])/(r['opt']-r['gr_safe']) for r in X if r['opt']-r['gr_safe']>1e-3]
        Z=[r for r in X if ok(r) and all(v[1]>=r['tau']-1e-6 for v in r['res'].values())]
        print(f"{n:10s} {len(X):3d} bài | chứng nhận {len(C)}, sai {sum(r['safe_true']<r['tau']-1e-9 for r in C)} | dự phòng đúng mà vẫn vi phạm {sum(r['safe_true']>=r['tau'] and not ok(r) for r in X)} | vi phạm: RCAP-M {sum(not ok(r) for r in X)}, "+', '.join(f"{m} {sum(r['res'][m][1]<r['tau']-1e-6 for r in X)}" for m in ('rnpg-safe','poc-safe'))+(f" | J_r/OPT_H {np.mean([r['gr']/max(r['opt'],1e-9) for r in X]):.4f}, phần thưởng thêm lấy được {np.mean(f):.3f}" if f else '')+(f" | {len(Z)} bài cả ba cùng an toàn: "+' '.join(f"{v:.4f}" for v in (np.mean([r['gr'] for r in Z]),*(np.mean([r['res'][m][0] for r in Z]) for m in ('rnpg-safe','poc-safe'))))+f", RCAP-M thua {sum(r['gr']<max(v[0] for v in r['res'].values())-1e-3 for r in Z)} bài" if Z else ''))
    line(rows,'tất cả'); line([r for r in rows if r['N']>=1000],'N>=1000')
    for key in ('name','N','sigma'):
        for v in sorted({r[key] for r in rows}): line([r for r in rows if r[key]==v],str(v))
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--n',type=int,default=240); ap.add_argument('--first',type=int,default=0); ap.add_argument('--jobs',type=int,default=max(1,os.cpu_count()-2)); ap.add_argument('--resume',action='store_true'); ap.add_argument('--summary',action='store_true'); ap.add_argument('--out',default=gen.output('KB34','r_fresh.jsonl')); a=ap.parse_args()
    if not a.summary:
        pending(a.out,a.resume); done={r['i'] for r in read(a.out+'.dang_chay')}; execute(run,[t for t in range(a.first,a.first+a.n) if t not in done],a.out,a.jobs,10)
    summary(read(a.out))
