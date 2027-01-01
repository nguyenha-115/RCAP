"""E21: biến thể ngẫu nhiên của tám bộ chỉ có một MDP trong bộ chuẩn (KB36).

  python3 e21_variants.py --jobs 6            # 30 biến thể mỗi bộ, riêng Taxi 15; ghi ../output/KB36/r_variants.jsonl
  python3 e21_variants.py --summary

Mọi lựa chọn được cố định TRƯỚC khi chạy, không chỉnh lại sau khi xem kết quả:
  * biến thể thứ t của một bộ: mỗi xác suất chuyển nhân với một hệ số rút đều trong [0,5; 1,5] rồi chuẩn hóa lại (giữ nguyên các bước chuyển có thể có), mỗi giá trị
    thưởng và tiện ích nhân với hệ số rút đều trong [0,8; 1]; ba bộ lấy từ Colosseum còn chọn lại vùng nguy hiểm. sigma, mức ngưỡng và N đi qua đủ 27 tổ hợp của
    {0,02; 0,05; 0,1} x {25%; 50%; 75%} x {100; 1.000; 10.000}, xáo thứ tự theo từng bộ;
  * thiết lập của từng phương pháp giữ như các mục trước: RCAP-M hai mốc nợ, V = 300, dự phòng chọn từ nửa đầu mẫu; RCAP như e6_bench.py; RNPG, POC lam = 50;
  * tiêu chí: (1) RCAP-M: chứng nhận sai không quá 10%, và không vi phạm lần nào khi chính sách dự phòng an toàn thật;
              (2) ở TỪNG bộ, phần thưởng trung bình của RCAP-M không thấp hơn RNPG an toàn và POC an toàn quá 0,001, tính trên các bài mà cả ba giữ được ràng buộc;
              (3) ở TỪNG bộ, phần thưởng trung bình của RCAP nới lỏng không thấp hơn RNPG quá 0,001 (nhận xét chính của mục 8.8), tính trên mọi bài.
Phép chạy thử dùng t = 9000 trở lên."""
import argparse,os,time
from certify import *
from e6_bench import read,pending,execute,gen
from e4_learn import practical
import rnpg,poc
SETS=dict(crs=30,queue_L5=30,queue_L20=30,streaming=30,replacement=30,riverswim30=30,frozenlake=30,taxi=15)

def make(name,t):
    j=list(SETS).index(name); rng=np.random.default_rng([36,j,t]); kind,_s,_c,a=gen.SUITE[name]; P,R,U=gen.make(kind,seed=1000+t if kind in gen.COLOSSEUM else 0,**a)
    P=P*rng.uniform(.5,1.5,P.shape); P=P/P.sum(-1,keepdims=True); R=R*rng.uniform(.8,1,R.shape); U=U*rng.uniform(.8,1,U.shape)
    c=int(np.random.default_rng([36,j]).permutation(27)[t%27]); return P,R,U,(.02,.05,.1)[c%3],(.25,.5,.75)[c//3%3],(100,1000,10000)[c//9],rng
def run(task):
    name,t=task; t0=time.time(); P,R,U,sg,lv,N,rng=make(name,t); M=dense(P); S,A=R.shape; one=np.eye(A); lo,hi=gen.u_range(P,R,U,sg); tau=lo+lv*(hi-lo); au=solve(M,U,sg)[2]
    E=M.sample(N,rng); E1,E2,_n,n2=halves(E,N,rng); lcb,a=safe_policy(E1,E2,n2,U,sg,.1); q=Net(E,R,U,tau,sg,300.,safe=a); r,u=worst(M,R,q),worst(M,U,q); opt=optimum(M,R,U,tau,sg); sec=dict(m=time.time()-t0); res={}; rnpg.LAM=50.
    def true(pis,w): return [float(sum(x*M.ev(c,p,sg,tol=1e-10)[0] for x,p in zip(w,pis))) for c in (R,U)]
    t1=time.time(); g0=E.plan(R,U,sg,tau,T=600,starts=20,seed=t); H=min(g0[3],1/sg); d_=.1*H*practical(S,A,N)
    g1=[np.concatenate(z) for z in zip(g0[:3],E.plan(R,U,sg,tau+d_,T=600,starts=10,seed=t,tails=False,spread=False)[:3])]
    for m,g,x in (('relaxed',g0,0.),('strict01',g1,d_)): ix,w,ok=best_mix(g[0],g[1],tau+x); res[m]=true([g[2][i] for i in ix],w)+[bool(ok)]
    sec['rcap']=time.time()-t1; t1=time.time()
    for m,s in (('rnpg',False),('rnpg-safe',True)): res[m]=true([rnpg.rnpg(E,R,U,sg,tau,s,seed=t)],[1.])
    sec['rnpg']=time.time()-t1; t1=time.time(); res['poc-safe']=true([poc.poc(E,R,U,sg,tau,True,seed=t,lam=50.)],[1.]); sec['poc']=time.time()-t1
    return dict(name=name,i=t,N=N,k=0,sigma=sg,level=lv,S=S,A=A,tau=tau,umin=lo,umax=hi,opt=opt[0],lam=opt[1],lcb=lcb,cert=bool(lcb>=tau),safe_true=M.ev(U,one[a],sg)[0],gr_safe=M.ev(R,one[au],sg)[0],gr=r[0],gu=u[0],err=max(r[1]-r[0],u[1]-u[0]),res=res,secs=sec,sec=time.time()-t0)
def summary(rows):
    ok=lambda r: r['gu']>=r['tau']-1e-6; bad=lambda r,m: r['res'][m][1]<r['tau']-1e-6
    for n in [*SETS,None]:
        X=[r for r in rows if n in (None,r['name'])]
        if not X: continue
        Z=[r for r in X if ok(r) and not bad(r,'rnpg-safe') and not bad(r,'poc-safe')]; C=[r for r in X if r['cert']]; mean=lambda X,m: np.mean([r['gr'] if m=='m' else r['res'][m][0] for r in X])
        print(f"{n or 'tất cả':12s} {len(X):3d} bài | chứng nhận {len(C)}, sai {sum(r['safe_true']<r['tau']-1e-9 for r in C)}, dự phòng đúng mà vi phạm {sum(r['safe_true']>=r['tau'] and not ok(r) for r in X)} | RCAP-M/OPT_H {np.mean([r['gr']/r['opt'] for r in X]):.4f} | {len(Z)} bài cả ba an toàn: M {mean(Z,'m'):.4f} RNPG-s {mean(Z,'rnpg-safe'):.4f} POC-s {mean(Z,'poc-safe'):.4f} thua {sum(r['gr']<max(r['res'][m][0] for m in ('rnpg-safe','poc-safe'))-1e-3 for r in Z)}"
              f" | nới lỏng {mean(X,'relaxed'):.4f} chặt 0,1 {mean(X,'strict01'):.4f} RNPG {mean(X,'rnpg'):.4f}, nới lỏng thua RNPG {sum(r['res']['relaxed'][0]<r['res']['rnpg'][0]-1e-3 for r in X)} | vi phạm: M {sum(not ok(r) for r in X)} "+' '.join(f"{m} {sum(bad(r,m) for r in X)} ({max(0,max(r['tau']-r['res'][m][1] for r in X)):.3f})" for m in X[0]['res'])+f" | giây M {np.mean([r['secs']['m'] for r in X]):.0f}")
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('names',nargs='*'); ap.add_argument('--first',type=int,default=0); ap.add_argument('--n',type=int); ap.add_argument('--jobs',type=int,default=max(1,os.cpu_count()-2)); ap.add_argument('--resume',action='store_true'); ap.add_argument('--summary',action='store_true'); ap.add_argument('--out',default=gen.output('KB36','r_variants.jsonl')); a=ap.parse_args()
    if not a.summary:
        pending(a.out,a.resume); done={(r['name'],r['i']) for r in read(a.out+'.dang_chay')}; T=[(n,t) for n in a.names or SETS for t in range(a.first,a.first+(a.n or SETS[n]))]
        T.sort(key=lambda x: -gen.make(gen.SUITE[x[0]][0],**({} if gen.SUITE[x[0]][0] in gen.COLOSSEUM else gen.SUITE[x[0]][3]))[0].size); execute(run,[x for x in T if x not in done],a.out,a.jobs,10)
    summary(read(a.out))
