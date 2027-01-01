"""E16: RCAP chặt có chứng nhận, dành cho chính sách KHÔNG nhớ (Định lý 20). Nửa đầu mẫu: bộ lập kế hoạch của RCAP tìm các chính sách trên biên. Nửa sau: đi dọc biên từ chính sách
an toàn nhất về phía nhiều thưởng nhất, dừng ở lịch luân phiên cuối cùng còn được chứng nhận. Dùng đúng mẫu của KB7.

  python3 e16_mix.py --jobs 6            # ghi ../output/KB31/r_mix.jsonl
  python3 e16_mix.py --summary           # chỉ in bảng, so với các cách siết khác của KB9
"""
import argparse,os,time
from certify import *
from e6_bench import load,problem,read,key,pending,execute,gen,better_refs,add_rnpg
DELTA=.1

def walk(E1,E2,N2,R,U,sg,tau,cand,delta=DELTA):
    """cand: (g_r, g_u, PI) tính trên nửa đầu. Trả về (các chính sách, tỷ trọng, được chứng nhận, các cận dưới). Hai chính sách của một đoạn cùng phải có cận đúng nên mỗi cận dùng delta/2."""
    S,A=R.shape; one=np.eye(A); lcb,a=safe_policy(E1,E2,N2,U,sg,delta/2); H=frontier(cand[0],cand[1]); path=[one[a]]+[cand[2][j] for j in H]; bounds=[lcb]
    if lcb<tau: return [path[0]],[1.],False,bounds
    for j in range(1,len(path)):
        bounds.append(policy_bound(E1,E2,N2,U,path[j],sg,delta/2))
        if bounds[j]<tau: x=(bounds[j-1]-tau)/(bounds[j-1]-bounds[j]); return [path[j-1],path[j]],[1-x,x],True,bounds
    return [path[-1]],[1.],True,bounds
def run(task):
    name,i,N,k,sg,lv=task; t=time.time(); P,R,U,tau=problem(name,i,sg,lv); M=dense(P); E=dense(load(name)[f'Phat_N{N}'][i,k]); E1,E2,_n1,n2=halves(E,N,np.random.default_rng([7,i,N,k]))
    g=E1.plan(R,U,sg,tau,T=600,starts=20,seed=k); t1=time.time(); pis,w,ok,b=walk(E1,E2,n2,R,U,sg,tau,g); r,u=[float(sum(x*M.ev(c,p,sg,tol=1e-10)[0] for x,p in zip(w,pis))) for c in (R,U)]
    near=[p for p,x in zip(pis,w) if x>0]; tight=[M.ev(U,p,sg)[0] for p in near]                       # khoản siết thật ở điểm dừng: g_u thật của lịch trừ ngưỡng
    return dict(name=name,i=i,N=N,k=k,sigma=sg,level=lv,tau=tau,gr=r,gu=u,cert=bool(ok),steps=len(b),lcb0=b[0],gu_pair=tight,sec_plan=t1-t,sec=time.time()-t)

def summary(rows):
    R0=better_refs(read(gen.output('KB7','r_bench.jsonl')),gen.output('KB6','r_ref.jsonl')); ref={(r['name'],r['i']):r['OPT'] for r in R0 if r['N']==0 and r['sigma']==.1 and r['level']==.5}
    q=lambda r: (r['name'],r['i'],r['N'],r['k']); old={q(r):r['res'] for r in add_rnpg([r for r in R0 if r['N'] and r['sigma']==.1 and r['level']==.5],gen.output('KB8','r_rnpg.jsonl'))}; tight={q(r):r for r in read(gen.output('KB9','r_tight.jsonl')) if r['sigma']==.1 and r['level']==.5}
    cols=[('chặt',lambda r: old[q(r)]['strict']),('siết 0,1',lambda r: tight[q(r)]['grid']['0.1']),('siết căn',lambda r: tight[q(r)]['root']['0.15']),('RNPG an toàn',lambda r: old[q(r)]['rnpg-safe'])]
    print('thưởng / tham chiếu luân phiên, trong ngoặc là số lần vi phạm')
    for name in sorted({r['name'] for r in rows}):
        for N in sorted({r['N'] for r in rows if r['name']==name}):
            X=[r for r in rows if r['name']==name and r['N']==N]; f=lambda v: f"{np.mean([a[0]/ref[r['name'],r['i']] for a,r in zip(v,X)]):.3f} ({sum(a[1]<r['tau']-1e-6 for a,r in zip(v,X))})"
            line=f"{name:14s} N={N:<6d} {len(X):3d} lần | có chứng nhận {f([(r['gr'],r['gu']) for r in X])} đạt {100*np.mean([r['cert'] for r in X]):3.0f}%, dư thật {np.mean([r['gu']-r['tau'] for r in X]):.4f}"
            for c,g in cols:
                try: line+=f' | {c} {f([g(r) for r in X])}'
                except KeyError: pass
            print(line)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('names',nargs='*'); ap.add_argument('--jobs',type=int,default=max(1,os.cpu_count()-2)); ap.add_argument('--resume',action='store_true'); ap.add_argument('--summary',action='store_true'); ap.add_argument('--N',type=int,nargs='*')
    ap.add_argument('--sigma',type=float,default=.1); ap.add_argument('--level',type=float,default=.5); ap.add_argument('--out',default=gen.output('KB31','r_mix.jsonl')); a=ap.parse_args(); names=a.names or sorted(gen.SUITE)
    if not a.summary:
        T=[(n,i,int(q[6:]),k,a.sigma,a.level) for n in names for q in load(n) if q.startswith('Phat_N') and (not a.N or int(q[6:]) in a.N) for i in range(len(load(n)['P'])) for k in range(load(n)[q].shape[1])]
        done=pending(a.out,a.resume); T=[t for t in T if (t[0],t[1],t[2],t[3],None,t[4],t[5]) not in done]; T.sort(key=lambda t: -load(t[0])['P'][0].size); execute(run,T,a.out,a.jobs)
    summary(read(a.out))
