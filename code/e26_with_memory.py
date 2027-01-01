"""E26 (KB40): so RCAP-M và lá chắn với các cách CÓ NHỚ khác.

  gcc -O3 -march=native -shared -fPIC -o libsaute.so saute.c -lm
  python3 e26_with_memory.py queue --jobs 6    # hàng đợi ảo [27] trên các bộ mẫu của KB28; ghi ../output/KB40/r_queue.jsonl
  python3 e26_with_memory.py saute --jobs 6    # Sauté RL [38], biết đúng P, tiêu chí mọi quãng T bước; ghi ../output/KB40/r_saute.jsonl

queue:  nominal = hàng đợi ảo lập trên mô hình học, không bền vững (đúng như [27]); robust = cùng cách đó nhưng mỗi bài con là MDP bền vững, không có lưới an toàn.
        Cả hai dùng V của RCAP-M, và được chấm chính xác trước đối thủ thấy cả trạng thái lẫn mức nợ.
saute:  mỗi lượt T bước có ngân sách T(1-tau1). nominal lập kế hoạch với sigma = 0, robust với đúng sigma. Dò tau1 >= tau và mức phạt; khi ngân sách cạn thì chơi chính sách
        bền vững có g_u lớn nhất (có lợi cho Sauté). Giữ lại cấu hình có J_r lớn nhất trong số các cấu hình mà mọi quãng T bước đạt tau."""
import argparse,os,time
from memory import *
from e6_bench import load,problem,read,pending,execute,gen
Z=C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'libsaute.so')); ci=C.c_int; I8=np.ctypeslib.ndpointer(np.int8,flags='C')
Z.saute.argtypes=[ci,ci,I,I,D,d,D,D,ci,d,d,I,ci,ci,D,I8,ci]
def queue(task):
    name,i,N,k,sg,lv=task; t=time.time(); P,R,U,tau=problem(name,i,sg,lv); M=dense(P); E=dense(load(name)[f'Phat_N{N}'][i,k]); out=dict(name=name,i=i,N=N,k=k,sigma=sg,level=lv,tau=tau)
    for m,s0 in (('nominal',1e-3),('robust',sg)):
        c=Debt(E,R,U,tau,s0,300.); c.sigma=sg; a,b=worst(M,R,c),worst(M,U,c); out[m]=dict(gr=a[0],gu=b[0],err=max(a[1]-a[0],b[1]-b[0]))
    return dict(out,sec=time.time()-t)
def thresholds(tau,gm):
    """Ngưỡng dò cho Sauté: rải từ tau tới gần g_u lớn nhất, và dày hơn quanh (1+tau)/2, nơi hai lượt liền nhau tiêu dồn ngân sách vẫn không quá mức cho phép của một quãng."""
    c=(1+tau)/2; return sorted({t for t in [tau+f*(gm-tau) for f in (0,.03,.1,.2,.35,.4,.45,.5,.6,.7)]+[c,c+.01,c+.025,c+.05] if t<gm})
def saute(task):
    name,i,T,sg,lv,mode=task; t0=time.time(); P,R,U,tau=problem(name,i,sg,lv); M=dense(P); S,A=M.S,M.A; gm,_,safe=solve(M,U,sg); u=flat(U); s0=sg if mode=='robust' else 0.
    dz=min(1.,max(.25,T/600)); res=[]; cost=(1-np.asarray(u).reshape(S,A))/dz
    for t1 in thresholds(tau,gm):
        K=int(T*(1-t1)/dz+1e-9)+1                                              # mức ngân sách 0..K-1, đầy là K-1; bước chẵn để chi phí 0/1 không bị làm tròn
        if K<3: continue
        for pen in (0.,1.,10.):
            pol=np.zeros(T*K*S,np.int8); go=lambda c,s,p,a,b,W,plan: Z.saute(S,A,M.ptr,M.idx,M.p,s,flat(c),u,K,dz,p,safe,a,b,W,pol,plan)
            w=np.zeros(S)
            for _ in range(2): W=np.tile(w,(K+1,1)); go(R,s0,pen,0,T,W,1); w=W[K-1]-W[K-1].max()      # lượt sau bắt đầu lại với ngân sách đầy
            w=np.zeros(S); gr=-9.
            for _ in range(3): W=np.tile(w,(K+1,1)); go(R,sg,0.,0,T,W,0); gr=max(gr,float((W[K-1]-w).min())/T); w=W[K-1]-W[K-1].max()
            fs=np.linspace(0,T,6,endpoint=False).astype(int); seen={}; reach=np.zeros(K+1,bool); reach[K-1]=True; Q=pol.reshape(T,K,S)      # mức ngân sách tới được sau f bước
            for q in range(fs[-1]+1):
                if q in fs: seen[q]=reach.copy()
                k=np.flatnonzero(reach[:K]); y=k[:,None]-cost[np.arange(S),Q[q][k]]; out=y<-1e-9; j=np.minimum(np.maximum(y,0).astype(int),K-2); wt=np.maximum(y,0)-j; n=np.zeros(K+1,bool); n[K]=reach[K] or out.any(); n[j[~out&(wt<1-1e-9)]]=True; n[j[~out&(wt>1e-9)]+1]=True; reach=n
            win=np.inf
            for f in fs:                                                       # quãng T bước bắt đầu ở bước f của một lượt
                W=np.zeros((K+1,S))
                if f: go(U,sg,0.,0,f,W,0); W=np.tile(W[K-1],(K+1,1))
                go(U,sg,0.,f,T,W,0); win=min(win,float(W[seen[f]].min())/T)
            res.append(dict(t1=t1,pen=pen,gr=gr,win=win-tau))
    ok=[r for r in res if r['win']>=-1e-9]
    return dict(name=name,i=i,N=0,k=int(mode=='robust'),c=T,sigma=sg,level=lv,tau=tau,T=T,mode=mode,plain=next(r for r in res if r['t1']==tau and r['pen']==1),best=max(ok,key=lambda r:r['gr']) if ok else None,near=max(res,key=lambda r:r['win']),sec=time.time()-t0)
def summary(mode,rows):
    from e8_memory import best
    top=best()
    if mode=='queue':
        mem={(r['name'],r['i'],r['N'],r['k']):r for r in read(gen.output('KB21','r_memory.jsonl')) if r['sigma']==.1 and r['level']==.5}
        for N in sorted({r['N'] for r in rows}):
            print(f'N={N}: phần thưởng (số lần vi phạm, hụt nhiều nhất)')
            for n in sorted({r['name'] for r in rows}):
                X=[r for r in rows if r['name']==n and r['N']==N]; Y=[mem[n,r['i'],N,r['k']] for r in X]; f=lambda G: f"{np.mean([g['gr'] for g in G]):.4f} ({sum(g['gu']<r['tau']-1e-6 for g,r in zip(G,X))}/{len(X)}, {max(0,max(r['tau']-g['gu'] for g,r in zip(G,X))):.4f})"
                print(f"  {n:14s} hàng đợi ảo {f([r['nominal'] for r in X])} | bản bền vững {f([r['robust'] for r in X])} | RCAP-M {f(Y)}")
    else:
        sh=[r for r in read(gen.output('KB39','r_shield.jsonl')) if r['k']]
        by={(r['name'],r['T'],r['mode']):r for r in rows}
        for n,T in sorted({k[:2] for k in by}):
            o=top[n,0,.1,.5]; g=max(q[m]['gr'] for q in sh if (q['name'],q['T'])==(n,T) for m in ('theorem','tuned') if q.get(m)); L=[]
            for m in ('nominal','robust'):
                r=by.get((n,T,m)); L.append(f'{m}: –' if r is None else f"{m}: nguyên bản J_r {r['plain']['gr']/o:.3f}, quãng xấu nhất {r['plain']['win']:+.4f}; đã dò {'không có' if r['best'] is None else format(r['best']['gr']/o,'.3f')} (gần nhất {r['near']['win']:+.4f})")
            print(f'{n:14s} T={T:<5d} '+' | '.join(L)+f' | lá chắn {g/o:.3f}')
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['queue','saute']); ap.add_argument('names',nargs='*'); ap.add_argument('--jobs',type=int,default=6); ap.add_argument('--resume',action='store_true'); ap.add_argument('--summary',action='store_true'); ap.add_argument('--T',type=int,nargs='*',default=[100,300,1000]); ap.add_argument('--out'); a=ap.parse_args(); q=a.mode=='queue'
    names=a.names or [n for n in sorted(gen.SUITE) if q or n!='taxi']; out=a.out or gen.output('KB40',f'r_{a.mode}.jsonl')
    if not a.summary:
        T=[(n,i,N,k,.1,.5) for n in names for i in range(len(load(n)['P'])) for N in (100,1000,10000) for k in range(2 if n.startswith('garnet') else 5)] if q else [(n,0,t,.1,.5,m) for n in names for t in a.T for m in ('nominal','robust')]
        kk=(lambda t:(t[0],t[1],t[2],t[3],None,t[4],t[5])) if q else (lambda t:(t[0],t[1],0,int(t[5]=='robust'),t[2],t[3],t[4])); done=pending(out,a.resume); T=[t for t in T if kk(t) not in done]; T.sort(key=lambda t:-load(t[0])['P'][0].size*(1 if q else t[2])); execute(queue if q else saute,T,out,a.jobs,20 if q else 3)
    summary(a.mode,read(out))
