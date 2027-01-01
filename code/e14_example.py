"""E14: ví dụ minh họa cho chính sách nhớ nợ, và so ba lớp chính sách trên những bài mà tối ưu của luân phiên tìm được bằng vét cạn hoặc tìm kiếm kỹ.

  python3 e14_example.py            # Hình 11, khoảng nửa phút; ghi ../output/KB20/r_example.json
  python3 e14_example.py small      # 40 MDP nhỏ của KB4, ba mức ngưỡng, khoảng hai phút; ghi ../output/KB20/r_small.json
  python3 e14_example.py garnet     # 20 MDP Garnet của KB2, khoảng hai phút; ghi ../output/KB20/r_garnet.json

classes: MDP ở Hình 21 (3 trạng thái, 2 hành động, sigma = 0,2). Phần thưởng tốt nhất theo ngưỡng của ba lớp chính sách, và giá trị thật của RCAP-M tại tau của Hình 21.
path:    CRS, sigma = 0,1, V = 30. Mô phỏng một lượt chạy trong đó đối thủ nhắm r, rồi nhắm u, rồi lại nhắm r, mỗi giai đoạn 3.000 bước.
small:   lưới 41^3 chính sách, rồi ba vòng tìm thêm quanh 300 chính sách sát bao lồi nhất, mỗi vòng thu hẹp phạm vi 4 lần. OPT_H là cận trên đúng của mọi lớp.
garnet:  lời giải tham chiếu tính theo cách của bản thảo và theo bộ lập kế hoạch đã sửa (cùng 48 điểm khởi đầu, 800 vòng lặp), đặt cạnh cận trên OPT_H.
"""
import json, sys
from memory import *
from e6_bench import problem

def classes(seed=12,sg=.2,m=81):
    P,R,U=gen.garnet(3,2,2,seed=seed); M=dense(P); g=np.linspace(0,1,m); X=np.array(np.meshgrid(g,g,g,indexing='ij')).reshape(3,-1).T
    gr,gu=batch(M,R,U,np.stack([X,1-X],-1),sg); H=frontier(gr,gu); o=np.argsort(-gu); best=np.maximum.accumulate(gr[o]); gap=np.interp(gu[o],gu[H][::-1],gr[H][::-1])-best; k=int(np.argmax(gap)); tau=float(gu[o][k])
    ix,w,_=best_mix(gr,gu,tau); opt,lam,zeta=optimum(M,R,U,tau,sg); rc={}
    for V in (100.,300.,1000.): c=Debt(M,R,U,tau,sg,V); rc[int(V)]=[worst(M,R,c)[0],worst(M,U,c)[0]-tau,c.size()]
    T=np.linspace(gu.min(),gu.max(),60)[:-1]
    return dict(sigma=sg,tau=tau,stationary=float(best[k]),ts=float(np.dot(w,gr[ix])),opt=opt,lam=lam,zeta=zeta,rcapm=rc,memory=[T.tolist(),[optimum(M,R,U,float(t),sg)[0] for t in T]],hull=[gu[H].tolist(),gr[H].tolist()],pareto=[gu[o][::50].tolist(),best[::50].tolist()])

def path(name='crs',V=30.,T=3000,seed=1,sg=.1):
    P,R,U,tau=problem(name,0,sg,.5); M=dense(P); S=M.S; opt,lam,zeta=optimum(M,R,U,tau,sg); c=Debt(M,R,U,tau,sg,V,fine=1.); K=len(c.act)
    def adversary(cost):                                       # nước đi xấu nhất của đối thủ chỉ nhắm một tiêu chí, từ giá trị sau 20.000 bước trên hệ (s, mức nợ)
        h=np.zeros(S*K); L.mfinite(S,M.A,M.ptr,M.idx,M.p,flat(cost),sg,K,c.act.ravel(),flat(c.nx),20000,h); return h.reshape(K,S)
    H=adversary(R),adversary(U); rng=np.random.default_rng(seed); k=s=0; Y,rr,uu=[],[],[]
    for t in range(3*T):
        h=H[t//T%2]; a=c.act[k,s]; j=int(c.nx[k,s]); w=c.nx[k,s]-j; v=(1-w)*h[j]+(w*h[j+1] if w>0 else 0); q=P[s,a].copy(); rem=sg
        for i in np.argsort(-v): x=min(rem,q[i]); q[i]-=x; rem-=x
        q[np.argmin(v)]+=sg; Y.append(float(c.y[k])); rr.append(float(R[s,a])); uu.append(float(U[s,a])); s=rng.choice(S,p=q/q.sum()); k=j+int(rng.random()<w)
    for i in range(3): z=slice(i*T+T//3,(i+1)*T); print(f"  giai đoạn {i+1} (bỏ 1/3 đầu), đối thủ nhắm {'ru'[i%2]}: r {np.mean(rr[z]):.3f}, u {np.mean(uu[z]):.3f}, nợ/V trung bình {np.mean(Y[z])/V:.3f}")
    return dict(name=name,sigma=sg,V=V,T=T,tau=tau,opt=opt,lam=lam,Y=Y,r=rr,u=uu)

def small(sg=.1):
    g=np.linspace(0,1,41); X0=np.array(np.meshgrid(g,g,g,indexing='ij')).reshape(3,-1).T; out=[]
    for seed in range(200,240):
        P,R,U=gen.garnet(3,2,2,seed=seed); M=dense(P); X=X0; gr,gu=batch(M,R,U,np.stack([X,1-X],-1),sg); w=1/40; rng=np.random.default_rng(0)
        for _ in range(3):
            H=frontier(gr,gu); k=np.argsort(np.interp(gu,gu[H][::-1],gr[H][::-1])-gr)[:300]; Y=np.clip(X[np.repeat(k,20)]+rng.uniform(-w,w,(len(k)*20,3)),0,1)
            a,b=batch(M,R,U,np.stack([Y,1-Y],-1),sg); X,gr,gu,w=np.r_[X,Y],np.r_[gr,a],np.r_[gu,b],w/4
        lo=M.ev(U,np.eye(2)[solve(M,R,sg)[2]],sg)[0]; hi=solve(M,U,sg)[0]
        for lv in (.25,.5,.75):
            tau=lo+lv*(hi-lo); ix,w_,_=best_mix(gr,gu,tau); out.append(dict(seed=seed,sigma=sg,level=lv,tau=tau,stationary=float(gr[gu>=tau].max()),ts=float(np.dot(w_,gr[ix])),opt=optimum(M,R,U,tau,sg)[0]))
    for lv in (.25,.5,.75):
        q=[r for r in out if r['level']==lv]; h=np.array([r['opt']-r['ts'] for r in q]); t=np.array([r['ts']-r['stationary'] for r in q]); z=np.array([r['ts'] for r in q])
        print(f"mức {lv:.0%}: OPT_H - OPT_TS trung bình {h.mean():.4f} ({100*(h/z).mean():.1f}%), lớn nhất {h.max():.4f} ({100*(h/z).max():.0f}%), nhỏ nhất {h.min():.1e}, vượt 0,01: {(h>.01).sum()}/40 | OPT_TS - OPT_S trung bình {t.mean():.4f}, lớn nhất {t.max():.4f}, vượt 0,01: {(t>.01).sum()}/40")
    return out

def garnet(sg=.1):
    out=[]
    for i in range(20):
        P,R,U=gen.garnet(10,3,4,seed=1000+i); M=dense(P); lo=M.ev(U,np.eye(3)[solve(M,R,sg)[2]],sg)[0]; tau=lo+.5*(solve(M,U,sg)[0]-lo); r=dict(i=i,sigma=sg,tau=tau,opt=optimum(M,R,U,tau,sg)[0])
        for k,q in (('ref_draft',dict(eta=1.,tails=False)),('ref_new',{})): g=M.plan(R,U,sg,tau,T=800,starts=48,seed=999,**q); ix,w,ok=best_mix(g[0],g[1],tau); r[k]=float(np.dot(w,g[0][ix])) if ok else None
        out.append(r); print({a:(round(b,4) if isinstance(b,float) else b) for a,b in r.items()},flush=True)
    for k in ('ref_draft','ref_new'): h=np.array([1-r[k]/r['opt'] for r in out]); print(f"{k}: thua cận trên OPT_H trung bình {100*h.mean():.2f}%, trung vị {100*np.median(h):.2f}%, nhiều nhất {100*h.max():.2f}%; theo giá trị: {np.mean([r['opt']-r[k] for r in out]):.4f}, nhiều nhất {max(r['opt']-r[k] for r in out):.4f}")
    return out

if __name__=='__main__' and len(sys.argv)>1: k=sys.argv[1]; json.dump({'small':small,'garnet':garnet}[k](),open(gen.output('KB20',f'r_{k}.json'),'w'))
elif __name__=='__main__':
    a=classes(); print(f"MDP của Hình 21: dừng {a['stationary']:.4f} (trên lưới), luân phiên {a['ts']:.4f}, mọi chính sách {a['opt']:.4f}, lam* {a['lam']:.3f}; RCAP-M: "+', '.join(f"V={v}: J_r {x[0]:.4f}, J_u-tau {x[1]:+.0e}, {x[2]} chính sách" for v,x in a['rcapm'].items()))
    b=path(); print(f"CRS: OPT_H {b['opt']:.4f}, tau {b['tau']:.3f}, lam* {b['lam']:.3f}"); json.dump(dict(classes=a,path=b),open(gen.output('KB20','r_example.json'),'w'))
