"""E22: cận trên có chứng nhận cho chính sách không nhớ (dừng, luân phiên) bằng nhánh cận (KB37).

Với mọi lam >= 0:  OPT_TS(tau) <= max_{pi dừng} { g_r^pi + lam g_u^pi } - lam tau.  Hai kịch bản xấu nhất tách rời nên bài max này không lồi (và NP-khó), nhưng
chặn trên được trong từng hộp chính sách [l,u]: cố định MỘT hạt nhân hợp lệ cho mỗi đối thủ (hạt nhân nào cũng cho cận trên đúng), rồi nới các tích pi(a|s) d(s)
bằng bất đẳng thức McCormick. Đó là một quy hoạch tuyến tính; sai số của phần nới nhỏ dần theo bình phương cỡ hộp. Chia hộp cho tới khi mọi hộp có cận <= giá trị tốt nhất + eps.

  python3 e22_bound.py [tên bộ] --jobs 5 [--limit giây]      # ghi ../output/KB37/r_bound.jsonl
"""
import argparse,heapq,json,os,time
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog,minimize_scalar
from memory import *
from e6_bench import read,problem,gen
from certify import *

def kernel(P,h,sigma):
    """hạt nhân xấu nhất trong hình cầu TV cho hàm thế h: bỏ sigma khối lượng ở phần h cao, dồn vào trạng thái thấp nhất"""
    o=np.argsort(-h,kind='stable'); X=P[:,:,o]; c=np.cumsum(X,-1); rem=np.clip(sigma-(c-X),0,X); Q=np.empty_like(P); Q[:,:,o]=X-rem; Q[:,:,int(np.argmin(h))]+=rem.sum(-1); return Q
class Prob:
    def __init__(s,P,R,U,sg):
        s.P,s.sg,s.S,s.A=P,sg,*R.shape; s.M=dense(P); s.c=[R,U]
    def val(s,pi): z=[s.M.ev(c,pi,s.sg,tol=1e-12) for c in s.c]; return [x[0] for x in z],[x[1] for x in z]
def occ_bounds(Q,l,u):
    """chặn dưới, trên của phân phối dừng d(s) trên mọi chính sách trong hộp, với hạt nhân Q: 2S bài MDP giải bằng lặp chính sách; cận lấy từ phần dư nên đúng với mọi h"""
    S,A=l.shape; B=2*S; C=np.r_[np.eye(S),-np.eye(S)]; h=np.zeros((B,S)); room=(1-l.sum(1))[None,:,None]; w=u-l; ix=np.arange(S); best=np.full(B,np.inf); base=np.einsum('sa,sax->sx',l,Q)
    for it in range(12):
        q=h@Q.reshape(S*A,S).T; q=q.reshape(B,S,A); o=np.argsort(-q,-1); wo=w[ix[None,:,None],o]; cw=np.cumsum(wo,-1); add=np.clip(room-(cw-wo),0,wo); p=np.empty_like(add); np.put_along_axis(p,o,add,-1); p+=l
        e=C+(p*q).sum(-1)-h; new=np.minimum(best,e.max(1))
        if it and (best-new).max()<1e-7: best=new; break
        best=new; T=np.einsum('bsa,sax->bsx',p,Q); M_=np.eye(S)-T; M_[:,:,0]+=1.; h=np.linalg.solve(M_,C[...,None])[...,0]; h=h-h[:,:1]          # h(0) = gain khi cộng cột 0; trừ đi để h(0) = 0
    return np.clip(-best[S:],0,1),np.clip(best[:S],0,1)
def lp(pb,l,u,comps,lam,need=0.):
    """comps: danh sách (hạt nhân Q, x, y), mỗi phần tử là một ràng buộc đúng x g_r + y g_u <= gain của x r + y u dưới Q (một hạt nhân cố định không thể tệ hơn trường hợp xấu nhất).
    Biến: g_r, g_u, pi(s,a), rồi với mỗi hạt nhân: d(s), w(s,a) = pi d. Tối đa g_r + lam g_u với g_u >= need. Trả về (cận trên, pi, [(d, w)])"""
    S,A=l.shape; n=S*A; J=len(comps); N=2+n+J*(S+n); L_,U_=l.ravel(),u.ravel(); i=np.arange(n); st=np.repeat(np.arange(S),A); obj=np.zeros(N); obj[:2]=-1.,-lam; one=np.ones(n)
    lb,ub,bu=[np.array([0.,need]),L_],[np.ones(2),U_],[]; er,ec,ev,be=[st],[2+i],[one],[np.ones(S)]; ar,ac,av=[],[],[]; row=S
    for k,(Q,cx,cy) in enumerate(comps):
        dlo,dhi=occ_bounds(Q,l,u); D0,D1=dlo[st],dhi[st]; d0=2+n+k*(S+n); w0=d0+S
        er+=[row+np.arange(S),row+st]; ec+=[d0+np.arange(S),w0+i]; ev+=[np.ones(S),-one]; row+=S; be.append(np.zeros(S))           # d(s) = tổng w(s,a)
        K=Q.reshape(n,S); x,y=np.nonzero(K); er+=[row+st,row+y]; ec+=[w0+i,w0+x]; ev+=[one,-K[x,y]]; row+=S; be.append(np.zeros(S))        # d là phân phối dừng của hạt nhân
        er.append(np.full(S,row)); ec.append(d0+np.arange(S)); ev.append(np.ones(S)); row+=1; be.append(np.ones(1))
        for q,(cp,cd,sg,rhs) in enumerate(((D0,L_,1,L_*D0),(D1,U_,1,U_*D1),(D0,U_,-1,-U_*D0),(D1,L_,-1,-L_*D1))):                    # bốn bất đẳng thức McCormick
            r=(4*k+q)*n+i; ar+=[r,r,r]; ac+=[2+i,d0+st,w0+i]; av+=[sg*cp,sg*cd,-sg*one]; bu.append(rhs)
        r=np.full(n,4*J*n+k); ar+=[r,r[:2]]; ac+=[w0+i,np.arange(2)]; av+=[-(cx*pb.c[0]+cy*pb.c[1]).ravel(),np.array([cx,cy],float)]
        lb+=[dlo,L_*D0]; ub+=[dhi,U_*D1]
    bu.append(np.zeros(J)); f=lambda r,c,v,m: sp.csc_matrix((np.concatenate(v),(np.concatenate(r),np.concatenate(c))),shape=(m,N))
    r=linprog(obj,f(ar,ac,av,4*J*n+J),np.concatenate(bu),f(er,ec,ev,row),np.concatenate(be),np.c_[np.concatenate(lb)-1e-8,np.concatenate(ub)+1e-8],method='highs')
    if r.status!=0: return (-np.inf if r.status==2 and need>0 else np.inf),None,None
    x=r.x; return -r.fun,x[2:2+n].reshape(S,A),[(x[(d:=2+n+k*(S+n)):d+S],x[d+S:d+S+n].reshape(S,A)) for k in range(J)]
def solve_box(pb,l,u,lam,comps=(),rounds=4,stop=-9.,need=0.,mix=None):
    """thêm dần hạt nhân (cắt phẳng): bắt đầu từ các hạt nhân của hộp cha còn tác dụng, mỗi vòng thêm hạt nhân xấu nhất của nghiệm hiện tại"""
    pi=l+(u-l)*((1-l.sum(1))/np.maximum((u-l).sum(1),1e-300))[:,None]; best=np.inf; out=None; val=-9.; arg=pi; mix=lam if mix is None else mix; cs=list(comps)
    for t in range(rounds):
        pi=np.clip(pi,0,1); pi/=pi.sum(1,keepdims=True); g,h=pb.val(pi); v=g[0]+lam*g[1] if g[1]>=need-1e-9 else -9.
        if v>val: val,arg=v,pi.copy()
        if out is not None and best-v<.02*(best-stop): break
        new=[(kernel(pb.P,h[0],pb.sg),1.,0.),(kernel(pb.P,h[1],pb.sg),0.,1.)]
        if not cs: c=pb.c[0]+mix*pb.c[1]; y=solve(pb.M,c,pb.sg)[1]; new.append((kernel(pb.P,y,pb.sg),1.,mix))
        cs+=[q for q in new if not any(q[1:]==c[1:] and np.abs(q[0]-c[0]).max()<1e-12 for c in cs)]
        z=lp(pb,l,u,cs,lam,need)
        if z[1] is None: best=min(best,z[0]); break             # vô nghiệm: hộp không chứa chính sách nào đạt need; lỗi khác của bộ giải: giữ cận cũ
        old=best; best=min(best,z[0]); out=z if out is None or z[0]<=old else out; pi=z[1]
        if best<=stop or (t and old-best<.05*(best-stop)): break
    both=[c for c in cs if c[1] and c[2]]; return best,out,val,arg,both[-1:]+[c for c in cs if not (c[1] and c[2])][-6:]
def bnb(pb,lam,inc,eps,limit,need=0.,mix=None,log=None):
    """max trên mọi chính sách dừng của g_r+lam g_u (chỉ xét g_u >= need): trả về (cận trên, giá trị tốt nhất, số hộp, giây)"""
    S,A=pb.S,pb.A; t0=time.time(); l,u=np.zeros((S,A)),np.ones((S,A)); b=solve_box(pb,l,u,lam,need=need,mix=mix,stop=inc+eps); inc=max(inc,b[2]); H=[(-b[0],0,l,u,b)]; n=1; done=-np.inf
    while H and max(-H[0][0],done)>inc+eps and time.time()-t0<limit:
        up,_,l,u,b=heapq.heappop(H); _v,pi,dw=b[1]; e=sum(abs(w-pi*d[:,None]) for d,w in dw)*(u-l>1e-9)
        if e.max()<1e-12: e=u-l
        s,a=np.unravel_index(np.argmax(e),e.shape); w=u[s,a]-l[s,a]; m=np.clip(.7*pi[s,a]+.3*(l[s,a]+u[s,a])/2,l[s,a]+.1*w,u[s,a]-.1*w)
        for side in (0,1):
            l2,u2=l.copy(),u.copy()
            if side: l2[s,a]=m
            else: u2[s,a]=m
            u2[s]=np.minimum(u2[s],1-(l2[s].sum()-l2[s])); l2[s]=np.maximum(l2[s],1-(u2[s].sum()-u2[s]))
            if (l2[s]>u2[s]+1e-12).any(): continue              # hộp rỗng
            c=solve_box(pb,l2,u2,lam,b[4],stop=inc+eps,need=need,mix=mix); n+=1; inc=max(inc,c[2]); top=min(c[0],-up)
            if top<=inc+eps or c[1] is None: done=max(done,top)
            else: heapq.heappush(H,(-top,n,l2,u2,c))
        if log and n%log<2: print(n,len(H),round(-H[0][0],5) if H else None,round(inc,5),round(time.time()-t0,1),flush=True)
    return max(-H[0][0] if H else -np.inf,done,inc),inc,n,time.time()-t0
def found():
    """mọi điểm (g_r, g_u) và chính sách đơn tốt nhất mà KB6, KB7 đã tìm được khi biết P"""
    pts,one,top={},{},{}
    for r in read(gen.output('KB6','r_ref.jsonl')):
        k=r['name'],r['i'],r['sigma']; pts.setdefault(k,[]).extend(zip(r['gr'],r['gu']))
        if r['single'] is not None: one[(*k,r['level'])]=max(one.get((*k,r['level']),-9),r['single'])
    return {k:np.array(v) for k,v in pts.items()},one
def run(task):
    name,i,sg,lv,cls,limit=task; P,R,U,tau=problem(name,i,sg,lv); pb=Prob(P,R,U,sg); G,one=PTS; G=G[name,i,sg]; ref=REF[name,i,sg,lv]; top,mu,_z=optimum(pb.M,R,U,tau,sg)
    ends=[pb.val(np.eye(pb.A)[solve(pb.M,c,sg)[2]])[0] for c in (R,U)]; G=np.vstack([G,ends]); f=lambda x: (G[:,0]+x*G[:,1]).max()-x*tau
    if cls=='TS':
        X=np.r_[0,np.geomspace(1e-4,1e3,20000)]; lam=float(X[int(np.argmin([f(x) for x in X]))]); lo=ref; b=bnb(pb,lam,f(lam)+lam*tau,EPS,limit); ub=b[0]-lam*tau; inc=b[1]-lam*tau
    else: lam=mu; lo=one.get((name,i,sg,lv),ref); b=bnb(pb,0.,lo,EPS,limit,need=tau,mix=min(mu,1e3)); ub,inc=b[0],b[1]; lo=max(lo,inc)
    return dict(name=name,i=i,N=0,k=0,sigma=sg,level=lv,cls=cls,tau=tau,lam=lam,found=lo,inc=inc,ub=min(ub,top),ub_bnb=ub,opt=top,boxes=b[2],sec=b[3])
EPS=1e-4
def init():
    global PTS,REF
    from e8_memory import refs
    PTS,REF=found(),refs()
def summary(rows):
    for n in sorted({r['name'] for r in rows}):
        for cls in ('S','TS'):
            X=[r for r in rows if r['name']==n and r['cls']==cls]
            if X: print(f"{n:14s} {cls:2s} {len(X):3d} cấu hình | khép tới 2e-4: {sum(r['ub']-r['found']<=2e-4 for r in X)} | cận trên - tìm được: trung bình {np.mean([r['ub']-r['found'] for r in X]):.5f}, lớn nhất {max(r['ub']-r['found'] for r in X):.5f} | OPT_H - tìm được {np.mean([r['opt']-r['found'] for r in X]):.5f} | hộp tb {np.mean([r['boxes'] for r in X]):.0f}, giây tb {np.mean([r['sec'] for r in X]):.0f}")
if __name__=='__main__':
    import multiprocessing
    ap=argparse.ArgumentParser(); ap.add_argument('names',nargs='*'); ap.add_argument('--jobs',type=int,default=7); ap.add_argument('--limit',type=float,default=300); ap.add_argument('--first',type=int,default=99,help='chỉ mấy MDP đầu của mỗi bộ'); ap.add_argument('--cls',nargs='*',default=['TS','S']); ap.add_argument('--summary',action='store_true'); ap.add_argument('--out',default=gen.output('KB37','r_bound.jsonl')); a=ap.parse_args()
    k=lambda r: (r['name'],r['i'],r['sigma'],r['level'],r['cls'])
    if not a.summary:
        from e6_bench import load
        T=[(n,i,sg,lv,c,a.limit) for n in a.names or sorted(gen.SUITE) for i in range(min(a.first,len(load(n)['P']))) for sg in (.1,) for lv in (.5,) for c in a.cls]; old={k(r):r for r in read(a.out)}
        with multiprocessing.Pool(a.jobs,init) as p:
            for r in p.imap_unordered(run,T,chunksize=1):
                old[k(r)]=r; print({x:(round(y,5) if isinstance(y,float) else y) for x,y in r.items()},flush=True)
                with open(a.out+'.moi','w') as f: f.writelines(json.dumps(x,default=float)+'\n' for x in old.values())
                os.replace(a.out+'.moi',a.out)
    summary(read(a.out))
