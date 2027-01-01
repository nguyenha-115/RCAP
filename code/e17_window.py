"""E17: giữ ràng buộc trên MỌI quãng dài T bước, không chỉ về lâu dài; và điều kiện không thể của Định lý 29(e).

  python3 e17_window.py known   --jobs 6     # biết đúng P; ghi ../output/KB32/r_window.jsonl
  python3 e17_window.py learned --jobs 6     # chọn (V, x) trên mô hình học từ mẫu của KB7, chấm trên P; ghi ../output/KB32/r_window_learned.jsonl
  python3 e17_window.py known   --summary

Chạy RCAP-M (lớp Net) với ngưỡng tau + x. Với mỗi T và V, tìm khoản siết x nhỏ nhất sao cho trung bình u xấu nhất của T bước liên tiếp, tính CHÍNH XÁC bằng quy hoạch động
và lấy min trên mọi trạng thái và mọi mức nợ có thể đang đứng, không dưới tau. Vì min lấy trên mọi (trạng thái, mức nợ), bảo đảm đúng cho quãng bắt đầu ở bất kỳ lúc nào, sau bất kỳ
lịch sử nào. Rồi chọn V cho J_r lớn nhất."""
import argparse,os,time
from memory import *
from e6_bench import load,problem,read,key,pending,execute,gen
from e8_memory import best
TS=(100,300,1000,3000,10000); VS={100:(1.,3.,10.,30.),300:(1.,3.,10.,30.),1000:(3.,10.,30.,100.),3000:(10.,30.,100.),10000:(30.,100.,300.)}

def shortest(M,U,tau,sg,cap=100000):
    """T nhỏ nhất mà có chính sách giữ được trung bình T bước từ mọi trạng thái: quy hoạch động max-min; T nhỏ hơn thì không chính sách nào làm được"""
    S,A=M.S,M.A; h=np.zeros(S); f=np.zeros(S*A); u=flat(U); x=d(); one=np.full(S*A,1.)
    for T in range(1,cap+1):
        L.reval(S,A,M.ptr,M.idx,M.p,np.zeros(S*A),one,sg,h.copy(),f,-1.,1,C.byref(x)); h=(u+f).reshape(S,A).max(1)
        if h.min()>=T*tau-1e-12: return T
    return cap
def window(M,U,c,T,start=None):
    """tổng u xấu nhất của T bước liên tiếp chia T, min trên mọi trạng thái và mọi mức nợ (bỏ nửa trên của vùng đệm, nơi nợ bị cắt)"""
    h=np.zeros(M.S*len(c.act)); L.mfinite(M.S,M.A,M.ptr,M.idx,M.p,flat(U),c.sigma,len(c.act),c.act.ravel(),flat(c.nx),int(T),h); h=h.reshape(len(c.act),M.S); return float(h[c.y<=(c.B+c.y[-1])/2].min())/T
def tune(M,R,U,tau,sg,T,V,safe,room):
    """khoản siết x nhỏ nhất (tới 1e-5) để mọi quãng T bước đạt tau; None nếu không được. room: khoản dư của chính sách dự phòng"""
    x=0.
    for it in range(8):
        if x>=room-1e-6: return None
        c=Net(M,R,U,tau+x,sg,V,safe=safe,buf=60); w=window(M,U,c,T); e=tau-w
        if e<=1e-9 and (x==0 or e>-1e-5): return x,c,w
        x=max(0.,x+e+(2e-6 if e>0 else 0.))
    return (x,c,w) if e<=1e-9 else None
def known(task):
    name,i,T,sg,lv=task; t=time.time(); P,R,U,tau=problem(name,i,sg,lv); M=dense(P); a=solve(M,U,sg)[2]; room=M.ev(U,np.eye(M.A)[a],sg)[0]-tau; need=shortest(M,U,tau,sg); out=dict(name=name,i=i,N=0,k=0,c=T,sigma=sg,level=lv,tau=tau,T=T,need=need,room=room,safe=M.ev(R,np.eye(M.A)[a],sg)[0],V={})
    if need<=T:
        for V in VS[T]:
            q=tune(M,R,U,tau,sg,T,V,a,room)
            if q: out['V'][str(int(V))]=dict(x=q[0],w=q[2],gr=worst(M,R,q[1])[0])
    return dict(out,sec=time.time()-t)
def learned(task):
    name,i,N,k,T,sg,lv=task; t=time.time(); P,R,U,tau=problem(name,i,sg,lv); M=dense(P); E=dense(load(name)[f'Phat_N{N}'][i,k]); a=fallback(E,U,tau,sg)[0]; room=E.ev(U,np.eye(E.A)[a],sg)[0]-tau; bst=None
    for V in VS[T]:
        q=tune(E,R,U,tau,sg,T,V,a,room)
        if q and (bst is None or (g:=worst(E,R,q[1])[0])>bst[0]): bst=(worst(E,R,q[1])[0],V,*q)
    out=dict(name=name,i=i,N=N,k=k,c=T,sigma=sg,level=lv,tau=tau,T=T,ok=bst is not None)
    if bst: c=bst[3]; out.update(V=bst[1],x=bst[2],gr=worst(M,R,c)[0],w=window(M,U,c,T))
    return dict(out,sec=time.time()-t)
def summary(mode,rows):
    top=best(); names=sorted({r['name'] for r in rows}); print('J_r / OPT_H khi giữ ràng buộc trên mọi quãng T bước')
    for n in names:
        X=[r for r in rows if r['name']==n]; o=top[n,X[0]['i'],X[0]['sigma'],X[0]['level']]; line=f"{n:14s}"
        if mode=='known':
            line+=f" luôn chơi an toàn {X[0]['safe']/o:.3f}, không thể nếu T < {X[0]['need']} |"
            for T in TS:
                r=[r for r in X if r['T']==T]
                if r and r[0]['V']: v=max(r[0]['V'],key=lambda v:r[0]['V'][v]['gr']); q=r[0]['V'][v]; line+=f" T={T}: {q['gr']/o:.3f} (V={v}, x={q['x']:.4f})"
                elif r: line+=f" T={T}: –"
        else:
            for N in sorted({r['N'] for r in X}):
                for T in TS:
                    Y=[r for r in X if r['T']==T and r['N']==N]
                    if Y: Z=[r for r in Y if r['ok']]; line+=f"\n      N={N:<6d} T={T:<5d} tìm được {len(Z)}/{len(Y)}"+(f", J_r/OPT_H {np.mean([r['gr'] for r in Z])/o:.3f}, quãng xấu nhất hụt nhiều nhất {max(0,max(r['tau']-r['w'] for r in Z)):.4f}" if Z else '')
        print(line)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['known','learned']); ap.add_argument('names',nargs='*'); ap.add_argument('--jobs',type=int,default=max(1,os.cpu_count()-2)); ap.add_argument('--resume',action='store_true'); ap.add_argument('--summary',action='store_true')
    ap.add_argument('--T',type=int,nargs='*'); ap.add_argument('--N',type=int,nargs='*',default=[1000,10000]); ap.add_argument('--out'); a=ap.parse_args(); names=a.names or [n for n in sorted(gen.SUITE) if n!='taxi']; out=a.out or gen.output('KB32','r_window.jsonl' if a.mode=='known' else 'r_window_learned.jsonl')
    if not a.summary:
        if a.mode=='known': T=[(n,0,t,.1,.5) for n in names for t in (a.T or TS)]; kk=lambda t: (t[0],t[1],0,0,t[2],t[3],t[4])
        else: T=[(n,0,N,k,t,.1,.5) for n in names for N in a.N for k in range(5) for t in (a.T or (1000,))]; kk=lambda t: (t[0],t[1],t[2],t[3],t[4],t[5],t[6])
        done=pending(out,a.resume); T=[t for t in T if kk(t) not in done]; T.sort(key=lambda t: -load(t[0])['P'][0].size*(t[2] if a.mode=='known' else t[4])); execute(known if a.mode=='known' else learned,T,out,a.jobs,5)
    summary(a.mode,read(out))
