"""E13: bài nào của bộ chuẩn "dễ" ngay cả khi không nhớ (KB27, Mệnh đề 17(c)).

  python3 e13_easy.py --jobs 6          # 48 MDP x 9 tổ hợp (sigma, mức ngưỡng); ghi ../output/KB27/r_easy.json
  python3 e13_easy.py --summary

Với một thứ tự trạng thái, W là mô hình dời sigma xác suất từ các trạng thái kế tiếp đứng đầu thứ tự sang trạng thái đứng cuối. W nằm trong tập bất
định, nên giá trị của quy hoạch tuyến tính trên W (MDP có ràng buộc thông thường) là cận trên của mọi chính sách, kể cả chính sách có nhớ. Nếu nghiệm pi
của nó có gain bền vững bằng đúng giá trị đó và đạt ngưỡng thì pi tối ưu trong cả ba lớp. Các thứ tự được thử lấy từ bias của vài chính sách tối ưu;
không tìm thấy thứ tự nào không có nghĩa là không có.
"""
import argparse, json, os
from multiprocessing import Pool
from memory import *
from e6_bench import load, problem, gen
from scipy.optimize import linprog

def kernel(P,rank,sg):
    """dời sigma xác suất từ các trạng thái kế tiếp có rank nhỏ sang trạng thái có rank lớn nhất"""
    o=np.argsort(rank,kind='stable'); Q=P[:,:,o]; before=np.cumsum(Q,2)-Q; Q=Q-np.clip(sg-before,0,Q); Q[:,:,-1]+=1-Q.sum(2); W=np.empty_like(P); W[:,:,o]=Q
    return W

def camdp(W,R,U,tau):
    """MDP có ràng buộc trên mô hình W, trung bình dài hạn. W đơn chuỗi vì mọi hàng đặt ít nhất sigma vào trạng thái cuối. Trả về (giá trị, chính sách, tần suất)"""
    S,A=R.shape; Aeq=np.zeros((S+1,S*A)); Aeq[np.repeat(np.arange(S),A),np.arange(S*A)]=1; Aeq[:S]-=W.reshape(S*A,S).T; Aeq[S]=1
    x=linprog(-R.ravel(),A_ub=-U.ravel()[None],b_ub=[-tau],A_eq=Aeq,b_eq=np.r_[np.zeros(S),1.],method='highs')
    if x.status!=0: return None
    m=np.maximum(x.x.reshape(S,A),0); d=m.sum(1); return -x.fun,m/np.where(d>1e-12,d,1)[:,None],d

def one(task):
    name,i,sg,lv=task; P,R,U,tau=problem(name,i,sg,lv); M=dense(P); opt,lam,zeta=optimum(M,R,U,tau,sg); mix=R+min(lam,1e3)*U; I_=np.eye(M.A); play=solve(M,mix,sg)[2]; best=None
    for h in [M.ev(c,I_[solve(M,c2,sg)[2]],sg)[1] for c in (R,U) for c2 in (R,U,mix)]+[solve(M,mix,sg)[1]]:
        q=camdp(kernel(P,-h,sg),R,U,tau)
        if q is None: continue
        v,pi,d=q; pi[d<=1e-12]=I_[play][d<=1e-12]                         # trạng thái không được thăm trên W: chơi tối ưu cho r + lam u
        (gr,hr),(gu,hu)=M.ev(R,pi,sg)[:2],M.ev(U,pi,sg)[:2]; o=np.argsort(-h,kind='stable'); gap=max(v-gr,tau-gu)
        if best is None or gap<best['gap']: best=dict(gap=float(gap),lp=float(v),gr=float(gr),gu=float(gu),up=float(max(0,np.diff(hr[o]).max(),np.diff(hu[o]).max())),mix=int(((pi>1e-9).sum(1)>1).sum()))
    return dict(name=name,i=i,sigma=sg,level=lv,tau=float(tau),opt=float(opt),lam=float(lam),zeta=float(zeta),**best,easy=bool(best['gap']<1e-7))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('names',nargs='*'); ap.add_argument('--jobs',type=int,default=max(1,os.cpu_count()-2)); ap.add_argument('--summary',action='store_true'); ap.add_argument('--out',default=gen.output('KB27','r_easy.json')); a=ap.parse_args()
    if not a.summary:
        T=[(n,i,sg,lv) for n in (a.names or sorted(gen.SUITE)) for i in range(len(load(n)['P'])) for sg in (.02,.05,.1) for lv in (.25,.5,.75)]; T.sort(key=lambda t: -load(t[0])['P'][0].size)
        with Pool(a.jobs) as p: rows=list(p.imap_unordered(one,T))
        json.dump(sorted(rows,key=lambda r:(r['name'],r['i'],r['sigma'],r['level'])),open(a.out,'w'))
    rows=json.load(open(a.out))
    for n in sorted({r['name'] for r in rows}):
        X=[r for r in rows if r['name']==n]; E=[r for r in X if r['easy']]
        print(f"{n:14s} dễ {len(E)}/{len(X)} | lệch trung vị {np.median([r['gap'] for r in X]):.1e}"+(f" | bài dễ: LP so với OPT_H lệch tối đa {max(abs(r['lp']-r['opt']) for r in E):.1e}, bias tăng ngược thứ tự tối đa {max(r['up'] for r in E):.1e}, "+', '.join(f"({r['sigma']};{r['level']:.0%})" for r in E) if E else ''))
