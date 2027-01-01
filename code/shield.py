"""Lá chắn nợ đã bù bias (Định lý 29): mọi quãng T bước đạt ngưỡng theo kỳ vọng, bắt đầu sau lịch sử nào cũng được.

h <= 0 là hàm lớn nhất thỏa h(s) <= max_a [u(s,a) - tau1 + f_{sa}(h)], f_{sa}(h) = min_q q.h trên tập bất định.
ell(s,a) = h(s) - (u(s,a) - tau1 + f_{sa}(h)).  Nợ Z' = max(0, Z + ell - theta (h(s') - f)), theta trong [0,1] chọn trước khi thấy s' để Z' <= B.
Chỉ được chơi hành động có Z + ell <= B. Khi đó tổng kỳ vọng của tau1 - u trong mọi quãng <= B + sp(h)."""
from memory import *
Q=C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'libshield.so')); ci=C.c_int
Q.frob.argtypes=[ci,ci,I,I,D,d,D,D]
Q.sopt.argtypes=[ci,ci,I,I,D,d,D,D,D,D,ci,d,D,I,ci,d,D]; Q.sfin.argtypes=[ci,ci,I,I,D,d,D,D,D,D,ci,d,D,I,ci]
Q.sval.argtypes=[ci,ci,I,I,D,d,D,D,D,D,ci,d,D,I,ci,d,D]; Q.block.argtypes=[ci,ci,I,I,D,d,D,C.c_long,D]
def potential(M,U,tau1,sg,cap=1e4,maxit=200000):
    """(h, f) với h <= 0 lớn nhất; None nếu tau1 vượt gain lớn nhất của u"""
    h=np.zeros(M.S); f=np.zeros(M.S*M.A)
    for _ in range(maxit):
        Q.frob(M.S,M.A,M.ptr,M.idx,M.p,sg,h,f); g=np.minimum(0.,(U-tau1+f.reshape(U.shape)).max(1))
        if g.min()<-cap: return None
        if abs(g-h).max()<1e-13: return g,f
        h=g
    return None
class Shield:
    def __init__(s,M,R,U,tau1,sg,B,K=201,h=None,f=None):
        # f: có thể đưa vào một cận dưới của f_{sa}(h) trên mô hình thật (tính từ mẫu); Định lý 29 vẫn đúng
        s.M,s.R,s.U,s.tau1,s.sg,s.B,s.K=M,R,U,tau1,sg,B,K; s.h,_=potential(M,U,tau1,sg) if h is None else h; s.f=np.zeros(M.S*M.A)
        if f is None: Q.frob(M.S,M.A,M.ptr,M.idx,M.p,sg,s.h,s.f)
        else: s.f=flat(f).copy()
        s.ell=np.ascontiguousarray(s.h[:,None]-(U-tau1+s.f.reshape(U.shape))).ravel(); s.dz=B/(K-1); s.pol=np.zeros(K*M.S,np.int32)
    def head(s,c,M=None): M=M or s.M; return M.S,M.A,M.ptr,M.idx,M.p,s.sg,flat(c),s.h,s.f,s.ell,s.K,s.dz
    def solve(s,n=3000,tol=1e-5,W=None):
        s.W=np.zeros(s.K*s.M.S) if W is None else W.copy(); r=np.zeros(2); s.it=Q.sopt(*s.head(s.R),s.W,s.pol,n,tol,r); s.lo,s.hi=r; return s
    def window(s,T,M=None): W=np.zeros(s.K*s.M.S); Q.sfin(*s.head(s.U,M),W,s.pol,int(T)); return float(W.min())/T
    def value(s,c,M=None,n=20000,tol=1e-6): W=np.zeros(s.K*s.M.S); r=np.zeros(2); Q.sval(*s.head(c,M),W,s.pol,n,tol,r); return tuple(r)
def ceiling(M,R,U,tau,sg,T,lam=None,rounds=12):
    """Cận trên của J_r cho MỌI chính sách giữ mọi quãng T bước: chia thời gian thành khối T bước, mỗi khối có hệ số lam tùy trạng thái đầu khối"""
    W=np.zeros(M.S); best=np.inf; lam=np.r_[0,np.geomspace(1e-3,300,28)] if lam is None else lam
    for _ in range(rounds):
        V=[]
        for l in lam: h=W.copy(); Q.block(M.S,M.A,M.ptr,M.idx,M.p,sg,flat(R+l*(U-tau)),int(T),h); V.append(h)
        N=np.min(V,0); best=min(best,float((N-W).max())/T); W=N-N.max()
    return best
def f_lower(E2,n2,h,b,sg,delta):
    """cận dưới của f_{sa}(h) cùng đúng cho mọi cặp với xác suất >= 1-delta (Bernstein thực nghiệm [30]); h và mức cắt b chọn từ nửa mẫu kia"""
    l=np.log(2*E2.S*E2.A/delta); lo=h.min(); out=np.zeros(E2.S*E2.A)
    for k,(i,p) in enumerate(E2.rows):
        x=np.minimum(h[np.asarray(i)],b[k]); p=np.asarray(p); m=x@p; v=((x-m)**2@p)*n2/(n2-1); w=b[k]-lo
        out[k]=max(lo,m-np.sqrt(2*v*l/n2)-7*w*l/(3*(n2-1))-sg*w)
    return out
def cuts(E1,h,sg):
    """mức cắt tối ưu của dạng đối ngẫu trên nửa mẫu thứ nhất"""
    b=np.zeros(E1.S*E1.A)
    for k,(i,p) in enumerate(E1.rows): i=np.asarray(i); o=np.argsort(-h[i]); b[k]=h[i][o][min(np.searchsorted(np.cumsum(np.asarray(p)[o]),sg),len(o)-1)]
    return b
