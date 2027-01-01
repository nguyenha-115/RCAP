"""Chứng chỉ tính từ mẫu bằng hàm thế (Định lý 18, 20 và 21 của báo cáo).

Chia N mẫu của mỗi cặp thành hai nửa độc lập. Nửa đầu chọn mọi thứ: chính sách, hàm thế h, mức cắt b, hệ số cược. Nửa sau chỉ dùng để kiểm tra bất đẳng thức
một bước  c(s,a) + f(h; P_sa) >= h(s) + g,  với f(h; p) = max_b { E_p min(h,b) - sigma (b - min h) } là kỳ vọng xấu nhất trong hình cầu TV.
Cận dưới của gain là phần dư nhỏ nhất. Phần dư THẬT nhỏ nhất nằm ở một trạng thái cố định (định bởi nửa đầu), nên chỉ cần cận ở đúng trạng thái đó đúng:
mỗi phép kiểm tra dùng nguyên delta, không phải chia cho số trạng thái."""
from memory import *
L.bvi.argtypes=[C.c_int,C.c_int,I,I,D,D,d,d,d,d,D,I,d,C.c_int]; L.bvi.restype=d
L.beval.argtypes=[C.c_int,C.c_int,I,I,D,D,D,d,d,d,D,d,C.c_int]; L.beval.restype=d
L.etest.argtypes=[C.c_int,C.c_int,I,I,D,I,I,D,D,d,D,d,d,D]
L.mhalf.argtypes=[C.c_int,I,I,D,d,C.c_int,D,i64,I,D,d,d,D,D,D,D,D]
L.mtest.argtypes=[C.c_int,I,I,D,d,C.c_int,D,i64,I,D,d,d,D,D,D]
L.mupper.argtypes=[C.c_int,C.c_int,I,I,D,I,I,D,d,D,d,d,D]

def pessimistic(E1,c,sigma,Lg,N2,sign=-1.,only=None,h=None,tol=1e-9,maxit=20000):
    """lặp giá trị trên nửa đầu, trừ (sign=-1) hoặc cộng (sign=+1) trước độ rộng khoảng tin cậy sẽ gặp ở nửa sau. Trả về (phần dư tốt nhất, h, hành động). only: chỉ cho phép một chính sách tất định."""
    c=np.array(c,float); S,A=E1.S,E1.A
    if only is not None: m=np.ones((S,A),bool); m[np.arange(S),only]=False; c[m]=-1e9
    h=np.zeros(S) if h is None else h.copy(); a=np.zeros(S,np.int32); g=L.bvi(S,A,E1.ptr,E1.idx,E1.p,flat(c),sigma,Lg,float(N2),sign,h,a,tol,maxit); return g,h-h.min(),a

def expect(E1,sigma,rows,h,nx,Lg,N2):
    """trên nửa đầu: (f ước lượng, độ rộng sẽ gặp ở nửa sau, mức cắt, hệ số cược, min H) cho từng phép thử; H_i nội suy từ h (K mức x S) tại nx[i]"""
    n=len(rows); o=[np.zeros(n) for _ in range(5)]; L.mhalf(E1.S,E1.ptr,E1.idx,E1.p,sigma,len(h),flat(h),n,rows,nx,Lg,float(N2),*o); return o
def tests(E1,E2,N2,sigma,rows,h,nx,Lg,mult=1.):
    """cận dưới của f(H_i; P_row) cho từng phép thử i, đúng với xác suất >= 1 - exp(-Lg) mỗi phép"""
    h=np.atleast_2d(h); h=np.vstack([h,h]) if len(h)==1 else h; n=len(rows); rows=np.asarray(rows,np.int32); nx=np.ascontiguousarray(np.broadcast_to(nx,(n,)),float)
    f,w,cut,bet,mn=expect(E1,sigma,rows,h,nx,Lg*mult,N2); out=np.zeros(n); L.mtest(E2.S,E2.ptr,E2.idx,E2.p,sigma,len(h),flat(h),n,rows,nx,Lg,float(N2),cut,bet,out); return out

def safe_policy(E1,E2,N2,U,sigma,delta=.1,only=None):
    """(cận dưới của g_u thật, đúng với xác suất >= 1 - delta; chính sách tất định đạt cận đó, chọn từ nửa đầu)"""
    S,A=E1.S,E1.A; Lg=np.log(1/delta); n=np.arange(S); g,h,a=pessimistic(E1,U,sigma,2*Lg,N2,only=only); return float((U[n,a]+tests(E1,E2,N2,sigma,n*A+a,h,0.,Lg)-h).min()),a
def policy_bound(E1,E2,N2,c,pi,sigma,delta=.1):
    """cận dưới của gain bền vững thật g_c của một chính sách dừng ngẫu nhiên pi chọn từ nửa đầu, đúng với xác suất >= 1 - delta"""
    S,A=E1.S,E1.A; Lg=np.log(1/delta); h=np.zeros(S); out=np.zeros(S); pi=np.ascontiguousarray(pi,float); L.beval(S,A,E1.ptr,E1.idx,E1.p,flat(c),pi.ravel(),sigma,2*Lg,float(N2),h,1e-9,20000); h-=h.min()
    L.etest(S,A,E1.ptr,E1.idx,E1.p,E2.ptr,E2.idx,E2.p,pi.ravel(),sigma,h,Lg,float(N2),out); return float(((pi*c).sum(1)+out-h).min())
def upper_bound(E1,E2,N2,R,U,tau,sigma,delta=.1,n=24):
    """cận trên của OPT_H(tau), đúng với xác suất >= 1 - delta: chọn lam và hàm thế từ nửa đầu, rồi max trên mọi (s,a) của phần dư, tính bằng cận trên của f trên nửa sau"""
    S,A=E1.S,E1.A; Lg=np.log(1/delta); X=np.linspace(0,.95,n); h=None
    for _ in range(3):
        v=[]
        for x in X: g,h,_a=pessimistic(E1,(1-x)*R+x*U,sigma,2*Lg,N2,1.,h=h,tol=1e-7); v.append((g-x*tau)/(1-x))
        j=int(np.argmin(v)); x=X[j]; X=np.linspace(X[max(j-1,0)],X[min(j+1,len(X)-1)],9)
    c=(1-x)*R+x*U; _g,h,_a=pessimistic(E1,c,sigma,2*Lg,N2,1.,h=h); out=np.zeros(S*A); L.mupper(S,S*A,E1.ptr,E1.idx,E1.p,E2.ptr,E2.idx,E2.p,sigma,h,Lg,float(N2),out)
    return float(((c+out.reshape(S,A)-h[:,None]).max()-x*tau)/(1-x))
def lower_bound(E1,E2,N2,c,ctl,sigma,delta=.1,rounds=6):
    """cận dưới của giá trị dài hạn xấu nhất J_c của bộ điều khiển có nhớ ctl (lập từ nửa đầu), đúng với xác suất >= 1 - delta"""
    S,A=E1.S,E1.A; K=len(ctl.act); Lg=np.log(1/delta); rows=(np.arange(S)*A+ctl.act).ravel().astype(np.int32); nx=flat(ctl.nx); ex=np.zeros(S*K); best=(-np.inf,None)
    for _ in range(rounds):
        _lo,_hi,h=worst(E1,c,ctl,sigma,extra=ex,bias=True); f,w,*_=expect(E1,sigma,rows,h,nx,2*Lg,N2); g=float((flat(c)[rows]+f-w-h.ravel()).min())
        if g>best[0]+1e-7: best=(g,h)
        elif best[1] is not None and g<best[0]+1e-6: break
        ex=-w
    h=best[1]; return float((flat(c)[rows]+tests(E1,E2,N2,sigma,rows,h,nx,Lg,2.)-h.ravel()).min())
