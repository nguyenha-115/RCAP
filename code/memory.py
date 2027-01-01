"""RCAP-M: chính sách nhớ đúng một con số, "nợ an toàn" Y.

  Y_0 = y0,  Y_{t+1} = max(0, Y_t + tau - u(s_t,a_t)),  hành động lúc t là hành động bền vững tối ưu của r + (Y_t/V) u.

Định lý 10 của báo cáo: khi biết đúng mô hình, J_u >= tau và J_r >= OPT_H(tau) - (1/2+1/sigma)/V, trong đó
OPT_H(tau) = min_{lam>=0} { g*_{r+lam u} - lam tau } là tối ưu trên MỌI chính sách, kể cả chính sách nhớ cả lịch sử.

Ở đây Y chỉ nhận hữu hạn mức; giá trị rơi giữa hai mức được làm tròn ngẫu nhiên sao cho giữ đúng kỳ vọng. Nhờ vậy (s, mức nợ) là
một hệ hữu hạn trạng thái và trường hợp xấu nhất, trước đối thủ biết cả s lẫn Y, tính được chính xác (hàm worst).
"""
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.linalg import lapack
from rc import *
i64=C.c_long; V0=1000.
L.rvi.argtypes=[C.c_int,C.c_int,I,I,D,D,d,D,I,d,C.c_int]; L.rvi.restype=d
L.mstep.argtypes=[C.c_int,C.c_int,I,I,D,D,d,C.c_int,I,D,D,D,C.c_void_p,C.c_void_p,C.c_void_p]; L.mstep.restype=i64
L.mvisit.argtypes=[C.c_int,C.c_int,I,I,D,d,C.c_int,I,D,D,i64,i64,C.c_ulonglong]; L.mvisit.restype=i64
L.mfinite.argtypes=[C.c_int,C.c_int,I,I,D,D,d,C.c_int,I,D,i64,D]
def flat(x): return np.ascontiguousarray(x,float).ravel()

def solve(M,c,sigma,h=None,tol=1e-10,maxit=200000):
    """(gain, bias, hành động) bền vững tối ưu cho một phần thưởng c"""
    h=np.zeros(M.S) if h is None else h.copy(); a=np.zeros(M.S,np.int32)
    return L.rvi(M.S,M.A,M.ptr,M.idx,M.p,flat(c),sigma,h,a,tol,maxit),h,a

def optimum(M,R,U,tau,sigma,n=40,depth=8):
    """(OPT_H(tau), lam đạt min, biên Slater). Tìm trên x = lam/(1+lam); mọi lam đều cho một cận trên đúng của OPT_H, nên nếu lưới bỏ sót thì chỉ làm cận lỏng đi, không làm nó sai."""
    zeta=solve(M,U,sigma)[0]-tau; h=None
    if zeta<0: return -np.inf,np.inf,zeta
    X=np.linspace(0,.99,n)
    for _ in range(depth):
        v=[]
        for x in X: g,h,_a=solve(M,(1-x)*R+x*U,sigma,h); v.append((g-x*tau)/(1-x))
        j=int(np.argmin(v)); best=v[j],X[j]/(1-X[j]),zeta; X=np.linspace(X[max(j-1,0)],X[min(j+1,len(X)-1)],11)
    return best

class Debt:
    """Bộ điều khiển một bộ đếm, lập trên mô hình M (thường là mô hình học từ mẫu).
    y: các mức nợ; act[k,s]: hành động; nx[k,s]: mức kế tiếp; lam: hệ số tối ưu trên M; start: mức nợ ban đầu ứng với Y = V*lam.
    Từ dưới lên có ba vùng: cách đều `fine` tới quá 2V*lam; thưa dần cho tới khi chính sách tham lam dư ít nhất zeta/2 so với ngưỡng (điều này
    xảy ra trước mức 2V/zeta); trên đó là vùng đệm gồm `buf` mức cách đều, luôn chơi chính sách dự phòng `safe`.
    floor > 0: sàn nợ, không cho nợ xuống dưới mức này (phản ứng nhanh hơn khi ràng buộc bị phá, đổi lại J_r giảm không quá floor*(1-tau)/V).
    Nợ ở mức trên cùng thì bị cắt, làm J_u hụt dưới tau. Nếu chính sách dự phòng dư kap trên mô hình thật thì xác suất chạm mức đó vào cỡ
    exp(-2 kap buf / E|tau-u|): chỉ phụ thuộc số mức, không phụ thuộc các mức cách nhau bao xa."""
    def __init__(s,M,R,U,tau,sigma,V=V0,fine=None,grow=.04,safe=None,buf=200,zeta0=.01,floor=0.):
        s.M,s.tau,s.sigma,s.V=M,tau,sigma,V; s.opt,s.lam,s.zeta=optimum(M,R,U,tau,sigma); n=np.arange(M.S)
        a_u=solve(M,U,sigma)[2] if safe is None else safe
        need,z=(s.zeta/2,s.zeta) if s.zeta>0 else (s.zeta-zeta0/2,zeta0)       # mô hình học nói không đạt nổi ngưỡng: vẫn dùng bộ đếm (Mệnh đề 11 cho phép), coi như biên Slater bằng zeta0
        if s.zeta<=0: s.lam=0.
        fine=max(1.,V/300) if fine is None else fine; a=max(2*V*s.lam,floor)+20*fine; y=[float(floor)]; act=[]; h=None; mar={}
        while True:
            x=(q:=y[-1]/V)/(1+q); _g,h,p=solve(M,(1-x)*R+x*U,sigma,h,1e-9); act.append(p)
            if y[-1]>=a:
                k=p.tobytes()
                if k not in mar: mar[k]=M.ev(U,np.eye(M.A)[p],sigma)[0]-tau
                if mar[k]>=need or y[-1]>=2*V/z: break
            y.append(y[-1]+(fine if y[-1]<a else max(fine,grow*y[-1])))
        y+=list(y[-1]+max(2*y[-1],2000)/buf*np.arange(1,buf+1)); s.y=np.array(y); s.act=np.array(act+[a_u]*buf,np.int32)
        t=np.clip(s.y[:,None]+tau-U[n[None],s.act],s.y[0],s.y[-1]); j=np.clip(np.searchsorted(s.y,t,'right')-1,0,len(y)-2)
        s.nx=j+(t-s.y[j])/(s.y[j+1]-s.y[j]); s.start=int(np.argmin(abs(s.y-V*s.lam)))
    def size(s): return len(np.unique(s.act,axis=0))
    def dense_pi(s,k=-1): return np.eye(s.M.A)[s.act[k]]

class Net(Debt):
    """Bộ điều khiển đúng như Mệnh đề 11(b): hai mốc B và B/2. Nợ chạm B thì chuyển sang chế độ trả nợ (chơi `safe`), chỉ chơi tự do lại khi nợ đã xuống tới B/2.
    Các mức nợ xếp thành hai khối: khối tự do 0..B (mức cuối, y = B, đã thuộc chế độ trả nợ) rồi khối trả nợ B/2..đỉnh (mức đầu, y = B/2, đã thuộc chế độ tự do).
    Nhờ vậy trong mỗi khối hai mức liền nhau vẫn có chỉ số liền nhau, còn chuyển khối là chuyển chế độ.
    B = max{2 omega, 2V, 2V (rho* - g_r của safe)/kap}, với kap là khoản dư của safe; các số này ước lượng trên mô hình M. M_u, U_u: nơi ước lượng khoản dư (mặc định là M).
    Ở mức trên cùng của bảng thì nợ bị cắt, chỉ để chấm điểm bằng máy; khi chạy thật thì nợ cứ tăng và vẫn chơi `safe`."""
    def __init__(s,M,R,U,tau,sigma,V=V0,safe=None,buf=200,fine=1.,grow=.04,cap=None,zeta0=.01,B=None,top=None):
        s.M,s.tau,s.sigma,s.V=M,tau,sigma,V; s.opt,s.lam,s.zeta=optimum(M,R,U,tau,sigma); n=np.arange(M.S); one=np.eye(M.A)
        a_s=solve(M,U,sigma)[2] if safe is None else np.asarray(safe,np.int32); s.kap=M.ev(U,one[a_s],sigma)[0]-tau; k_=max(s.kap,zeta0); s.gs=M.ev(R,one[a_s],sigma)[0]
        if s.zeta<=0: s.lam=0.; s.opt=solve(M,R,sigma)[0]
        cap=1/sigma if cap is None else cap; w=fine; need=2*V*max(1.,(s.opt-s.gs)/k_) if B is None else B; a=2*V*s.lam+20*fine
        y=[0.]                                                                    # cách đều `fine` tới quá 2V lam*, rồi thưa dần nhưng không quá 1/sigma
        while y[-1]<need: w=fine if y[-1]<a else min(cap,max(fine,grow*y[-1])); y.append(y[-1]+w)
        while y[-1]<2*w: y.append(y[-1]+w)
        s.B=y[-1]; F=np.array(y); lo=np.searchsorted(F,s.B/2-1e-9); T=list(F[lo:])
        st=max(w,(s.B if top is None else top)/buf,10.*fine); T+=list(s.B+st*np.arange(1,buf+1)); T=np.array(T); s.nF=len(F); s.y=np.r_[F,T]; act=[]; h=None
        for q in F[:-1]: x=(q/V)/(1+q/V); _g,h,p=solve(M,(1-x)*R+x*U,sigma,h,1e-9); act.append(p)
        act=act+[a_s]+[act[lo]]+[a_s]*(len(T)-1); s.act=np.array(act,np.int32); free=np.r_[np.ones(s.nF-1,bool),False,True,np.zeros(len(T)-1,bool)]
        t=np.maximum(0.,s.y[:,None]+tau-U[n[None],s.act]); inF=np.where(free[:,None],t<s.B,t<=T[0])          # sau bước này ở khối nào
        def at(Y,x): x=np.minimum(x,Y[-1]); j=np.clip(np.searchsorted(Y,x,'right')-1,0,len(Y)-2); return j+(x-Y[j])/(Y[j+1]-Y[j])
        s.nx=np.where(inF,at(F,t),s.nF+at(T,t)); s.order=np.argsort(np.argsort(s.y,kind='stable'),kind='stable'); s.start=int(np.argmin(abs(F-V*s.lam)))

def worst(M,c,ctl,sigma=None,tol=1e-9,maxit=20,steps=200000,extra=None,bias=False):
    """(cận dưới, cận trên) của trung bình dài hạn xấu nhất khi chạy ctl trên mô hình M, trước đối thủ thấy cả (s,Y).
    Lặp chính sách của đối thủ, mỗi vòng giải một hệ tuyến tính thưa. Hai cận lấy từ phần dư của phương trình Bellman nên đúng với mọi h, không phụ thuộc bộ giải.
    Lượt đầu lặp thẳng trên hệ gốc. Nếu một nước đi trung gian của đối thủ làm hệ tách thành nhiều lớp thì cách này mất ổn định; khi đó lặp trên hệ có
    chiết khấu 1 - eps (luôn ổn định) và giảm dần eps.
    extra: phần cộng thêm vào c ở từng (mức nợ, trạng thái); bias = True thì trả thêm hàm thế h (mức nợ x trạng thái) ứng với hai cận."""
    sigma=ctl.sigma if sigma is None else sigma; S,K=M.S,len(ctl.act); n=S*K; act,nx=ctl.act.ravel(),flat(ctl.nx); c=flat(c); k=np.tile(np.arange(S),K)*M.A+act; b=c[k]
    m=int(2*sum(np.diff(M.ptr)[k]+1)); I_=np.zeros(m,np.int32); J_=np.zeros(m,np.int32); X=np.zeros(m); v=np.zeros(n); r=ctl.start*S; best=(-np.inf,np.inf); h=h0=np.zeros(n); ex=0. if extra is None else flat(extra); b=b+ex
    q=getattr(ctl,'order',np.arange(K)); P=(q[:,None]*S+np.arange(S)).ravel(); Q=np.argsort(P); out=lambda g,h: (*g,(h-h.min()).reshape(K,S)) if bias else g     # đánh số lại theo mức nợ tăng dần để ma trận có dải hẹp
    lin=lambda z,eps,r,y: solver(P[I_[:z]],P[J_[:z]],X[:z]*(1-eps),n,None if r is None else P[r])(y[Q])[P]
    for eps in (0.,1e-6,1e-8,1e-10,1e-12):
        old=np.inf
        for it in range(maxit):
            z=L.mstep(S,M.A,M.ptr,M.idx,M.p,c,sigma,K,act,nx,h,v,I_.ctypes.data,J_.ctypes.data,X.ctypes.data); v+=ex; e=v-h; lo,hi=float(e.min()),float(e.max())
            if hi-lo<best[1]-best[0]: best,h0=(lo,hi),h
            if best[1]-best[0]<tol: return out(best,h0)
            if (eps==0 and hi-lo>1e3) or (eps and np.ptp(e-eps*(v-b))<1e-9*(1+1e-6*np.ptp(h))): break       # mất ổn định, hoặc bài chiết khấu đã giải xong
            r=L.mvisit(S,M.A,M.ptr,M.idx,M.p,sigma,K,act,nx,h,r,steps,it+1)     # mốc phải là trạng thái hay được thăm, nếu không hệ gần suy biến
            try: x=lin(z,eps,r,np.stack([b,np.ones(n)],1))
            except RuntimeError: break
            g=x[r,0]/x[r,1]; h=x[:,0]-g*x[:,1]
        if eps==0: h=h0
    # Hai cận còn xa nhau: giá trị dài hạn tùy nơi xuất phát (chính sách dự phòng không an toàn nên nợ có thể trôi lên mãi). Lấy giá trị chiết khấu từ mức nợ ban đầu, trạng thái xấu nhất.
    if best[1]-best[0]<1e-6: return out(best,h0)
    k0=slice(ctl.start*S,(ctl.start+1)*S); h=np.zeros(n); old=9.
    for it in range(2*maxit):
        z=L.mstep(S,M.A,M.ptr,M.idx,M.p,c,sigma,K,act,nx,h,v,I_.ctypes.data,J_.ctypes.data,X.ctypes.data); x=lin(z,1e-9,None,b[:,None])[:,0]; g=float(x[k0].min())*1e-9; h=x-x[k0].min()
        if abs(g-old)<1e-9: break
        old=g
    return out((g-1e-4,g+1e-4),h)
def solver(i,j,x,n,r=None):
    """phân tích I - W + e_r e_r^T rồi trả về hàm giải. Mỗi bước nợ chỉ đổi tối đa một mức nên ma trận có dạng dải; dải quá rộng thì dùng LU thưa"""
    kl,ku=int(max((i-j).max(),0)),int(max((j-i).max(),0)); ld=2*kl+ku+1
    if ld*n<6e7:
        AB=np.bincount((kl+ku+i.astype(np.int64)-j)+ld*j.astype(np.int64),x,ld*n); np.negative(AB,out=AB); AB=AB.reshape(n,ld).T; AB[kl+ku]+=1.      # không tạo bản sao: ma trận của Taxi đã chiếm hơn 300 MB
        if r is not None: AB[kl+ku,r]+=1.
        lu,piv,info=lapack.dgbtrf(np.asfortranarray(AB),kl,ku,overwrite_ab=1)
        if info==0: return lambda rhs: lapack.dgbtrs(lu,kl,ku,np.array(rhs,order='F'),piv)[0]
    B=sp.identity(n,format='csc')-sp.csc_matrix((x,(i,j)),shape=(n,n)); f=splu(B if r is None else B+sp.csc_matrix(([1.],([r],[r])),shape=(n,n))); return f.solve
def finite(M,c,ctl,horizons,sigma=None,start=None):
    """trung bình xấu nhất sau đúng T bước, với mỗi T trong horizons (tăng dần); lấy trạng thái đầu xấu nhất ở mức nợ ban đầu start"""
    sigma=ctl.sigma if sigma is None else sigma; k=ctl.start if start is None else start; h=np.zeros(M.S*len(ctl.act)); t=0; out=[]
    for T in horizons: L.mfinite(M.S,M.A,M.ptr,M.idx,M.p,flat(c),sigma,len(ctl.act),ctl.act.ravel(),flat(ctl.nx),int(T-t),h); t=T; out.append(float(h[k*M.S:(k+1)*M.S].min())/T)
    return out

# ---------- Chứng chỉ an toàn cho một chính sách dừng tất định ----------
def tv_radius(S,A,N,delta=.1): return float(np.sqrt((S*np.log(2)+np.log(S*A/delta))/(2*N)))
def fallback(E,U,tau,sigma,steps=30):
    """Chính sách dự phòng: chính sách chịu được sai lệch mô hình lớn nhất mà vẫn đạt ngưỡng. Trả về (hành động, rho), rho là bán kính TV lớn nhất
    quanh mô hình học E mà ở đó max g_u >= tau (chia đôi, vì max g_u giảm theo bán kính).
    Chứng chỉ theo bán kính TV: nếu rho >= sigma + tv_radius(S,A,N,delta) thì với xác suất >= 1-delta, chính sách này có g_u >= tau trên mô hình thật."""
    lo,hi=0.,1.; g,_h,a=solve(E,U,1e-3,tol=1e-9)
    if g<tau: return solve(E,U,sigma)[2],0.                                  # ngay cả khi gần như không có đối thủ cũng không đạt
    lo=1e-3
    for _ in range(steps):
        m=(lo+hi)/2; g,_h,b=solve(E,U,m,tol=1e-9); lo,hi,a=(m,hi,b) if g>=tau else (lo,m,a)
    return a,lo
def halves(E,N,rng):
    """tách N mẫu của mỗi cặp thành hai nửa độc lập (E chỉ lưu tần suất nên rút không hoàn lại từ bảng đếm)"""
    n1=N//2; A,B=[],[]
    for i,p in E.rows:
        c=np.rint(np.asarray(p)*N).astype(np.int64); a=rng.multivariate_hypergeometric(c,n1); b=c-a
        A.append((np.asarray(i)[a>0],a[a>0]/n1)); B.append((np.asarray(i)[b>0],b[b>0]/(N-n1)))
    return Model(E.S,E.A,A),Model(E.S,E.A,B),n1,N-n1
def split_bound(E1,E2,N2,U,sigma,a,delta=.1):
    """cận dưới của g_u thật cho chính sách a chọn trước, không có thừa số S ở số hạng chính: hàm thử v và mức cắt b lấy từ nửa thứ nhất,
    kỳ vọng ước lượng trên nửa thứ hai (min của Hoeffding và Bernstein thực nghiệm), rồi lấy gain bền vững thô của phần dư."""
    S,A=E1.S,E1.A; pi=np.eye(A)[a]; v=E1.ev(U,pi,sigma)[1]; v=v-v.min(); l,le=np.log(4*S/delta),np.log(8*S/delta); res=np.zeros((S,A))   # delta/4 cho Hoeffding, delta/4 cho Bernstein thực nghiệm [Maurer, Pontil], delta/2 cho bán kính TV
    for s in range(S):
        i,p=E1.rows[s*A+a[s]]; o=np.argsort(-v[i]); cut=np.cumsum(np.asarray(p)[o]); b=v[i][o][min(np.searchsorted(cut,sigma),len(o)-1)]      # mức cắt tối ưu trên nửa thứ nhất
        i,p=E2.rows[s*A+a[s]]; x=np.minimum(v[i],b); m=float(x@p); var=float(((x-m)**2)@p)*N2/(N2-1)
        beta=min(b*np.sqrt(l/(2*N2)),np.sqrt(2*var*le/N2)+7*b*le/(3*(N2-1))); res[s]=U[s,a[s]]+m-sigma*b-beta-v[s]
    eta=np.sqrt((S*np.log(2)+np.log(2*S/delta))/(2*N2)); return max(float(res[np.arange(S),a].min()),E2.ev(res,pi,min(1.,sigma+eta))[0])
