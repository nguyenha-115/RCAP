"""E9: thừa số S, đo đúng theo tiêu chí của Định lý 6, trên họ bài toán khó của định lý đó.

  python3 e9_lower.py memoryless     # chính sách không nhớ: N* theo số lá n, sigma, độ lệch; ghi ../output/KB22/r_memoryless.json
  python3 e9_lower.py memory         # RCAP-M trên cùng họ bài toán; ghi ../output/KB22/r_memory.jsonl

Người học ở phần 'memoryless' được lợi thế tối đa: biết cả họ bài toán, biết các cặp lá, chỉ không biết dấu ẩn. Mỗi cặp nó chọn lá ít xuất hiện hơn
trong 2N mẫu lấy từ m, rồi dùng hết phần dung sai epsilon của phần thưởng. Vẫn thất bại thì mọi thuật toán không nhớ đều cần ít nhất cỡ đó.
"""
import sys,json,os,argparse
from gadgets import *
from memory import *
def success(n,sg,e1,N,reps,rng):
    """tỷ lệ lần học đạt cả hai yêu cầu J_r >= OPT-eps, J_u >= tau-eps, với eps = e1/420"""
    eps=e1/420; Dr,Du=lb_coef(sg); cr=(1-sg)**2/8/Dr; al=(1-sg)**2/8/Du; be=(1-sg)/16/Du; h=n//2; ok=0; p=np.r_[np.full(h,(1+e1)/n),np.full(h,(1-e1)/n)]*sg
    for _ in range(reps):
        c=rng.multinomial(2*N,np.r_[p,1-sg])[:-1]; hi,lo=c[:h],c[h:]                  # hi: lá có q lớn của mỗi cặp
        Z=(np.sum(hi<lo)-np.sum(lo<hi)+rng.binomial(t:=int(np.sum(hi==lo)),.5)*2-t)/n  # mỗi cặp chọn lá ít xuất hiện hơn, hòa thì tung đồng xu
        s=min(1.,2*eps/cr); xb=.5*(1-s); ok+=(al+be)*(xb-.5)+be*e1*((1-s)*Z+.5)<=eps
    return ok/reps
def nstar(n,sg,e1,reps=400,seed=0):
    """N nhỏ nhất để xác suất thành công đạt 3/4: chia đôi trên thang log rồi nội suy"""
    rng=np.random.default_rng([n,int(1/sg),int(1000*e1),seed]); lo,hi=np.log(.01*n/(sg*e1**2)),np.log(100*n/(sg*e1**2))
    for _ in range(14):
        m=(lo+hi)/2; lo,hi=(lo,m) if success(n,sg,e1,int(np.exp(m)),reps,rng)>=.75 else (m,hi)
    return float(np.exp((lo+hi)/2))
def slope(x,y): return float(np.polyfit(np.log(x),np.log(y),1)[0])
if __name__=='__main__' and sys.argv[1]=='memoryless':
    ns=[8,32,128,512,2048]; sgs=[1/16,1/32,1/64,1/128]; es=[.5,.35,.25,.18,.125]; out={}
    out['n']=[(n,nstar(n,1/16,.5)) for n in ns]; print('N* theo n:',[(n,round(v)) for n,v in out['n']],'độ dốc',round(slope(*zip(*out['n'])),3),'; từ n = 128:',round(slope(*zip(*out['n'][2:])),3),flush=True)
    out['sigma']=[(s,nstar(128,s,.5)) for s in sgs]; print('N* theo sigma:',[(round(s,4),round(v)) for s,v in out['sigma']],'độ dốc',round(slope(*zip(*out['sigma'])),3),flush=True)
    out['eps']=[(e,nstar(128,1/16,e)) for e in es]; print('N* theo độ lệch:',[(e,round(v)) for e,v in out['eps']],'độ dốc',round(slope(*zip(*out['eps'])),3),flush=True)
    json.dump(out,open(gen.output('KB22','r_memoryless.json'),'w'))

def one(n,sg,e1,N,sd,V=300.):
    """RCAP-M học từ N mẫu mỗi cặp. Ở lá, hai hành động chuyển tất định nên chính sách học được xử lý mọi lá như nhau; khi đó hệ thật gộp được
    các y_j và các l_j lại, còn 8 trạng thái (đúng bằng bài n = 1), và chấm được chính xác với n lớn tùy ý."""
    rng=np.random.default_rng([n,N,sd,int(1/sg)]); th=gen.lb_theta(n,rng); q=gen.lb_q(th,e1); M,R,U=lb_instance(n,sg,q); tau=lb_gu(.5,q@(th<0),sg)
    E=M.sample(N,rng); c=Debt(E,R,U,tau,sg,V,safe=fallback(E,U,tau,sg)[0]); leaf=c.act[:,LB0+n:]; assert (leaf==leaf[:,:1]).all()
    m,r1,u1=lb_instance(1,sg,np.ones(1)); keep=np.r_[np.arange(LB0),LB0,LB0+n]; c.nx=c.nx[:,keep]; c.act=np.ascontiguousarray(c.act[:,keep]); r,u=worst(m,r1,c),worst(m,u1,c)
    return dict(n=n,sigma=sg,eps1=e1,N=N,k=sd,tau=tau,ots=lb_gr(.5,sg),opt=optimum(m,r1,u1,tau,sg)[0],gr=r[0],gu=u[0])
if __name__=='__main__' and sys.argv[1]=='memory':
    ap=argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('--reps',type=int,default=10); ap.add_argument('--n',type=int,nargs='*',default=[8,32,128,512,2048]); ap.add_argument('--N',type=int,nargs='*',default=[1,3,10,30,100,300,1000]); ap.add_argument('--out',default=gen.output('KB22','r_memory.jsonl'))
    a=ap.parse_args(); os.makedirs(os.path.dirname(os.path.abspath(a.out)),exist_ok=True); out=open(a.out,'w'); sg,e1,reps=1/16,.5,a.reps
    for n in a.n:
        for N in a.N:
            X=[one(n,sg,e1,N,sd) for sd in range(reps)]; ok=np.mean([x['gr']>=x['ots']-e1/420 and x['gu']>=x['tau']-e1/420 for x in X])
            print(f"n={n} N={N}: đạt cả hai yêu cầu {100*ok:.0f}% | J_r nhỏ nhất {min(x['gr'] for x in X):.4f} (OPT_TS {X[0]['ots']:.4f}, OPT_H {X[0]['opt']:.4f}) | min J_u-tau {min(x['gu']-x['tau'] for x in X):+.1e}",flush=True)
            for x in X: out.write(json.dumps(x)+'\n')
            out.flush()
