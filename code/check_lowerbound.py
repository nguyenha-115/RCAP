from gadgets import *
rng=np.random.default_rng(1);er=eu=0;Hm=0
for sg in [1/16,.05,.02,.005]:
    for n in [2,6,20]:
        for t in range(16):
            th=gen.lb_theta(n,rng);q=gen.lb_q(th,rng.uniform(0,.5))
            x=rng.uniform(size=n) if t%3==0 else (np.full(n,float(t%2)) if t<4 else rng.integers(0,2,n).astype(float))
            M,r,u=lb_instance(n,sg,q);pi=lb_pi(n,x);gr,hr=M.ev(r,pi,sg);gu,hu=M.ev(u,pi,sg)
            er=max(er,abs(gr-lb_gr(x.mean(),sg)));eu=max(eu,abs(gu-lb_gu(x.mean(),q@x,sg)));Hm=max(Hm,span(hr)*sg,span(hu)*sg)
print('LB gadget: max err g_r %.1e g_u %.1e ; max sigma*sp(h)=%.3f'%(er,eu,Hm))
for sg in [1/16,1e-6]:
    Dr,Du=lb_coef(sg);cr=(1-sg)**2/8/Dr;al=(1-sg)**2/8/Du;be=(1-sg)/16/Du
    print('sigma',sg,'c_r %.4f alpha %.5f beta %.5f'%(cr,al,be),' required eps/eps\' factor (1+(al+be)/c_r)/beta/0.25 = %.1f'%((1+(al+be)/cr)/be/.25))
