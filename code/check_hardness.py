from gadgets import *
rng=np.random.default_rng(1)
for name,nb in GR.items():
    n=len(nb);al=alpha(nb);er=0;R=0
    for sg in [1/8,1/16,1/64]:
        M,r,u=hard_instance(nb,sg);ds=hard_const(sg)[1]
        for _ in range(60):
            x=rng.uniform(size=n) if rng.random()<.5 else rng.integers(0,2,n).astype(float)
            gr,_h=M.ev(r,hard_pi(x),sg);gu,_h=M.ev(u,hard_pi(x),sg)
            er=max(er,abs(gr-hard_gr(x.mean(),sg)))
            R=max(R,abs(gu-(Phi(x.mean(),sg)-ds*sg*e_of(nb,x)/(6*n)))/(ds*sg**2))
    print(f'{name:9s} n={n} alpha={al} err g_r {er:.1e}  |remainder|/(d_s sigma^2) max = {R:.3f} (claim <=2)')
