
import numpy as np, rcamdp as old
from rc import *
rng=np.random.default_rng(0)
# (a) C code vs old python; (b) span contraction ratio <= 1-sigma for arbitrary sparse P
m=0;w=0
for t in range(200):
    S=rng.integers(3,9);A=2;P=gen.random_kernel(S,A,rng)
    pi=rng.dirichlet(np.ones(A)*.5,size=S);c=rng.uniform(size=(S,A));sg=rng.uniform(.02,.6)
    g1,h1=dense(P).ev(c,pi,sg);g2,h2,_,_=old.policy_eval(P,c,pi,sg,tol=1e-11);m=max(m,abs(g1-g2))
    assert span(h1)<=1/sg+1e-8
    for _ in range(20):
        x=rng.normal(size=S)*rng.choice([1,10]);y=rng.normal(size=S)*rng.choice([.1,1,10])
        d_=(pi*(old.robust_backup(P,x,sg)[0]-old.robust_backup(P,y,sg)[0])).sum(1)
        w=max(w,span(d_)/((1-sg)*span(x-y)))
print('C vs py',m,' max sp(Lx-Ly)/((1-s)sp(x-y)) =',w)
