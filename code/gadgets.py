import numpy as np, itertools
from rc import *
# ---------- Lower-bound family (exactly linear trade-off) ----------
def lb_instance(n,sg,q):
    S,A,rows,r,u=gen.lb_instance(n,sg,q);return Model(S,A,rows),r,u
LB0=gen.LB0
def lb_pi(n,x):
    pi=np.full((2*n+6,2),.5);pi[6+n:,1]=x;pi[6+n:,0]=1-x;return pi
def lb_coef(sg):
    Dr=(1+sg)/(1-sg)+sg/2+sg*(1-sg)/2+(1-sg)**2/6-sg*(1-sg)/3
    Du=3*(1+sg)/(1-sg)+1+sg/(4*(1-sg))+sg-sg**2/(1-sg)-(1-3*sg)*(1+sg)/(2*(1-sg))
    return Dr,Du
def lb_gr(xb,sg): return (1-sg)**2/6*(.25+.75*xb)/lb_coef(sg)[0]
def lb_gu(xb,qx,sg): return (1+sg/4+(1-sg)*(1-qx)/16+(1-sg)**2*(1-xb)/8)/lb_coef(sg)[1]
# ---------- Hardness gadget (cubic graph G -> RCAMDP) ----------
def hard_instance(nbr,sg):
    S,A,rows,r,u=gen.hard_instance(nbr,sg);return Model(S,A,rows),r,u
def hard_pi(x):
    pi=np.full((len(x)+3,2),.5);pi[3:,1]=x;pi[3:,0]=1-np.asarray(x);return pi
def hard_const(sg): return (1-sg)/(2-sg),(1-sg)**2/(2-sg)
def hard_gr(xb,sg): return hard_const(sg)[1]*(.75+xb/4)
def Phi(xb,sg):
    d0,ds=hard_const(sg);return d0+ds*(.5-xb/4)-ds*sg*(xb/4-xb**2/8)
def e_of(nbr,x): return sum(x[i]*x[j] for i in range(len(nbr)) for j in nbr[i])/2
GR=gen.GR
def alpha(nbr):
    n=len(nbr);return max(bin(b).count('1') for b in range(1<<n) if all(not(b>>i&1 and b>>j&1) for i in range(n) for j in nbr[i]))
