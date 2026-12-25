# E3b: isolate the learning problem: budget mean(x)=1/2 fixed, learner picks the n/2 leaves with smallest estimated q.
import numpy as np,json,os,sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data'))
import generate as gen   # data/generate.py
eps=.5;out=[]
for sg in [1/16,1/50]:
    for n in [8,32,128,512]:
        for r in np.geomspace(.05,60,16):
            N=int(round(r*n/sg));v=[]
            for sd in range(200):
                rng=np.random.default_rng([n,sd,int(1/sg),N]);th=gen.lb_theta(n,rng);q=gen.lb_q(th,eps)
                c=gen.leaf_counts(q,sg,N,rng);o=np.lexsort((rng.random(n),c));x=np.zeros(n);x[o[:n//2]]=1
                v.append(1+2*np.mean(th*x))          # 0 = optimal, 1 = blind choice
            out.append(dict(sg=sg,n=n,N=N,r=N*sg/n,m=float(np.mean(v)),s=float(np.std(v)/np.sqrt(200))))
json.dump(out,open('../data/r_sepb.json','w'))
for n in [8,512]: print(n,[(round(o['r'],2),round(o['m'],3)) for o in out if o['n']==n and o['sg']==1/16])
import gadgets as g
f=[]
for s in np.linspace(1e-6,1/16,400):
    Dr,Du=g.lb_coef(s);cr=(1-s)**2/8/Dr;al=(1-s)**2/8/Du;be=(1-s)/16/Du;f.append((1+(al+be)/cr)/be/.25)
print('max factor',max(f))
