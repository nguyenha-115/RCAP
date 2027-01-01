"""E3b: tách riêng bài toán học: cố định mean(x) = 1/2, chọn n/2 lá có q ước lượng nhỏ nhất.

  python3 e3b.py                                   # KB3: số mẫu cần có theo số lá n, độ lệch 0,5; ghi ../output/KB3/r_sepb.json
  python3 e3b.py --eps 0.5 0.35 0.25 0.18 0.125    # KB12: số mẫu cần có theo độ lệch, n = 128, sigma = 1/16; ghi ../output/KB12/r_eps.json
"""
import numpy as np,json,os,sys,argparse
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data'))
import generate as gen   # data/generate.py
def loss(n,sg,eps,N,reps=200):          # 0 = tối ưu, 1 = chọn mù
    v=[]
    for sd in range(reps):
        rng=np.random.default_rng([n,sd,int(1/sg),N]);th=gen.lb_theta(n,rng);q=gen.lb_q(th,eps)
        c=gen.leaf_counts(q,sg,N,rng);o=np.lexsort((rng.random(n),c));x=np.zeros(n);x[o[:n//2]]=1
        v.append(1+2*np.mean(th*x))
    return float(np.mean(v)),float(np.std(v)/np.sqrt(reps))
def cross(N,m,level=.25):               # N tại đó tổn thất xuống tới level, nội suy trên thang log
    for i in range(len(N)-1):
        if m[i]>level>=m[i+1]: return float(np.exp(np.interp(-level,[-m[i],-m[i+1]],np.log([N[i],N[i+1]]))))
    return float('nan')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--eps',type=float,nargs='*');a=ap.parse_args();out=[]
    if a.eps:
        n,sg=128,1/16
        for e in a.eps:
            Ns=[int(round(r*n/sg*(.5/e)**2)) for r in np.geomspace(.5,20,16)];R=[loss(n,sg,e,N) for N in Ns]
            out.append(dict(n=n,sg=sg,eps=e,N=Ns,m=[r[0] for r in R],s=[r[1] for r in R],Nstar=cross(Ns,[r[0] for r in R])));print(f"độ lệch {e}: N cần có {out[-1]['Nstar']:.0f}",flush=True)
        k=np.polyfit(np.log([1/o['eps'] for o in out]),np.log([o['Nstar'] for o in out]),1)[0];print(f'độ dốc log-log theo 1/độ lệch: {k:.3f} (lý thuyết: 2)')
        json.dump(dict(slope=float(k),rows=out),open(gen.output('KB12','r_eps.json'),'w'));sys.exit()
    eps=.5
    for sg in [1/16,1/50]:
        for n in [8,32,128,512]:
            for r in np.geomspace(.05,60,16):
                N=int(round(r*n/sg));m,s=loss(n,sg,eps,N);out.append(dict(sg=sg,n=n,N=N,r=N*sg/n,m=m,s=s))
    json.dump(out,open(gen.output('KB3','r_sepb.json'),'w'))
    for n in [8,512]: print(n,[(round(o['r'],2),round(o['m'],3)) for o in out if o['n']==n and o['sg']==1/16])
    import gadgets as g
    f=[]
    for s in np.linspace(1e-6,1/16,400):
        Dr,Du=g.lb_coef(s);cr=(1-s)**2/8/Dr;al=(1-s)**2/8/Du;be=(1-s)/16/Du;f.append((1+(al+be)/cr)/be/.25)
    print('max factor',max(f))
