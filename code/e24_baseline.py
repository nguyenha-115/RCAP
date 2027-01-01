"""E24: RNPG và POC cài lại có yếu hơn mức một chính sách dừng làm được không? Biết đúng P; với g_u mà phương pháp đạt được, tính cận trên có chứng nhận của
g_r trên MỌI chính sách dừng có g_u không thấp hơn (nhánh cận ở e22_bound.py).   python3 e24_baseline.py     # ghi ../output/KB37/r_baseline.jsonl"""
from e22_bound import *
import rnpg,poc,multiprocessing
def one(t):
    n,m=t; P,R,U,tau=problem(n,0,.1,.5); M=dense(P); pb=Prob(P,R,U,.1); safe=m.endswith('safe'); pi=(rnpg.rnpg if m.startswith('rnpg') else poc.poc)(M,R,U,.1,tau,safe); g,_=pb.val(pi); mu=optimum(M,R,U,g[1],.1)[1]
    b=bnb(pb,0.,g[0],1e-4,100,need=g[1]-1e-9,mix=min(mu,1e3)); return dict(name=n,method=m,tau=tau,gr=g[0],gu=g[1],ub=b[0],boxes=b[2],sec=b[3])
if __name__=='__main__':
    with multiprocessing.Pool(4) as p, open(gen.output('KB37','r_baseline.jsonl'),'w') as f:
        for r in p.imap(one,[(n,m) for n in ('crs','streaming','replacement') for m in ('rnpg','rnpg-safe','poc','poc-safe')]): f.write(json.dumps(r,default=float)+'\n'); print(f"{r['name']:12s} {r['method']:10s} g_r {r['gr']:.4f} g_u-tau {r['gu']-r['tau']:+.4f} | cận trên của mọi chính sách dừng có g_u đó {r['ub']:.4f} | {r['boxes']} hộp {r['sec']:.0f} s",flush=True)
