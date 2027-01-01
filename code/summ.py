import json,numpy as np
NS=[30,100,300,1000,3000,10000]
def table(f):
    O=json.load(open('../output/KB2/'+f+'.json'));T={}
    for m in ['relaxed','strict','strict-th','nonrob','rob-unc']:
        T[m]=dict(gap=[],gse=[],viol=[],vse=[],pv=[],ok=[])
        for N in NS:
            per=np.array([[np.nanmean([r[m][q] for r in o['runs'] if r['N']==N]) for q in (0,1)] for o in O]) if len(O)>1 else np.array([r[m][:2] for r in O[0]['runs'] if r['N']==N])
            a=per.mean(0);s=per.std(0,ddof=1)/np.sqrt(len(per))
            allr=[r[m] for o in O for r in o['runs'] if r['N']==N]
            T[m]['gap'].append(a[0]);T[m]['gse'].append(s[0]);T[m]['viol'].append(a[1]);T[m]['vse'].append(s[1]);T[m]['pv'].append(np.mean([v[1]>.005 for v in allr]));T[m]['ok'].append(np.mean([v[2] for v in allr]))
    return O,T
if __name__=='__main__':
    for f in ['r_garnet','r_machine']:
        O,T=table(f);print(f,'n runs per N',len([1 for o in O for r in o['runs'] if r['N']==30]))
        adv=np.array([o['OPT']-o['OPTst'] for o in O]);print(' TS-st mean %.4f med %.4f max %.4f'%(adv.mean(),np.median(adv),adv.max()),'n>0.01',(adv>.01).sum())
        for m in T: print(' ',m,'gap',np.round(T[m]['gap'],3),'viol',np.round(T[m]['viol'],3),'P',np.round(T[m]['pv'],2),'ok',np.round(T[m]['ok'],2))
        print(' max viol strict',max(r['strict'][1] for o in O for r in o['runs']),max(r['strict-th'][1] for o in O for r in o['runs']))
