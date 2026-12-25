import json,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import FuncFormatter,LogLocator,NullFormatter,FixedLocator
from summ import table,NS
for f in fm.findSystemFonts(['/usr/share/fonts/opentype/inter']): fm.fontManager.addfont(f)
INK='#191919';SEC='#666666';GRID='#e6e6e6'
plt.rcParams.update({'font.family':'Inter','mathtext.fontset':'stix','font.size':7.6,'axes.titlesize':8.2,'axes.titleweight':'semibold','axes.titlelocation':'left','axes.titlepad':7,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b8b8b8','axes.linewidth':.6,'axes.labelcolor':SEC,'text.color':INK,'xtick.color':SEC,'ytick.color':SEC,
 'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.minor.size':0,'ytick.minor.size':0,'axes.grid':True,'grid.color':GRID,'grid.linewidth':.5,'axes.axisbelow':True,
 'legend.frameon':False,'legend.fontsize':7.2,'lines.linewidth':1.5,'lines.markersize':4,'pdf.fonttype':3,'savefig.pad_inches':.02})
B,O,A,Y,M=['#257de0','#f47230','#00b894','#f2a600','#ee7fac'];OUT='../latex/fig/'
vn=lambda v:('%g'%v).replace('.',',')
def num(v,_=None):
    if v>=100 and abs(np.log10(v)-round(np.log10(v)))<1e-9: return r'$10^{%d}$'%round(np.log10(v))
    if 0<v<.001: return r'$10^{%d}$'%round(np.log10(v))
    return vn(round(v,6))
F=FuncFormatter(num)
def fx(ax,x=True,y=True,lx=False,ly=False):
    if lx: ax.set_xscale('log');ax.xaxis.set_minor_formatter(NullFormatter())
    if ly: ax.set_yscale('log');ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(F);ax.yaxis.set_major_formatter(F)
W=6.45
# ---- time sharing
D=json.load(open('../data/r_ts.json'))['12'];fig,ax=plt.subplots(1,2,figsize=(W,2.35),width_ratios=[1.25,1])
c=np.array(D['cloud']);h=np.array(D['hull']);p=np.array(D['pareto']);a=ax[0]
a.scatter(c[:,0],c[:,1],s=1.6,color='#c9d6e6',lw=0,rasterized=True)
a.plot(p[:,0],p[:,1],color=B,lw=1.6);a.plot(h[:,0],h[:,1],color=O,lw=1.6)
mx=np.array(D['mix']);a.plot(mx[:,1],mx[:,0],'o',color=O,ms=5,mec='white',mew=1)
t=D['tau'];a.axvline(t,color=SEC,lw=.7,ls=(0,(3,3)))
a.plot([t],[D['st']],'o',color=B,ms=5.5,mec='white',mew=1);a.plot([t],[D['ts']],'o',color=O,ms=5.5,mec='white',mew=1)
a.annotate('luân phiên %s'%vn(round(D['ts'],3)),(t,D['ts']),(9,5),textcoords='offset points',color=INK);a.annotate('dừng tốt nhất %s'%vn(round(D['st'],3)),(t,D['st']),(-7,-9),textcoords='offset points',ha='right',color=INK)
a.text(t+.007,.9,r'ngưỡng $\tau$',color=SEC)
a.set_xlabel(r'gain ràng buộc bền vững $g_u$');a.set_ylabel(r'gain thưởng bền vững $g_r$');a.set_title('a  Tập giá trị đạt được');fx(a)
a=ax[1];d=np.array(D['dp']);a.plot(d[:,0],d[:,1],'o-',color=O,mec='white',mew=.8);a.plot(d[:,0],d[:,2],color=SEC,lw=1,ls=(0,(4,2)))
a.text(70,.26,r'cận $K/(\sigma M)$',color=SEC);a.text(62,.0062,'sai số đo được',color=INK)
fx(a,lx=True,ly=True);a.set_xlabel(r'độ dài chu kỳ $M$ (bước)');a.set_title('b  Sai số do chuyển chính sách')
fig.tight_layout(w_pad=2);fig.savefig(OUT+'ts.pdf',dpi=400);plt.close()
# ---- separation
S=json.load(open('../data/r_sepb.json'));E=json.load(open('../data/r_sep.json'));ramp=['#84b9f3','#519ced','#2370cd','#0e3d7e'];mk=['o','s','^','D'];ns=[8,32,128,512]
fig,ax=plt.subplots(1,3,figsize=(W,2.35))
for n,cl,m in zip(ns,ramp,mk):
    r=[o for o in S if o['n']==n and o['sg']==1/16];ax[0].plot([o['N'] for o in r],[o['m'] for o in r],color=cl,marker=m,ms=3.2,mec='white',mew=.5)
    for sg,ls in [(1/16,'-'),(1/50,(0,(2,1.5)))]:
        r=[o for o in S if o['n']==n and o['sg']==sg];ax[1].plot([o['r'] for o in r],[o['m'] for o in r],color=cl,ls=ls,lw=1.2,marker=m,ms=2.6,mec='white',mew=.4)
    r=[o for o in S if o['n']==n and o['sg']==1/16];k=np.argmin([abs(o['m']-.5) for o in r])
for n,x,cl in zip(ns,[7,28,115,520],ramp): pass
h=[plt.Line2D([],[],color=cl,marker=m,ms=4,mec='white',mew=.5,label=f'n = {n}') for n,cl,m in zip(ns,ramp,mk)]
ax[0].legend(handles=h,loc='lower left',handlelength=1.4,borderaxespad=.1,labelspacing=.25)
ax[1].legend(handles=[plt.Line2D([],[],color=SEC,lw=1.2,label='σ = 1/16'),plt.Line2D([],[],color=SEC,lw=1.2,ls=(0,(2,1.5)),label='σ = 1/50')],loc='lower left',borderaxespad=.1,labelspacing=.25)
for a in ax[:2]: a.set_ylim(-.03,1.05)
fx(ax[0],lx=True);fx(ax[1],lx=True);ax[0].set_ylabel('tổn thất chuẩn hóa');ax[0].set_xlabel(r'số mẫu mỗi cặp $N$');ax[1].set_xlabel(r'$N\sigma/n$')
ax[0].set_title('a  Theo số mẫu (σ = 1/16)');ax[1].set_title(r'b  Theo $N\sigma/n$')
a=ax[2]
for n,cl,m in [(32,ramp[1],'s'),(128,ramp[2],'^'),(512,ramp[3],'D')]:
    r=[o for o in E if o['mode']=='rc' and o['sg']==1/16 and o['n']==n];a.errorbar([o['N'] for o in r],[1e3*o['m'][0] for o in r],yerr=[1e3*o['s'][0] for o in r],color=cl,marker=m,ms=3.4,mec='white',mew=.5,elinewidth=.7)
r=[o for o in E if o['mode']=='nr' and o['n']==512];a.plot([o['N'] for o in r],[1e3*o['m'][0] for o in r],color=O,marker='o',ms=3.4,mec='white',mew=.5)
a.legend(handles=[plt.Line2D([],[],color=O,marker='o',ms=4,mec='white',mew=.5,label='không bền vững, n = 512')],loc='upper left',borderaxespad=0,handlelength=1.4)
fx(a,lx=True);a.set_ylim(-.15,4);a.set_xlabel(r'số mẫu mỗi cặp $N$');a.set_ylabel(r'cách biên Pareto ($\times10^{-3}$)');a.set_title('c  Học đầu–cuối')
fig.tight_layout(w_pad=1.2);fig.savefig(OUT+'sep.pdf');plt.close()
# ---- hardness
H=json.load(open('../data/r_misc.json'))['hard'];fig,a=plt.subplots(figsize=(3.0,2.35))
nm={'K4':'K₄','K33':'K₃,₃','Prism':'Lăng trụ','Cube':'Lập phương','Petersen':'Petersen'}
for (k,v),cl,m in zip(H.items(),[B,O,A,Y,M],['o','s','^','D','v']):
    x=np.arange(1,v['n']+1)-v['alpha'];s=(x>=-3)&(x<=3);a.plot(x[s],np.array(v['cost'])[s],color=cl,marker=m,ms=4.2,mec='white',mew=.6,lw=1.2,label=nm[k])
x=np.array([0,3]);a.plot(x,x,color=SEC,lw=1,ls=(0,(4,2)));a.text(1.55,.12,'cận dưới $k-\\alpha$',color=SEC,fontsize=7)
a.axvline(0,color='#b8b8b8',lw=.7);a.set_xlabel(r'$k-\alpha(G)$');a.set_title('Chi phí ràng buộc chuẩn hóa');a.legend(loc='upper left',handlelength=1.3,labelspacing=.25,borderaxespad=.1);fx(a);a.xaxis.set_major_locator(FixedLocator(range(-3,4)))
a.xaxis.set_major_formatter(FuncFormatter(lambda v,_:('−%d'%-v if v<0 else '%d'%v)))
fig.tight_layout();fig.savefig(OUT+'hard.pdf');plt.close()
# ---- learning
fig,ax=plt.subplots(2,2,figsize=(W,3.9),sharex=True)
L=[('relaxed','RCAP nới lỏng',B,'o'),('nonrob','CAMDP không bền vững',O,'s'),('strict','RCAP chặt (thực hành)',A,'^'),('strict-th','RCAP chặt (lý thuyết)',Y,'D'),('rob-unc','Bền vững, không ràng buộc',M,'v')]
for j,(f,t) in enumerate([('r_garnet','Garnet (20 bài toán)'),('r_machine','Bảo trì máy')]):
    _,T=table(f)
    for m,lb,cl,k in L:
        for i,(q,s) in enumerate([('gap','gse'),('viol','vse')]):
            ax[i,j].errorbar(NS,T[m][q],yerr=T[m][s],color=cl,marker=k,ms=4,mec='white',mew=.6,elinewidth=.7,label=lb,lw=1.4)
    ax[0,j].set_title(('a  ' if j==0 else 'b  ')+t+': khoảng cách tối ưu');ax[1,j].set_title(('c  ' if j==0 else 'd  ')+t+': vi phạm ràng buộc');ax[0,j].axhline(0,color='#8a8a8a',lw=.7)
    for i in (0,1):
        fx(ax[i,j],lx=True);ax[i,j].yaxis.set_major_formatter(FuncFormatter(lambda v,_:vn(round(v,3)).replace('-','−')))
    ax[1,j].set_xlabel(r'số mẫu mỗi cặp $N$')
fig.legend(*ax[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,columnspacing=1.6,handlelength=1.8)
fig.tight_layout(rect=(0,.085,1,1),h_pad=1.1,w_pad=2);fig.savefig(OUT+'learn.pdf');plt.close()
# ---- span
Z=json.load(open('../data/r_misc.json'))['span'];x=np.array(Z['sig']);fig,a=plt.subplots(figsize=(3.1,2.2))
a.plot(x,1/x,color=SEC,lw=1,ls=(0,(4,2)));
for k,t,cl,m in [('multi','Đa chuỗi (S = 6)',B,'o'),('machine','Bảo trì máy (S = 8)',O,'s'),('garnet','Garnet (S = 10)',A,'^')]: a.plot(x,Z[k],color=cl,marker=m,mec='white',mew=.6,label=t,lw=1.3)
a.text(.026,48,r'cận $1/\sigma$',color=SEC);fx(a,lx=True,ly=True);a.set_xlabel(r'bán kính $\sigma$');a.set_title(r'Độ trải lớn nhất $\max_\pi\,\mathrm{sp}(h^\pi)$');a.xaxis.set_major_locator(FixedLocator([.02,.05,.1,.2,.5]));a.yaxis.set_major_locator(FixedLocator([1,2,5,10,20,50]));a.set_ylim(.28,85);a.legend(loc='lower left',borderaxespad=.1,labelspacing=.25)
fig.tight_layout();fig.savefig(OUT+'span.pdf');plt.close()
