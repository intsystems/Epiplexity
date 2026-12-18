"""Rebuild publication figures. Input is restricted to the saved CSVs."""
from pathlib import Path
import math
import csv
import numpy as np
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'results'
FIG=ROOT/'figures'
FIG.mkdir(exist_ok=True)
BLUE='#18559F'
AMBER='#B85216'
GREEN='#00786B'
TEXT='#192D45'
SLATE='#486078'
GUIDE='#52677E'
GRID='#DCE4EF'
plt.rcParams.update({
    'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans',
    'font.size':8.6,'mathtext.fontset':'dejavusans','axes.labelcolor':TEXT,
    'text.color':TEXT,'axes.titlecolor':TEXT,'xtick.color':SLATE,'ytick.color':SLATE,
    'axes.spines.top':False, 'axes.spines.right':False, 'axes.spines.left':False,
    'axes.spines.bottom':True,'axes.edgecolor':'#A5B6C7','axes.linewidth':.6,
    'axes.axisbelow':True,'xtick.major.size':0.,'ytick.major.size':0.,
    'xtick.labelsize':8,'ytick.labelsize':8,
    'figure.facecolor':'white','savefig.facecolor':'white','axes.facecolor':'white',
    'lines.solid_capstyle':'round','legend.frameon':False})
def rows(f):
    with (DATA/f).open() as fp:return list(csv.DictReader(fp))
def ar(data,key):
    return np.array([float(x[key]) for x in data])
def panel(ax,t):
    ax.set_title(t,loc='left',pad=6,fontsize=9.6,fontweight='semibold')
    ax.grid(which='major',axis='y',color=GRID,linewidth=.65)
    ax.tick_params(pad=3.0)
def save(fig,stem):
    fig.savefig(FIG/(stem+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(FIG/(stem+'.png'),dpi=235)
    plt.close(fig)
def training(source):
    raw=rows('learning.csv')
    data={a:[r for r in raw if r['source']==source and float(r['alpha'])==a and
             int(r['N'])>=16] for a in (1.,.5)}
    names=['Teacher excess loss','Student excess loss',
           'Prequential area' if source=='shift' else 'Centered prequential area',
           'Cumulative requential KL']
    keys=['teacher','student','pre','kl']
    fig,axes=plt.subplots(2,2,figsize=(6.55,4.57))
    fig.subplots_adjust(left=.115,right=.975,bottom=.115,top=.835,hspace=.455,wspace=.265)
    handles=[]
    for i,ax in enumerate(axes.flat):
        panel(ax,'('+('abcd'[i])+')  '+names[i])
        ax.set_yscale('log')
        ax.set_xscale('log',base=2)
        ax.set_xlim(2**3.8, 2**19.55)
        ax.set_xticks(2**np.arange(4,17,3),[r'$2^{%d}$'%v for v in range(4,17,3)])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        if i<2:
            ax.set_ylim(3.2e-6,.24)
            ax.set_yticks(10.**np.arange(-5,0))
        else:
            ax.set_ylim(.75,285)
            ax.set_yticks([1,3,10,30,100])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
            ax.set_xlabel(r'Training windows $t$',labelpad=3.0)
        if i%2==0:
            ax.set_ylabel('Nats per window' if i<2 else 'Nats',labelpad=3.0)
        for a,col,mk,lab in [(1.,BLUE,'o',r'Empirical mean  $g_t=1/t$'),(.5,AMBER,'s',r'Inverse square root  $g_t=1/\sqrt{t}$')]:
            z=data[a]
            n=ar(z,'N')
            y=ar(z,keys[i])
            h=ar(z,keys[i]+'_se')*1.95996398454
            assert np.min(y-h)>0 and len(n)==49
            ax.fill_between(n,y-h,y+h,color=col,alpha=.21,linewidth=0,zorder=1)
            ln,=ax.plot(n,y,marker=mk,ms=3.4,mew=.65,markevery=8,mfc='white',mec=col,
                        lw=1.35,color=col,label=lab,zorder=3)
            if i>=2:
                final=f'{y[-1]:.2f}'
            else:
                p=math.floor(math.log10(y[-1]))
                final=r'$%.1f\!\cdot\!10^{%d}$'%(y[-1]/10**p,p)
            ax.annotate(final,xy=(n[-1],y[-1]),xytext=(4.,0),
                        textcoords='offset points',ha='left',va='center',
                        fontsize=8.05 if i>=2 else 7.65,color=col,weight='semibold',
                        bbox=dict(boxstyle='square,pad=.07',fc='white',ec='none'))
            if i==0:handles.append(ln)
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,1.005),
               fontsize=9.1,ncol=2,columnspacing=2,handlelength=2.3,handletextpad=.7)
    save(fig,'training_'+source)

def distribution():
    data=rows('endpoint.csv')
    x=ar(data,'N')
    y=ar(data,'negative')
    lo,hi=ar(data,'lo'),ar(data,'hi')
    p=float(data[-1]['limit'])
    z=np.sort(np.genfromtxt(DATA/'endpoint_paths.csv',names=True,delimiter=',')['pre_scaled'])
    fig,axs=plt.subplots(1,2,figsize=(6.55,2.52))
    fig.subplots_adjust(left=.09,right=.965,bottom=.22,top=.865,wspace=.33)
    ax=axs[0]
    panel(ax,'(a)  Negative raw area')
    ax.set_xscale('log',base=2)
    ax.set_xticks(2**np.array([4,8,12,16,18]),[r'$2^{%d}$'%t for t in (4,8,12,16,18)])
    ax.set_xlim(2**3.8,2**18.18)
    ax.set_xlabel(r'Training windows $N$')
    ax.fill_between(x,lo,hi,color=BLUE,alpha=.17,linewidth=0)
    ax.plot(x,y,color=BLUE,marker='o',ms=3.0,mew=.8,markevery=8,mfc='white',lw=1.35,label='Simulation')
    ax.axhline(p,ls=(0,(4,2)),color=AMBER,lw=1.2,label='Limit  15.73%')
    ax.set_ylim(min(lo.min()-.018,.099),max(hi.max()+.01,.209))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x*100:.0f}%'))
    ax.legend(loc='upper right',fontsize=7.6,handlelength=1.8,borderpad=.22)
    ax=axs[1]
    panel(ax,'(b)  Distribution at '+r'$N=2^{18}$')
    v=np.linspace(-1.25,.78,2000)
    f=2*ndtr(-np.sqrt(np.maximum(2-4*v,0.)))
    ax.step(z,np.arange(1,len(z)+1)/len(z),where='post',color=BLUE,lw=1.45,label='Empirical CDF')
    ax.plot(v,f,color=AMBER,ls=(0,(4,2)),lw=1.2,label='Limit CDF')
    ax.axvline(0,color=GUIDE,ls=(0,(1.2,2.0)),lw=.8,zorder=0)
    ax.set_xlim(-1.25,.78)
    ax.set_ylim(-.012,1.055)
    ax.set_yticks(np.arange(0,1.1,.25))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x*100:.0f}%'))
    ax.set_xticks([-1,-.5,0,.5])
    ax.set_xlabel(r'Normalized area $A_N/\sqrt{N}$')
    ax.legend(loc='upper left',bbox_to_anchor=(0.,.915),fontsize=7.6,handlelength=1.8,borderpad=.22)
    save(fig,'endpoint')
def benchmark():
    from archive import read_archive
    names,area,kl=read_archive()
    order=np.argsort(area)[::-1]
    fig,ax=plt.subplots(figsize=(6.55,3.54))
    fig.subplots_adjust(left=.186,right=.855,bottom=.164,top=.854)
    y=np.arange(len(order))
    ax.set_xscale('log')
    ax.set_xlim(6.7,245)
    ax.set_ylim(len(y)-.45,-.75)
    ax.set_xticks([8,12,20,30,50,80,120,200])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{int(x)}'))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(y,[names[j] for j in order])
    ax.tick_params(pad=4)
    ax.grid(which='major',axis='x',color=GRID,linewidth=.7)
    ax.hlines(y,kl[order],area[order],colors='#ACC3D6',lw=1.5)
    ax.plot(kl[order],y,ls='',marker='s',mfc=GREEN,mec='white',mew=.55,ms=5.8,
            label='Requential KL')
    ax.plot(area[order],y,ls='',marker='o',mfc=BLUE,mec='white',mew=.55,ms=6.7,
            label='Prequential area')
    ax.text(1.088,1.04,'KL / area',ha='center',va='center',transform=ax.transAxes,
            color=TEXT,fontsize=8,fontweight='semibold')
    for i,j in enumerate(order):
        ax.text(1.088,i,f'{kl[j]/area[j]:.3f}',transform=ax.get_yaxis_transform(),
                ha='center',va='center',fontsize=8.2,color=SLATE)
    ax.legend(loc='lower left',bbox_to_anchor=(0.,1.005),ncol=2,fontsize=8.7,
              handlelength=1,handletextpad=.5,columnspacing=1.35)
    ax.set_xlabel('Reported cumulative score (million bits, log scale)',labelpad=5)
    save(fig,'archive')

if __name__=='__main__':
    training('shift')
    training('walk')
    distribution()
    benchmark()
