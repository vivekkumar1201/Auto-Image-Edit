import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
base=Path(__file__).resolve().parents[1]
def load(name):
    with open(base/'results'/(name+'.csv')) as f: return list(csv.DictReader(f))
def save(name):
    for suffix in ('.png','.pdf'):
        plt.savefig(base/'figures'/(name+suffix),dpi=350,bbox_inches='tight',pad_inches=.05)
    plt.close()
mpl.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.right':False,
                      'axes.spines.top':False,'axes.axisbelow':True,'pdf.fonttype':42})
blue='#215184'
red='#a94425'
green='#137369'
purple='#664693'
fig,(a,b)=plt.subplots(1,2,figsize=(7.1,2.55),gridspec_kw={'width_ratios':[1.04,1.0]})
a.set_xlim(-.55,6.6);a.set_ylim(-.8,3.9);a.axis('off')
a.fill_between([0,6.6],[-.35,-.35],[0,0],color='#dfead8')
a.plot([0,6.6],[0,0],color=green)
a.fill_between([2.55,3.35],[0,0],[1.5,1.5],color='#eed5c7')
a.plot([0,6],[3,0],color=blue,ls='--')
a.plot([1,1],[.5,3.5],color='0.6')
for x,y,c in [(0,3,'k'),(1,2.5,blue),(3,1.5,red),(6,0,green)]:
    a.plot(x,y,'o',c=c,ms=6)
a.text(-.35,3.46,'Camera',size=8)
a.text(1.2,2.7,'Drop $q$',color=blue)
a.text(3.28,1.67,'Visible contact',color=red)
a.text(3.6,-.65,'Hidden floor',color=green)
a.text(2.93,.15,'Blocker',rotation=90,va='bottom',ha='center',size=8)
a.set_title('(a) Two contacts on one ray',size=10)
t=np.linspace(0,1,101)
for r,c in [(1.,'0.4'),(.7334,blue),(.5,red)]:
    b.plot(t,1/(1-t+t*r),c=c,label=f'$r={r:g}$',lw=1.7)
b.set(xlabel='Fraction of 3D travel',ylabel='Relative width',xlim=(0,1),ylim=(.97,2.04))
b.set_title('(b) Projected scale',size=10)
b.grid(alpha=.25);b.legend(frameon=False,loc='upper left',fontsize=8)
fig.tight_layout();save('ray')
data=load('budget')
fig,ax=plt.subplots(figsize=(6.6,3))
for error,c in [(0,green),(.1,blue),(.25,purple),(.5,red)]:
    rows=[r for r in data if float(r['fraction'])==.5 and float(r['error'])==error]
    x=[float(r['asked'])/4 for r in rows]
    ax.plot(x,[float(r['policy']) for r in rows],'-o',color=c,label=f'{100*error:.0f}% incorrect',ms=4)
    if not error:
        ax.plot(x,[float(r['eligible']) for r in rows],'--',color='0.3',label='Random, 0% incorrect')
ax.grid(alpha=.25);ax.set(xlim=(-1,84),ylim=(.10,.81),ylabel='Mean translation error (m)',xlabel='Scenes queried (%)')
ax.legend(frameon=False,fontsize=8,bbox_to_anchor=(1.01,1),loc='upper left')
fig.tight_layout();save('budget')
s=load('depth_scores')
fig,axs=plt.subplots(1,2,figsize=(7.1,2.8),sharey=True)
for a,mode,title in zip(axs,['supplied','point'],['(a) Supplied mask','(b) Point selection']):
    for key,label,c in [('fixed','Fixed','0.4'),('outdoor_fit','Outdoor',green),('indoor_fit','Indoor',red),('joint','Joint',blue)]:
        x=sorted(float(r['ape']) for r in s if r['selection']==mode and r['method']==key)
        a.step([0]+x,np.arange(163)*100/162,where='post',c=c,label=label,lw=1.45)
    a.grid(alpha=.25);a.set(xlim=(0,80),ylim=(0,100),xlabel='Allowed width error (%)')
    a.set_title(title,fontsize=10)
axs[0].set_ylabel('Edits within tolerance (%)')
axs[1].legend(frameon=False,loc='lower right',fontsize=8)
fig.tight_layout();save('checkpoints')
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(7.25,3.4))
ax.set_xlim(0,100);ax.set_ylim(0,46);ax.axis('off')
def box(x,y,w,h,head,text,c,bg):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1.6',ec=c,fc=bg,lw=.85))
    ax.text(x+w/2,y+h*.72,head,fontsize=8.8,fontweight='bold',ha='center',va='center',color=c)
    ax.text(x+w/2,y+h*.32,text,fontsize=8.2,ha='center',va='center',linespacing=1.3)
def arrow(*coords):
    ax.annotate('',xy=coords[-2:],xytext=coords[:2],arrowprops={'arrowstyle':'-|>','color':'#283953','lw':1.1,'shrinkA':0,'shrinkB':0})
box(1,30,24,14,'Source geometry','Mask, depth,\nbase and drop',blue,'#edf4ff')
box(30,30,34,14,'Two partial strip fits','Check coverage, residuals\nand endpoint agreement',purple,'#f2effa')
box(69,30,30,14,'Continue support','Extrapolate each fit\nto the drop pixel',green,'#e8f6ee')
box(1,9,24,14,'Local depth','Median at the\nvisible contact',blue,'#edf4ff')
box(30,9,34,14,'Candidate translations','A   Observed surface\nB   Continued surface',green,'#e8f6ee')
box(69,9,30,14,'Choice by separation','High gap    Ask A or B\nOtherwise    Midpoint',red,'#fff1df')
arrow(25.5,37,29.4,37);arrow(64.5,37,68.4,37);arrow(13,29.5,13,23.6)
arrow(25.5,16,29.4,16);arrow(64.5,16,68.4,16)
ax.plot([84,84,53],[29.6,26.6,26.6],lw=1.1,c='#283953');arrow(53,26.6,53,23.5)
ax.text(50,3.3,'If either fit fails, both alternatives use the local depth. No question is allocated.',ha='center',fontsize=8.6,style='italic',color='#273955')
save('choice')
