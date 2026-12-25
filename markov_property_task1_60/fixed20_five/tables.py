from pathlib import Path
import logging
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib import rcParams
logging.getLogger('fontTools.subset').setLevel(logging.ERROR)
rcParams.update({'font.family':'Segoe UI','pdf.fonttype':42})
out=Path(__file__).resolve().parent
with np.load(out/'fixed20_five.npz') as z:
    data=dict(z)
def canvas(h):
    fig=Figure(figsize=(16.35,h/100),dpi=100)
    ax=fig.add_axes([0,0,1,1],xlim=(0,1635),ylim=(h,0))
    ax.axis('off')
    return fig,ax
def table(ax,rows,y0):
    for k,row in enumerate(rows):
        y=y0+57*k
        if k==0: ax.add_patch(Rectangle((18,y),1590,57,color='#edf4f4',lw=0))
        ax.plot([18,1608],[y+57.5]*2,color='#d5dfe5',lw=.72)
        for c,(label,x) in enumerate(zip(row,[26,675,1047,1386,1600])):
            ax.text(x,y+28.5,label,ha='right' if c else 'left',va='center',fontsize=16.2,weight='bold' if k==0 else 'normal',color='#183246')
def save(fig,name):
    for ext in ('png','pdf'): fig.savefig(out/(name+'.'+ext),dpi=100)
fig,ax=canvas(1780)
ax.text(18,45,'Fixed start 20    /    Paired histories',fontsize=23,weight='bold',color='#183246')
ax.text(1608,45,'N = 50     ·     L = 1000     ·     Seed 11',ha='right',fontsize=17,color='#36596b')
for i,x in enumerate(data['x']):
    p=data['P_x'][i]
    sub=str(x).translate(str.maketrans('0123456789','₀₁₂₃₄₅₆₇₈₉'))
    rows=[['History',f'Probability of {x-1}',f'Probability of {x+1}','All other states','TV to P'+sub]]
    for name in ('minus','plus','exact'):
        q=data['q_'+name][i] if name!='exact' else p
        label=str(tuple(data['h_'+name][i].tolist())) if name!='exact' else 'Exact'
        rows.append([label]+[f'{v:.6f}' for v in (q[x-1],q[x+1],q[p==0].sum(),abs(q-p).sum()/2)])
    y=104+326*i
    ax.text(20,y,f"x = {x}     /     {data['input_count'][i]:,} training visits",fontsize=18,weight='bold',color='#006e64')
    ax.text(1605,y,f"D = {data['D'][i]:.6f}       E = {data['E'][i]:.6f}       M = {data['TV_average'][i]:.6f}",fontsize=16,ha='right',color='#183246')
    table(ax,rows,y+15)
    single,sax=canvas(199)
    table(sax,rows[:3],17)
    save(single,f'fixed20_x{x}')
ax.text(20,1735,'D = TV between predictions     ·     E = mean TV to the exact row     ·     M = TV after averaging predictions',fontsize=15,color='#36596b')
save(fig,'fixed20_all')
