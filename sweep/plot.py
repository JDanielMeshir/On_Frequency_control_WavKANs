import numpy as np, pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator
root=Path(__file__).resolve().parent
data=pd.read_csv(root/'spectra120.csv')
assert len(data)==(29*2+5*5)*35
a=data.groupby(['family','b','rank']).median().reset_index()
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'mathtext.fontset':'dejavusans'})
families=['Morlet-matched','Morlet-fixed','Shannon']
titles=['(a) Morlet, matched frequencies','(b) Morlet, fixed scales','(c) Shannon, fixed scales']
fig,axs=plt.subplots(3,3,figsize=(9,5.7),sharey='row',sharex='col')
for j,f in enumerate(families):
 for i,r in enumerate([1,5,10]):
    ax=axs[i,j]
    d=a.query('family==@f and rank==@r')
    ax.semilogy(d.b,d.whole,color='#ba491a',lw=1.6,label=r'Whole line $M_{\mathbb{R}}$',marker='^' if j==2 else None,ms=4)
    ax.plot(d.b,d.interval,color='#10487b',lw=1.9,label=r'Interval $M_I$')
    ax.plot(d.b,d.grid,ls='none',marker='o',mec='#008577',mfc='white',ms=3.9,mew=1.1,label=r'Grid $M_{120}$')
    ax.grid(axis='y',alpha=.25)
    ax.spines[['right','top']].set_visible(False)
    ax.set_xticks([1,5,10,15,20,25,29] if j!=2 else [1,2,3,5,8])
    ax.tick_params(labelsize=8)
    ax.yaxis.set_major_locator(LogLocator(numticks=6))
    ax.margins(y=.13)
    if not i:ax.set_title(titles[j],fontsize=9.5,pad=9)
    if not j:ax.set_ylabel(r'$\lambda_{%d}$'%r,fontsize=12)
    if i==2:ax.set_xlabel(r'Carrier parameter $b$')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,fontsize=10)
fig.subplots_adjust(top=.86,bottom=.1,left=.084,right=.986,hspace=.16,wspace=.09)
for ext in ['pdf','png']:fig.savefig(root/('eigenvalues_vs_b.'+ext),dpi=300,bbox_inches='tight')
