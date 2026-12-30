import numpy as np,pandas as pd,matplotlib.pyplot as plt
from pathlib import Path
D=Path(__file__).resolve().parent
data=pd.read_csv(D/'morlet_publication_results/theorem_numerical_verification.csv')
s=np.array([.16,.27,.46,.80,1.4])
t=np.r_[0,1.5*np.cumsum(np.hypot(s[1:],s[:-1]))]
u,v=s[:,None],s[None,:]
Q=u*u+v*v
d=t[:,None]-t[None,:]
def overlap(b):
    A=np.sqrt(np.pi/2)*u*v/np.sqrt(Q)*np.exp(-d*d/(2*Q))
    M=A*sum(np.exp(-b*b*(u+sign*v)**2/(2*Q))*np.cos(b*(u-sign*v)*d/Q) for sign in [-1,1])
    H=M/np.sqrt(np.outer(M.diagonal(),M.diagonal()))
    np.fill_diagonal(H,0)
    assert np.allclose(np.linalg.eigvalsh(M)[[0,-1]],data.loc[data.b==b,['lambda_min','lambda_max']].values[0],atol=1e-12,rtol=0)
    return np.abs(H).max()
data['formula']=data.b.map(overlap)
assert (data.formula<=data.overlap_upper_bound).all()
data.to_csv(D/'control.csv',index=False)
print(data.iloc[-1])
plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
fig,(a,h)=plt.subplots(2,1,figsize=(3.5,3.65),sharex=True)
a.semilogy(data.b,data.overlap_upper_bound,'--',color='#ac4100',label='Upper bound')
a.semilogy(data.b,data.formula,'o-',ms=3,color='#005579',label='Closed form')
sel=data.b<30
a.semilogy(data.b[sel],data.observed_max_overlap[sel],'o',ms=5,mfc='none',color='#117d67',label='Quadrature')
a.set_ylabel('Maximum correlation\n(absolute value)')
a.legend(frameon=False,fontsize=7)
h.axvline(5.874,color='0.4',ls=':',lw=1)
h.text(6.4,.6,r'$b_0$')
for k,c,l in [('min','#005579','lower'),('max','#ac4100','upper')]:
 h.plot(data.b,data['lambda_'+k],'-o',ms=3,color=c,label=r'$\lambda_{\mathrm{'+k+'}}$')
 h.plot(data.b[data.b>=6],data['lambda_'+l+'_bound'][data.b>=6],'--',color=c)
h.set(ylabel='Eigenvalue',xlabel='Carrier parameter $b$',xticks=[1,5,10,15,20,25,30],ylim=(0,2.05))
h.legend(frameon=False,ncol=2,loc='center right')
for p in (a,h):p.spines[['top','right']].set_visible(False);p.grid(axis='y',alpha=.2)
fig.tight_layout()
fig.savefig(D/'control.pdf',bbox_inches='tight')
