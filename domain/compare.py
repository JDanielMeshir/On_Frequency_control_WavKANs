"""Run python compare.py with NumPy, SciPy, pandas, Matplotlib. Initial dictionaries are provided."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.special import roots_legendre
import matplotlib.pyplot as plt
from functools import lru_cache
root=Path(__file__).resolve().parent
@lru_cache(None)
def rule(n):
    x,w=roots_legendre(n)
    return (1+x)/2,w/2
def norm(A):return np.linalg.norm(A,2)
def eig(A):return np.linalg.eigvalsh((A+A.T)/2)[::-1]
def corr(A):
    d=np.sqrt(np.diag(A))
    return A/d[:,None]/d
def run(f,b,seed,data):
    s,t=data.scale.to_numpy(),data.center.to_numpy()
    def phi(x):
        z=(x[:,None]-t)/s
        if f=='Morlet':return np.exp(-.5*z*z)*np.cos(b*z)
        return b/np.pi*np.sinc(b*z/(2*np.pi))*np.cos(1.5*b*z)
    a,d=s[:,None],s[None,:]
    h,k=t[:,None],t[None,:]
    if f=='Morlet':
        V=(a*d)**2/(a*a+d*d)
        c=(h*d*d+k*a*a)/(a*a+d*d)
        A=np.sqrt(2*np.pi*V)*np.exp(-.5*(h-k)**2/(a*a+d*d))
        M=.5*A*sum(np.exp(-.5*V*(b/a+sign*b/d)**2)*
                   np.cos(b*((c-h)/a+sign*(c-k)/d)) for sign in (-1,1))
        assert np.allclose(np.diag(M),np.sqrt(np.pi)*s*(1+np.exp(-b*b))/2)
    else:
        lo=np.maximum(b/a,b/d)
        hi=np.minimum(2*b/a,2*b/d)
        width=np.maximum(hi-lo,0)
        M=a*d/np.pi*width*np.sinc(width*(h-k)/(2*np.pi))*np.cos((hi+lo)*(h-k)/2)
        assert np.allclose(np.diag(M),s*b/np.pi)
    def quad(n):
        x,w=rule(n)
        P=phi(x)
        return P.T@(w[:,None]*P)
    I=quad(512)
    assert norm(I-quad(1024))/norm(I)<1e-10
    assert eig(M-I)[-1]>-1e-10
    for n in [60,120,240,480,960]:
        P=phi(np.linspace(0,1,n))
        N=P.T@P/n
        assert np.allclose(eig(N),np.linalg.svd(P,compute_uv=False)**2/n)
        A=np.stack([eig(m) for m in [M,I,N]])
        assert A.min()>-1e-10
        rows.append([f,b,seed,n,norm(M-I)/norm(M),norm(I-N)/norm(I),
            np.max(abs(A[0]-A[1]))/norm(M),np.max(abs(A[1]-A[2]))/norm(I),
            norm(corr(M)-corr(I))/norm(corr(M)),norm(corr(I)-corr(N))/norm(corr(I))])
        if n==120:
            for j,v in enumerate(A.T):spectra.append([f,b,seed,j+1,*v])
rows=[];spectra=[]
for key,g in pd.read_csv(root/'features.csv').groupby(['family','b','seed']):
    run(*key,g)
df=pd.DataFrame(rows,columns='family b seed N domain grid domain_eig grid_eig domain_corr grid_corr'.split())
df.to_csv(root/'errors.csv',index=False)
sp=pd.DataFrame(spectra,columns='family b seed rank whole interval grid'.split())
sp.to_csv(root/'spectra.csv',index=False)
print(df.groupby(['family','N']).median().to_string())
fig,axes=plt.subplots(1,2,figsize=(7.15,2.85))
for ax,f,title in zip(axes,['Morlet','Shannon'],['(a)  Morlet, $b=8$','(b)  Shannon, $b=3$']):
    data=sp[sp.family==f].groupby('rank').median(numeric_only=True)
    for var,name,col,style in [('whole',r'$M_{\mathbb{R}}$','#27364f','-'),('interval',r'$M_I$','#c44323','-'),('grid',r'$M_{120}$','#007f87','o')]:
        x=data.index.to_numpy();y=data[var].to_numpy()
        ax.semilogy(x,np.where(y>=1e-12,y,np.nan),style,color=col,ms=4,mew=.95,mfc='none',lw=1.5,label=name)
    ax.set_title(title,fontsize=10,loc='left')
    ax.spines[['right','top']].set_visible(False)
    ax.set_xticks([1,5,10,15,20,25,30,35])
    ax.set_xlabel('Eigenvalue index',fontsize=9)
    ax.grid(axis='y',alpha=.23)
    ax.tick_params(labelsize=8)
    ax.set_xlim(0,36)
    ax.set_ylim(5e-13,20)
axes[0].set_ylabel('Eigenvalue',fontsize=9)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,fontsize=10)
fig.subplots_adjust(left=.10,right=.99,wspace=.27,top=.76,bottom=.19)
for ext in ['pdf','png']:fig.savefig(root/('domain_spectra.'+ext),dpi=300,bbox_inches='tight')
