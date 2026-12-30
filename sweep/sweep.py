"""Run python sweep.py with NumPy, SciPy, pandas, Matplotlib. Initial dictionaries are provided."""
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
        if f.startswith('Morlet'):return np.exp(-.5*z*z)*np.cos(b*z)
        return b/np.pi*np.sinc(b*z/(2*np.pi))*np.cos(1.5*b*z)
    a,d=s[:,None],s[None,:]
    h,k=t[:,None],t[None,:]
    if f.startswith('Morlet'):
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
    I=quad(1024)
    assert norm(I-quad(2048))/norm(I)<1e-10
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
for (f,ref,seed),g in pd.read_csv(root/'features.csv').groupby(['family','b','seed']):
    if f=='Morlet':
        for b in range(1,30):
            for mode,k in [('matched',b),('fixed',15)]:
                run(f+'-'+mode,b,seed,g.assign(scale=(g.scale-1e-7)*k/ref+1e-7))
    else:
        for b in (1,2,3,5,8):run(f,b,seed,g)
df=pd.DataFrame(rows,columns='family b seed N domain grid domain_eig grid_eig domain_corr grid_corr'.split())
df.to_csv(root/'errors_by_seed.csv',index=False)
sp=pd.DataFrame(spectra,columns='family b seed rank whole interval grid'.split())
sp.to_csv(root/'spectra120.csv',index=False)
summary=df.groupby(['family','N','b'])[['domain','grid']].median().reset_index()
summary.to_csv(root/'summary.csv',index=False)
print(summary.query('N==120 and b in [1,2,3,5,8,15,26,29]').to_string(index=False))
print(summary.query('N==120').groupby('family').agg({'domain':['min','max'],'grid':['min','max']}))
print(summary.query('N==480').groupby('family').grid.max())
