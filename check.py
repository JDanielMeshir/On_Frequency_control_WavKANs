from pathlib import Path
import pandas as pd,numpy as np
D=Path(__file__).resolve().parent
df=pd.read_csv(D/'morlet_publication_results/step3_kernel_alignment_by_seed.csv')
print(df.query("stage=='initial' and kernel=='full' and b in [1,8,29]").groupby('b')[['effective_rank','rank_1e-06','kappa_1e-06']].quantile([.25,.5,.75]))
x=np.linspace(0,1,120)
y=np.sin(2*np.pi*x)+.1*np.sin(50*np.pi*x)
rows=[]
for (f,r),g in pd.read_csv(D/'sweep/features.csv').groupby(['family','seed']):
 for b in ([1,8,29] if f=='Morlet' else [1,3,8]):
    s=g.scale.to_numpy()
    if f=='Morlet':s=(s-1e-7)*b/8+1e-7
    z=(x[:,None]-g.center.to_numpy())/s
    P=np.exp(-z*z/2)*np.cos(b*z) if f=='Morlet' else b/np.pi*np.sinc(b*z/(2*np.pi))*np.cos(1.5*b*z)
    u,l,_=np.linalg.svd(P/np.sqrt(120),full_matrices=False)
    a=(l/l[0])**2
    def mse(t):return np.mean((y-u@((1-np.exp(-t*a))*(u.T@y)))**2)
    rows.append([f,r,b,mse(1),mse(100),mse(10000)])
out=pd.DataFrame(rows,columns=['family','seed','b','t1','t100','t10000'])
out.to_csv(D/'flow.csv',index=False)
print(out.groupby(['family','b']).median().to_string(float_format='%.4g'))
