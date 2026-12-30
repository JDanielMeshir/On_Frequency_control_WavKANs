"""Geometry check for the initial Morlet frequency sweep and the separate control. Python 3, standard library."""
from math import pi, hypot, log1p, exp, sqrt
from itertools import combinations
from pathlib import Path
import csv

def check(s,t,b,case,C):
    pairs=list(combinations(range(len(s)),2))
    sep=[abs(t[i]-t[j])/hypot(s[i],s[j]) for i,j in pairs]
    c2=min((s[i]-s[j])**2/(2*(s[i]**2+s[j]**2)) for i,j in pairs)
    assert c2>0
    b0=sqrt(log1p(4*(len(s)-1)*exp(-C*C/2))/c2)
    return dict(case=case,b=b,n=len(s),distinct_centers=len(set(t)),distinct_scales=len(set(s)),C_min=min(sep),c2=c2,C_used=C,threshold_formula=b0 if C>0 else None,prop2_eigenvalue_conditions=(min(sep)>=C>0 and b>=b0))
rows=[]
for b in range(1,30):
    for name,k in [('matched',b),('fixed',15)]:
        s=[(1.15-.30*i/16)*k/(2*pi)+1e-7 for i in range(17)]+[(1.20-.40*i/17)*k/(50*pi)+1e-7 for i in range(18)]
        t=[i/16 for i in range(17)]+[i/17 for i in range(18)]
        # C=0 gives only a diagnostic substitution in the formula, not an admissible C.
        rows.append(check(s,t,b,name,0))
s=[.16,.27,.46,.80,1.40]
t=[0.]
for x,y in zip(s,s[1:]): t.append(t[-1]+1.20*1.25*hypot(x,y))
rows.append(check(s,t,10,'controlled',1.25))
with Path(__file__).with_name('geometry.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for r in (rows[0],rows[14],rows[-2],rows[-1]):print(r)
print(t)
