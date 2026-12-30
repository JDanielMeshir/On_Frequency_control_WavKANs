"""Optional. Generate the initial features on CPU with PyTorch in float64. Morlet seed 0 means deterministic."""
import torch,math,csv
from pathlib import Path
torch.set_default_dtype(torch.float64)
with Path(__file__).with_name('features.csv').open('w',newline='') as out:
 w=csv.writer(out)
 w.writerow(['family','b','seed','scale','center'])
 def save(f,b,r,s,t):
    for si,ti in zip(s,t):w.writerow([f,b,r,float(si)+1e-7,float(ti)])
 save('Morlet',8,0,torch.cat((torch.linspace(1.15,.85,17)*8/(2*math.pi),torch.linspace(1.20,.80,18)*8/(50*math.pi))),torch.cat((torch.linspace(0,1,17),torch.linspace(0,1,18))))
 for r in [42,101,202,303,404]:
    torch.manual_seed(r+1)
    s=torch.exp(torch.linspace(math.log(2/119),0,35))
    t=torch.clamp(torch.linspace(0,1,35)+(torch.rand(35)-.5)*.4/34,0,1)
    perm=torch.randperm(35)
    save('Shannon',3,r,s[perm],t[perm])
