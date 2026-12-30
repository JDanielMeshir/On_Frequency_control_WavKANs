"""Check archived predictions, parameter-block statistics and the grid error."""
import pandas as pd,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
d=root/'deep'
s=pd.read_csv(d/'selected_test_by_seed.csv')
y=np.load(d/'test_grid.npz')['target'].astype(float).ravel()
for row in s.itertuples():
    p=np.load(d/f'prediction_b=8_seed{row.seed}.npy').astype(float).ravel()
    assert p.shape==y.shape==(128*128,)
    assert np.isclose(np.mean((y-p)**2),row.test_mse,rtol=1e-6)
    assert np.isclose(np.linalg.norm(y-p)/np.linalg.norm(y),row.test_relative_l2,rtol=1e-6)
v=pd.read_csv(d/'all_validation_runs.csv')
print('Deep validation medians',v.groupby('configuration').best_val_mse.median())
print('Deep test quartiles',s.test_mse.quantile([.25,.5,.75]))
m=root/'morlet_publication_results'
a=pd.read_csv(m/'frequency_matched_runs.csv').pivot(index='seed',columns='b',values='best_val_mse')
assert a.shape==(5,29) and a.median().idxmin()==8
print('Paired median ratio',(a[1]/a[8]).median())
print('Test MSE',pd.read_csv(m/'selected_b_test_errors.csv').test_mse.describe())
print('Block shares',pd.read_csv(m/'step3_parameter_block_contributions.csv').query("stage=='initial'").groupby(['b','parameter_group']).trace_fraction.median().unstack().loc[[1,5,8,15,26,29]])
print('Maximum normalized errors by dictionary',pd.read_csv(root/'sweep/errors_by_seed.csv').query('N==120').groupby('family').grid_eig.max())
