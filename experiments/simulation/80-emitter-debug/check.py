"""Linearity of emitter and first-event partition; compare GPU summaries."""
from pathlib import Path
import json
import numpy as np
P=np.array([[.1,.2],[.05,.15]]);D=np.diag([.5,.2]);S=np.eye(2)-D;E=np.array([[1.,.2],[.3,.8]])
assert max(abs(np.linalg.eigvals(P)))<1
H=np.linalg.inv(np.eye(2)-P);source=[D@H@E[:,i] for i in range(2)];full=H@E.sum(axis=1)
assert np.allclose(sum(source),D@full) and np.allclose(D@full+S@full,full)
print('toy_full',*(f'{x:.9f}' for x in full));print('toy_diffuse_source_0',*(f'{x:.9f}' for x in source[0]));print('toy_diffuse_source_1',*(f'{x:.9f}' for x in source[1]));print('toy_partition_max_error',f'{np.max(abs(D@full+S@full-full)):.9g}')
root=Path(__file__).resolve().parent
for name in ('lambert','roughplastic'):
 data=json.loads((root/(name+'.json')).read_text(encoding='utf8'));m=np.array(data['means']); delta=(m[:,1:].sum(axis=1).mean()-m[:,0].mean());se=np.sqrt(np.sum(m.var(axis=0,ddof=1)/len(m)));print(name,'means',*(f'{v:.12g}' for v in m.mean(axis=0)),'difference',f'{delta:.12g}','combined_se',f'{se:.12g}','z',f'{delta/se:.9f}');assert abs(delta)<5*se
j=json.loads((root/'source-summary.json').read_text(encoding='utf8'));print('source_sum_mean_y',f"{j['sum_mean']:.12f}",'all_mean_y',f"{j['all_mean']:.12f}",'relative_difference_percent',f"{j['difference_pct']:+.9f}",'pixel_rmse_over_mean',f"{j['pixel_rmse']:.9f}");assert abs(j['difference_pct'])<3
timing=json.loads((root/'timing.json').read_text(encoding='utf8'));print('time_builtin_mean',f"{np.mean(timing['builtin']):.9f}",'time_debug_mean',f"{np.mean(timing['debug']):.9f}")
print('checks passed')
