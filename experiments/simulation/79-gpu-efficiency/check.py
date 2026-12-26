"""Check a stratification example and print measured renderer summaries; NumPy only."""
from pathlib import Path
import json
import numpy as np
root=Path(__file__).resolve().parent
n=16; trials=200000; rng=np.random.default_rng(790079)
a=rng.random((trials,n)).mean(axis=1)
b=((np.arange(n)+rng.random((trials,n)))/n).mean(axis=1)
theory_a=1/(12*n);theory_b=1/(12*n**3)
assert abs(a.var(ddof=1)/theory_a-1)<.02 and abs(b.var(ddof=1)/theory_b-1)<.02
print('n iid_theory strat_theory iid_empirical strat_empirical ratio_empirical')
print(n,*(f'{v:.12g}' for v in (theory_a,theory_b,a.var(ddof=1),b.var(ddof=1),b.var(ddof=1)/a.var(ddof=1))))
f=json.loads((root/'fhd-summary.json').read_text(encoding='utf8'))
for k in ('independent','multijitter'):
 d=f[k]; print('fhd',k,*(f'{d[z]:.12g}' for z in ('mean','mean_sem','rms','roi_mean','roi_mean_sem','roi_rms','seconds','warm')))
a=f['independent'];b=f['multijitter'];print('ratio_noise_all',f"{b['rms']/a['rms']:.9f}",'ratio_noise_roi',f"{b['roi_rms']/a['roi_rms']:.9f}")
assert abs(a['mean']-b['mean'])<4*np.hypot(a['mean_sem'],b['mean_sem'])
assert abs(a['roi_mean']-b['roi_mean'])<4*np.hypot(a['roi_mean_sem'],b['roi_mean_sem'])
cpu_path=root/'cpu-summary.json'
if cpu_path.exists():
 rows=json.loads(cpu_path.read_text(encoding='utf8'))
 for mode in ('uncached','cached'):
  group=[x for x in rows if x['mode']==mode];v=np.array([x['preprocess'] for x in group]);w=np.array([x['wall'] for x in group]);print('cpu',mode,'preprocess_median',f'{np.median(v):.9f}','wall_median',f'{np.median(w):.9f}')
 assert all(x['hit'] for x in rows if x['mode']=='cached')
 print('cache_preprocess_ratio',f"{np.median([x['preprocess'] for x in rows if x['mode']=='cached'])/np.median([x['preprocess'] for x in rows if x['mode']=='uncached']):.9f}")
gpu=json.loads((root/'gpu-time.json').read_text(encoding='utf8'))
for mode in ('independent','multijitter'): print('gpu_time',mode,'median',f"{np.median(gpu[mode]):.9f}",'mean',f"{np.mean(gpu[mode]):.9f}")
print('gpu_time_mean_ratio',f"{np.mean(gpu['multijitter'])/np.mean(gpu['independent']):.9f}")
image=json.loads((root/'image-summary.json').read_text(encoding='utf8'))
print('image',*(f'{image[z]:.9f}' for z in ('desk_half_rmse_over_mean','filter_roi_raw','filter_roi_filtered','filter_roi_mean_change_pct','sum_vs_direct_mean_pct','sum_vs_direct_roi_rmse_over_mean','protected_bright_max_rgb_difference')))
assert image['filter_roi_filtered']<image['filter_roi_raw'] and image['protected_bright_max_rgb_difference']==0
print('checks passed')
