"""NumPy-only identity and measured summaries for debug-kernel split."""
from pathlib import Path
import json
import numpy as np
rng=np.random.default_rng(818181);n=24;N=10000
first=rng.normal(size=(n,N));later=rng.normal(size=(n,N));selector=(np.arange(n)==0)[:,None]
legacy=np.where(selector,first,later);split=np.vstack((first[:1],later[1:]));assert np.array_equal(legacy,split)
print('bounces',n,'old_eval_calls',2*n,'new_eval_calls',n,'old_sample_calls',2*n,'new_sample_calls',n,'values_bitwise_equal',np.array_equal(legacy,split))
p=Path(__file__).resolve().parent;d=json.loads((p/'gpu-summary.json').read_text(encoding='utf8'))
for name in ('batch','paired'):
 x=d[name];a=np.mean(x['legacy']);b=np.mean(x['split']);print(name,'old_mean_sec',f'{a:.9f}','new_mean_sec',f'{b:.9f}','ratio',f'{b/a:.9f}','saved_percent',f'{100*(1-b/a):.6f}')
for row in d['image_comparisons']:
 print(row['label'],'rmse',f"{row['rmse']:.12g}",'relative_rmse',f"{row['rel_rmse']:.9f}",'max_abs',f"{row['max_abs']:.12g}");assert row['rel_rmse']<.03
maps=json.loads((p/'map-summary.json').read_text(encoding='utf8'));print('pbr desk_roughness_mean',f"{maps['desk_roughness_mean']:.9f}",'desk_metallic_mean',f"{maps['desk_metallic_mean']:.9f}",'table_roughness_mean',f"{maps['table_roughness_mean']:.9f}")
x=json.loads((p/'pbr-summary.json').read_text(encoding='utf8'));print('pbr matched_previous_mean_y',f"{x['previous_mean_y']:.12f}",'matched_new_mean_y',f"{x['new_mean_y']:.12f}",'change_percent',f"{x['change_percent']:+.9f}",'rms_over_mean',f"{x['rms_over_mean']:.9f}")
x=json.loads((p/'filter-summary.json').read_text(encoding='utf8'))['desk'];print('pbr_denoise roi_raw_rmse_over_mean',f"{x['raw']:.9f}",'roi_filtered_rmse_over_mean',f"{x['filtered']:.9f}",'mean_change_percent',f"{x['mean_change_percent']:+.9f}")
print('checks passed')
