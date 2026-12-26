"""Summarize paired identical-seed images and timings of the two debug kernels."""
from pathlib import Path
import json
import numpy as np
r=Path(__file__).resolve().parent; rows=[];times={}
for n in ('legacy','split'):
 p=r/f'output-debug81-fhd-{n}';times[n]=json.loads((p/'profile.json').read_text())['render_seconds']
print('batch_3',*(f'{np.mean(times[n]):.9f}' for n in ('legacy','split')),'ratio',f"{np.mean(times['split'])/np.mean(times['legacy']):.9f}")
paired={n:[] for n in ('legacy','split')}
for seed in (1113,1114):
 for n in paired:paired[n].append(json.loads((r/f'output-debug81-pair-{n}-{seed}/profile.json').read_text())['render_seconds'][0])
print('alternating_2',*(f'{np.mean(paired[n]):.9f}' for n in ('legacy','split')),'ratio',f"{np.mean(paired['split'])/np.mean(paired['legacy']):.9f}")
def compare(label,a,b):
 a=np.load(a).astype('float64');b=np.load(b).astype('float64');d=a-b;rr=float(np.sqrt(np.mean(d*d)));den=float(np.mean(np.abs(a)));item={'label':label,'rmse':rr,'rel_rmse':rr/den,'max_abs':float(np.max(abs(d))),'mean_abs':float(np.mean(abs(d))),'mean_reference':den};rows.append(item);print(label,'rmse',f'{rr:.12g}','relative_rmse',f'{rr/den:.9f}','max_abs',f'{item["max_abs"]:.12g}');assert rr/den<.03
for seed in (1110,1111,1112):compare(f'fhd_diffuse_{seed}',r/f'output-debug81-fhd-legacy/pass-{seed}.npy',r/f'output-debug81-fhd-split/pass-{seed}.npy')
for seed in (1113,1114):compare(f'fhd_pair_{seed}',r/f'output-debug81-pair-legacy-{seed}/room_linear.npy',r/f'output-debug81-pair-split-{seed}/room_linear.npy')
for seed in (1120,1121):compare(f'glass_remainder_{seed}',r/f'output-debug81-rem-legacy/pass-{seed}.npy',r/f'output-debug81-rem-split/pass-{seed}.npy')
for name in ('diffuse','remainder'):compare(f'pbr_{name}',r/f'output-debug81-pbr-{name}-legacy/room_linear.npy',r/f'output-debug81-pbr-{name}-split/room_linear.npy')
out={'batch':times,'paired':paired,'image_comparisons':rows};(r/'output-debug81-summary.json').write_text(json.dumps(out,indent=2),encoding='utf8')
