from pathlib import Path
import runpy,sys
root=Path(__file__).resolve().parents[3];renderer=root/'renderer';sys.path.insert(0,str(renderer))
def run(name):
 sys.argv=[str(renderer/name)];runpy.run_path(str(renderer/name),run_name='__main__')
if all((renderer/'local-data'/n).exists() for n in ('isfh-spectral-full.csv','isfh-am15g.csv','astmg173.csv')):
 run('check_broadband_hypotheses.py');run('check_all_materials_consistency.py')
else:print('table diagnostics skipped: run renderer/fetch_isfh_comparison.py')
if (renderer/'local-data/isfh-history-sanitized.json').exists():run('check_isfh_history.py')
else:print('history check skipped: run renderer/fetch_isfh_history.py')
if all((renderer/'output-bounce-study-160'/str(s)/'depth_xyz.npy').exists() for s in (651,652,653,654)):run('check_convergence_160.py')
else:print('CPU depth study skipped: run renderer/check_convergence_160.py --run')
if all((renderer/n/'tail_xyz.npy').exists() for n in ('output-fhd-tail160-seed680','output-fhd-tail160-seed681')):run('check_fhd160_tail.py')
else:print('FHD tail check skipped: render both tail seeds')
if all((renderer/n/'room_xyz.npy').exists() for n in ('output-fhd160-4096-seed650','output-fhd160-4096-seed651','output-fhd160-8192-seed650','output-fhd160-8192-seed651')):run('check_fhd160_noise.py')
else:print('FHD noise check skipped: render four seed/sample combinations')
if (renderer/'output-fhd160-8192-seed650/room_linear.npy').exists():run('check_display_clipping.py')
else:print('clipping check skipped: render 8192-sample FHD')
if all((renderer/('output-gpu-tail160-depth'+str(d))/'room_xyz.npy').exists() for d in (96,160)):run('check_gpu_tail160.py')
else:print('GPU tail rounding check skipped: run renderer/check_gpu_tail160.py --run')
