from pathlib import Path
import runpy,sys
root=Path(__file__).resolve().parents[3];renderer=root/'renderer';sys.path.insert(0,str(renderer))
def run(name):
 sys.argv=[str(renderer/name)];runpy.run_path(str(renderer/name),run_name='__main__')
run('check_reciprocity_wide.py')
if all((renderer/'local-data'/name).exists() for name in ('isfh-spectral-full.csv','isfh-am15g.csv','astmg173.csv')):run('check_spectral_consistency.py')
else:print('source cross-check skipped: run renderer/fetch_isfh_comparison.py')
if all((renderer/'output-bounce-study-96'/str(seed)/'depth_xyz.npy').exists() for seed in (651,652,653,654)):run('check_convergence_96.py')
else:print('CPU depth study skipped: run renderer/check_convergence_96.py --run')
if all((renderer/name/'tail_xyz.npy').exists() for name in ('output-fhd-tail96-seed670','output-fhd-tail96-seed671')):run('check_fhd96_tail.py')
else:print('FHD tail study skipped: render with --save-tail')
if all((renderer/name/'room_xyz.npy').exists() for name in ('output-fhd96-2048-seed650','output-fhd96-2048-seed651','output-fhd96-4096-seed650','output-fhd96-4096-seed651')):run('check_fhd96_noise.py')
else:print('FHD noise study skipped: render the four independent images')
if (renderer/'output-gpu-depth96-check/tail_xyz.npy').exists() and (renderer/'output-gpu-depth48-check/room_xyz.npy').exists():run('check_gpu_tail.py')
else:print('GPU tail numeric check skipped: run renderer/check_gpu_tail.py --run')
if (renderer/'output-gpu-buffer-check/no-tail/room_xyz.npy').exists() and (renderer/'output-gpu-buffer-check/tail/room_xyz.npy').exists():run('check_gpu_buffer.py')
else:print('GPU buffer check skipped: run renderer/check_gpu_buffer.py --run')
