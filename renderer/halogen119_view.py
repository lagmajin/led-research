"""Compare equal-spp FHD passes; denoising is for viewing, never metrics."""
from pathlib import Path
import json
import numpy as np
import office_realistic
import mitsuba as mi
from eye import encode, write_png

mi.set_variant('cuda_ad_spectral')
out=Path('renderer/output119-final');out.mkdir(exist_ok=True)
new=[Path('renderer/output119-first')/f'pass-{s}.npy' for s in range(11921,11929)]+[Path('renderer/output119-extra')/f'pass-{s}.npy' for s in range(11929,11937)]
old=[Path('renderer/output118-rr3')/f'pass-{s}.npy' for s in range(11841,11849)]+[Path('renderer/output118-rr3-extra')/f'pass-{s}.npy' for s in range(11849,11857)]
for directory,expected in [('output119-first',True),('output119-extra',True),('output118-rr3',False),('output118-rr3-extra',False)]:
    root=Path('renderer')/directory;meta=json.loads((root/'halogen114.json').read_text());profile=json.loads((root/'profile.json').read_text())
    assert meta.get('capsule',False)==expected and meta.get('leads',False)==expected
    assert meta['rr_depth']==3 and abs(meta['source_lm']-234.92463621319428)<1e-9
    assert profile['width']==1920 and profile['height']==1080 and profile['spp']==1024
def load(paths):
    images=[np.load(p) for p in paths]
    assert len(images)==16 and all(i.shape==(1080,1920,3) for i in images)
    return images
def avg(x): return np.mean(np.stack(x),axis=0,dtype=np.float64).astype('float32')
def display(name,image,denoise=False):
    if denoise:
        d=mi.OptixDenoiser(input_size=mi.ScalarVector2u(1920,1080))
        image=np.asarray(d(mi.Bitmap(np.maximum(image,0)*20))).astype('float32')/20
    write_png(out/name,encode(np.maximum(image,0),20.))
old=load(old);new=load(new);oldmean=avg(old);newmean=avg(new)
np.save(out/'baseline-linear.npy',oldmean);np.save(out/'new-linear.npy',newmean)
for name,im,den in [('baseline-raw.png',oldmean,False),('baseline-denoised.png',oldmean,True),('new-raw.png',newmean,False),('new-denoised.png',newmean,True),('new-8192-raw.png',avg(new[:8]),False)]:display(name,im,den)
groups=[avg(new[i:i+4]) for i in range(0,16,4)]
y=np.einsum('ijk,k->ij',newmean,np.array([.2126,.7152,.0722]));mask=(y>1e-5)&(y<.02)
noise8=np.sqrt(np.mean((((groups[0]-groups[1])**2+(groups[2]-groups[3])**2)/8)[mask]))
noise16=np.sqrt(np.mean(((((groups[0]+groups[1])-(groups[2]+groups[3]))/2)**2/4)[mask]))
metrics={'per_pass_spp':1024,'passes':16,'mask_pixels':int(mask.sum()),'noise_8192_linear_rgb_rms_proxy':float(noise8),'noise_16384_linear_rgb_rms_proxy':float(noise16),'ratio_16384_to_8192':float(noise16/noise8),'warning':'Noise proxies are independent split differences; their ratio is not a physical accuracy measurement. OptiX images are display only.'}
(out/'noise.json').write_text(json.dumps(metrics,indent=2),encoding='utf8');print(json.dumps(metrics))
