"""Scene-linear sRGB to SDR with luminance shoulder and neutral-axis gamut mapping."""
from pathlib import Path
import argparse
import numpy as np
YCOEFF=np.array([.2126729,.7151522,.0721750]);YCOEFF/=YCOEFF.sum()
def display(rgb,exposure):
 if not np.isfinite(exposure) or exposure<=0: raise ValueError('exposure must be positive and finite')
 x=np.asarray(rgb,dtype=np.float64)
 if not np.isfinite(x).all(): raise ValueError('RGB must be finite')
 y=x@YCOEFF; valid=y>1e-15; neutral=np.maximum(y,0);diff=x-neutral[...,None]
 # Preserve luminance while moving out-of-gamut RGB toward equal-energy neutral.
 limits=np.where(diff<0,neutral[...,None]/np.maximum(-diff,1e-300),np.inf)
 t=np.minimum(1.,np.min(limits,axis=-1));z=neutral[...,None]+t[...,None]*diff;z=np.where(valid[...,None],z,0)
 target=exposure*neutral/(1+exposure*neutral);z=z*np.divide(target,neutral,out=np.zeros_like(target),where=valid)[...,None]
 # SDR upper boundary, again moving chroma toward the luminance-matched neutral.
 diff=z-target[...,None];limits=np.where(diff>0,(1-target[...,None])/np.maximum(diff,1e-300),np.inf);t=np.minimum(1.,np.min(limits,axis=-1));z=target[...,None]+t[...,None]*diff
 return np.clip(z,0,1)
def pixels(rgb,exposure):
 x=display(rgb,exposure); s=np.where(x<=.0031308,12.92*x,1.055*np.power(x,1/2.4)-.055);return np.uint8(np.clip(s*255+.5,0,255))
def main():
 import office_realistic  # supplies the local Mitsuba fallback path
 import mitsuba as mi
 from eye import write_png,encode
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();rgb=np.load(a.input);assert rgb.ndim==3 and rgb.shape[-1]==3 and np.isfinite(rgb).all();a.output.mkdir(parents=True,exist_ok=True)
 mi.Bitmap(np.asarray(rgb,dtype=np.float32)).write(str(a.output/'scene_linear.exr'));read=np.asarray(mi.Bitmap(str(a.output/'scene_linear.exr')));assert np.array_equal(read,np.asarray(rgb,dtype=np.float32))
 yy=rgb@YCOEFF;mask=yy>1e-8
 for exp in (4.,20.):
  out=display(rgb,exp);target=exp*np.maximum(yy,0)/(1+exp*np.maximum(yy,0));err=np.max(np.abs(out@YCOEFF-target));assert err<1e-6;write_png(a.output/f'compressed_{int(exp)}.png',pixels(rgb,exp));write_png(a.output/f'clip_{int(exp)}.png',encode(np.maximum(rgb,0),exp));m=np.zeros(rgb.shape,dtype=np.uint8);m[:,:,0]=np.any(rgb*exp>1,axis=-1)*255;m[:,:,2]=np.any(rgb<0,axis=-1)*255;write_png(a.output/f'gamut_mask_{int(exp)}.png',m);print('exposure',exp,'raw_high_fraction',float(np.mean(np.any(rgb[mask]*exp>1,axis=1))),'rgb_negative_fraction',float(np.mean(np.any(rgb[mask]<0,axis=1))),'mapped_y_max_error',float(err))
 print('scene_linear_EXR_roundtrip_bitwise_equal true','max_Y',float(yy.max()),'min_positive_Y',float(yy[mask].min()),'units relative not calibrated nits')
if __name__=='__main__':main()
