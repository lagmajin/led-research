"""Orthographic view of an ideal matte screen. Run with CuPy, NumPy and Pillow."""
from pathlib import Path
import runpy
import cupy as cp
import numpy as np
from PIL import Image

out=Path(__file__).resolve().parent/'output126'
out.mkdir(exist_ok=True)
model=runpy.run_path(str(out.parents[1]/'experiments/discharge/126-xenon/check.py'))
R=model['R']
pitch=.0005
N=2**20
blocks=128
rgb=np.array([[3.2406,-1.5372,-.4986],[-.9689,1.8758,.0415],[.0557,-.204,1.057]])@model['spectrum']()[0]

def render(name,k,dz):
    rng=cp.random.RandomState(126)
    screen=cp.zeros(1080*1920,dtype=cp.float64)
    for _ in range(blocks):
        a,b,c,d=rng.random_sample((4,N))
        r=R*cp.sqrt(a)
        q=k*cp.sqrt(c)
        X,Y,w=model['trace'](cp,r*cp.cos(2*np.pi*b),r*cp.sin(2*np.pi*b),
                             .00025*q*cp.cos(2*np.pi*d),.00075*q*cp.sin(2*np.pi*d),dz)
        x=cp.floor(X/pitch+960).astype(cp.int32)
        y=cp.floor(540-Y/pitch).astype(cp.int32)
        valid=(x>=0)&(x<1920)&(y>=0)&(y<1080)
        screen+=cp.bincount(cp.where(valid,y*1920+x,0),weights=w*valid,minlength=screen.size)
    lux=screen.get().reshape(1080,1920)*(np.pi*R**2/(blocks*N*pitch**2))
    np.save(out/f'{name}.npy',lux)
    v=lux[:,:,None]*rgb/70000
    im=Image.fromarray(np.uint8(np.clip(np.where(v<.0031308,12.92*v,1.055*v**(1/2.4)-.055),0,1)*255+.5))
    im.save(out/f'{name}.png')
    return im.resize((480,270),Image.Resampling.LANCZOS)

if __name__=='__main__':
    panel=Image.new('RGB',(1440,270))
    for j,args in enumerate([('point',0,0),('arc',1,0),('offset',1,.001)]):
        panel.paste(render(*args),(480*j,0))
    panel.save(out/'comparison.png')
