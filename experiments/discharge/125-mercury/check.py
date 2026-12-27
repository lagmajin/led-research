"""Relative reconstruction of OSRAM SYLVANIA 400 W curves and Iwasaki DY000129."""
from pathlib import Path
import numpy as np

# Approximate graph heights. Principal peaks are reassigned to their wavelengths.
bars = np.array([
 [.83,14.08,.55,.46,.37,.55,6.63,.83,.37,.55,11.69,1.2,.37,.28,.28,.28,.46,.37,.28,.28,.28,.37,14.54,.55,.37,.64,14.17,.64,.28,.28,.28,.28,.28,.28,.28,.28,.37,.18,0],
 [.46,4.88,.55,.46,.46,3.96,.74,.37,.46,9.2,.92,.37,.37,.37,.37,.37,.37,.37,.37,.37,.46,12.98,.74,.46,.55,13.34,1.1,.92,2.02,7.18,1.01,.46,.55,.46,.37,.28,.37,2.12,0]])
cd = np.array([318,324,333,337,331,316,284,241,202,162,120,81,49,28,15,8,5,4,2,4,5,5,5,3,4,5,6,7,7,9,12,11,7,4,3,1,1])

def spectrum(i):
    w = np.arange(380,701)
    p = np.zeros_like(w,float)
    peaks = dict(zip(([6,10,22,26],[5,9,21,25,29,37])[i],
                     [404.7,435.8,546.1,578,619,690]))
    for j,v in enumerate(bars[i,:38]):
        center = peaks.get(j,350+(j+.5)*350/38)
        if j==1 or center<380:
            continue
        g = np.exp(-.5*((w-center)/(1.8 if j in peaks else 4))**2)
        p += v*g/g.sum()
    xyz = np.loadtxt(Path(__file__).resolve().parents[2]/'simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')[20:341,1:]
    xyz[[0,-1]] *= .5
    p /= 683*(p@xyz[:,1])
    tri = p@xyz
    return p, (tri/tri.sum())[:2], 683*(p*np.where(w>=610,.8,.05))@xyz[:,1]

def intensity(degrees):
    return np.interp(degrees,np.arange(0,181,5),cd)

if __name__=='__main__':
    for i,ref in enumerate([[.320,.379],[.382,.385]]):
        p,xy,r=spectrum(i)
        print(i,'xy',xy,'delta',xy-ref,'red lm/klm',1000*r)
        assert np.max(abs(xy-ref))<.005
    assert spectrum(1)[2]>spectrum(0)[2]
    for a,b,target in [(0,90,.662),(90,180,.036),(0,89,.662),(91,180,.036)]:
        t=np.linspace(a,b,90001)
        f=2*np.pi*np.trapezoid(intensity(t)*np.sin(np.radians(t)),np.radians(t))/1000
        print(a,b,'efficiency',f,'error pp',100*(f-target))
        assert abs(f-target)<.01
    print('lux at 5 m',22*cd[0]/25)
    images=Path(__file__).resolve().parents[3]/'renderer/output125'
    for name in ('clear','deluxe'):
        path=images/f'{name}.npy'
        if path.exists():
            im=np.load(path,mmap_mode='r')
            assert im.shape==(1080,1920,3)
            def Y(x):
                return (im[760:840,x:x+64]@[.2126,.7152,.0722]).mean()
            print(name,'red / white linear Y',Y(610)/Y(1032))
