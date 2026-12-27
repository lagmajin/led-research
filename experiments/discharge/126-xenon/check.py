"""Analytic paraboloid and finite arc. SI units, deterministic seed."""
from pathlib import Path
import numpy as np

F,R,D=.05,.06,10.
I=2200/(4*np.pi)
rho=.88
def trace(xp,x,y,u,v,dz):
    z=(x*x+y*y)/(4*F)
    a,b,c=x-u,y-v,z-F-dz
    nx,ny=-x/(2*F),-y/(2*F)
    dot=nx*a+ny*b+c
    n2=1+nx*nx+ny*ny
    t=2*dot/n2
    scale=(D-z)/(c-t)
    # return flux density per projected mirror area and coordinates on screen
    return x+(a-t*nx)*scale,y+(b-t*ny)*scale,I*rho*(-dot)/(a*a+b*b+c*c)**1.5

def spectrum():
    # LS-031b upper dashed trace, approximately mW m^-2 nm^-1 at 0.5 m
    w=np.arange(380,781)
    p=np.interp(w,[380,400,430,450,465,475,485,500,550,600,620,650,680,700,720,740,760,780],
                  [18,19.5,20,21,24,31,22,21,20,19,20,18,19,18,20,18,19,18])
    m=np.loadtxt(Path(__file__).resolve().parents[2]/'simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')[20:421,1:]
    m[[0,-1]]*=.5
    xyz=p@m
    return xyz/xyz[1],xyz[:2]/xyz.sum(),683*xyz[1]*.001*.25

if __name__=='__main__':
    print('XYZ xy cd',*spectrum())
    rng=np.random.default_rng(126)
    size=2000000
    r=R*np.sqrt(rng.random(size))
    phi=rng.random(size)*2*np.pi
    x,y=r*np.cos(phi),r*np.sin(phi)
    angle=rng.random(size)*2*np.pi
    q=np.sqrt(rng.random(size))
    exact=I*rho*4*np.pi*R**2/(4*F**2+R**2)
    print('analytic lm and center lx',exact,I*rho/F**2)
    for label,k,dz in [('point',0,0),('arc',1,0),('offset',1,.001)]:
        X,Y,w=trace(np,x,y,k*.00025*q*np.cos(angle),k*.00075*q*np.sin(angle),dz)
        flux=w.mean()*np.pi*R**2
        widths=1000*np.sqrt(np.average([X*X,Y*Y],axis=1,weights=w))
        center=w[X*X+Y*Y<.01**2].sum()*R**2/(size*.01**2)
        print(label,'lm, RMS mm, center10mm lx',flux,widths,center)
        assert np.all(w>0) and abs(flux/exact-1)<.04
        if k==0:
            assert np.max(np.hypot(X-x,Y-y))<1e-13 and abs(flux/exact-1)<.002
            baseline=center
        elif dz==0:
            assert widths[1]>1.5*widths[0] and center<baseline*.8
        else:
            assert center<baseline
        path=Path(__file__).resolve().parents[3]/'renderer/output126'/f'{label}.npy'
        if path.exists():
            im=np.load(path)
            assert im.shape==(1080,1920) and np.isfinite(im).all()
            total=im.sum(dtype=float)*.0005**2
            print('GPU screen lm',total)
            assert abs(total/flux-1)<.005
            ypix,xpix=np.ogrid[:1080,:1920]
            core=im[(xpix-959.5)**2+(ypix-539.5)**2<20**2].mean()
            print('GPU center lx, point estimate error %',core,100*(exact/total-1))
            assert abs(core/center-1)<.03
