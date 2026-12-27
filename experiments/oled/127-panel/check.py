from pathlib import Path
import numpy as np

# PNNL-25932 Sup1, Fig B5 red trace, Fig 7 right polar plot
bars=[1,2,1,2,3,11,34,47,42,42,41,34,31,43,70,106,121,107,96,96,110,140,176,187,169,138,111,92,76,63,50,39,30,22,18,14,10,8,6,5,4]
cd=[19.2,19.21,19.15,19.02,18.8,18.48,18.08,17.53,16.78,15.46,14.24,12.86,11.34,9.22,7.55,5.83,4.24,2.1,0]
w=np.arange(380,781)
m=np.loadtxt(Path(__file__).resolve().parents[2]/'simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')[20:421,1:]
m[[0,-1]]*=.5
p=np.interp(w,w[::10],bars)
p=p/(683*p@m[:,1])
pivot=683*(p*w)@m[:,1]
def uv(s):
    x,y,z=s@m
    return np.array([4*x,9*y])/(x+15*y+3*z)
def tilt(k):
    return p*(1+k*(w-pivot))
lo,hi=0.,.004
for _ in range(40):
    k=(lo+hi)/2
    if np.linalg.norm(uv(tilt(k))-uv(p))<.0042:
        lo=k
    else:
        hi=k
def intensity(t):
    return np.interp(t,np.arange(0,91,5),cd)
t=np.linspace(0,90,90001)
flux=2*np.pi*np.trapezoid(intensity(t)*np.sin(np.radians(t)),np.radians(t))
profile=intensity(np.arange(181)/2)*65/flux
if __name__=='__main__':
    tri=p@m
    print('xy',tri[:2]/tri.sum(),'LER',1/np.trapezoid(p),'flux lm',flux,'I0',profile[0])
    print('pivot, k',pivot,k)
    assert abs(flux/65-1)<.15 and np.max(abs(tri[:2]/tri.sum()-[.4527,.418]))<.01
    for deg in [0,45,75,90]:
        a=tilt(k*np.sin(np.radians(deg))**2)
        print(deg,uv(a),np.linalg.norm(uv(a)-uv(p)),683*a@m[:,1])
        assert a.min()>0 and abs(683*a@m[:,1]-1)<1e-10
    u=np.linspace(-1,1,1001)
    M=(1-.112*(u[:,None]**2+u**2)/2)/(1-.112/3)
    print('mean,range',np.trapezoid(np.trapezoid(M,u),u)/4,1-M.min()/M.max())
    assert abs(M.mean()-1)<.001 and abs(1-M.min()/M.max()-.112)<1e-10
    # edge z=.25, panel z=1.1, receiver z=0
    for L in [.03,.45]:
        edge=.25
        width=L*edge/(1.1-edge)
        hit=np.array([0,.5,1])*width-width/2
        samples=(u*L/2)[:,None]
        visible=((1-edge/1.1)*hit+samples*edge/1.1>0).mean(0)
        print(L,'penumbra mm',1000*width,visible)
        assert np.max(abs(visible-[0,.5,1]))<.002
    out=Path(__file__).resolve().parents[3]/'renderer/output127'
    for name in ('small','uniform','angle','oled'):
        if not (out/f'{name}.npy').exists():
            continue
        im=np.load(out/f'{name}.npy')
        assert im.shape==(1080,1920,3) and np.isfinite(im).all()
        Y=im@[.2126,.7152,.0722]
        row=Y[815:820,980:1120].mean(0)
        lo,hi=row[:20].mean(),row[-20:].mean()
        transition=np.argmax(row[None,:]>(lo+np.array([.1,.9])[:,None]*(hi-lo)),axis=1)
        width=np.diff(transition).item()
        print(name,'10-90 px',width)
        assert 0<width<15 if name=='small' else 40<width<100
        if name!='small':
            a=im[92:99,620:660].mean((0,1))
            ratio=Y[92:99,620:660].mean()/Y[92:99,552:566].mean()
            print('center/side Y',ratio,'R/B',a[0]/a[2])
