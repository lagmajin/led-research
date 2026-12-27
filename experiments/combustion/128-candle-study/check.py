"""Axisymmetric, non-isothermal absorbing candle model. SI, spectral units per nm.
NumPy reference, also called with CuPy arrays by the optional image generator.
"""
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
R,H=.0055,.016
W=np.arange(360.,831.)
table=np.loadtxt(ROOT/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
assert np.array_equal(table[:,0],W)
CIE=table[:,1:].copy()
CIE[[0,-1]]*=.5
K1,K2=1.1910429723971884e-16,1.4387768775039338e-2
NODES=np.array([385.,530.,775.])
CH_CENTER,CH_SIGMA=431.,5.
CH_STRENGTH=1.6  # assumed peak spectral emissivity in W/(m^3 sr nm)
def planck(w,T,xp=np):
    """Spectral radiance in W/(m^2 sr nm)."""
    m=w*1e-9
    return (1e-9*K1/m**5)/xp.expm1(K2/(m*T))

def profile(r,z,xp=np,model='soot'):
    """Radial and vertical coordinates in metres. An assumed steady, still-air field."""
    q=xp.clip(z/(2*H),0.,1.)
    width=R*xp.sqrt(4*q*(1-q))*(1.00-.62*q)
    u=r/xp.maximum(width,1e-7)
    front=xp.exp(-((u-.86)/.21)**2)
    gap=xp.clip((.56-q)/.38,0.,1.)
    gap=gap*gap*(3-2*gap)
    # Soot concentration drops near the tip and in the cold vapour pocket.
    soot=xp.exp(-((q-.52)/.305)**2)*xp.exp(-(xp.minimum(u,2.)/.84)**6)
    soot*=xp.exp(-gap**2*(xp.maximum(0.,.71-u)/.21)**2)*xp.clip((q-.095)/.16,0.,1.)
    temp=1590+375*front-535*gap*xp.maximum(0.,1-u)-178*((q-.53)/.5)**2
    if model=='zoned':
        # Distinguish a cool, fuel-rich pocket from the soot sheet.
        # No fit to the reference photographs or to a particular wick.
        f=xp.clip((q-.164-.113*xp.maximum(0.,1-u/.95))/.173,0.,1.)
        soot*=f*f*(3.-2.*f)
        start=xp.clip((q-.395)/.18,0,1)
        soot*=1.-.85*xp.exp(-(u/.41)**2)*(1.-start*start*(3-2*start))
        temp-=xp.maximum(0.,.43-q)**2*1020
    # Simplified black wick. Absorption here is spectrally neutral.
    wick=(r<.00083)&(z<.0069)&(z>0)
    return temp,soot*54.,wick

def wick_hit(b,v,angle,xp=np):
    """Line intersection with the opaque axial wick, in scaled coordinates."""
    c=xp.cos(angle)
    s=xp.sin(angle)
    half=xp.sqrt(xp.maximum(0.,1-b*b-v*v))
    # Restrict the line to z <= wick top, then minimize transverse radius.
    cap=(.0069/H-1-v*c)/xp.where(xp.abs(s)>1e-10,s,1.)
    lo=xp.where(s< -1e-10,xp.maximum(-half,cap),-half)
    hi=xp.where(s>1e-10,xp.minimum(half,cap),half)
    q=xp.minimum(hi,xp.maximum(lo,v*s/xp.maximum(c,1e-12)))
    return (lo<=hi)&(1+v*c+q*s<=.0069/H+1e-6)&((q*c-v*s)**2+b*b<(.00083/R)**2)

def field(b,v,angle,n=128,xp=np,branch='auto',model='soot'):
    """Impact b and elevation v in unit sphere, viewing angle in *scaled* space."""
    c,s=xp.cos(angle)[...,None],xp.sin(angle)[...,None]
    b,v=b[...,None],v[...,None]
    h=xp.sqrt(xp.maximum(0.,1-b*b-v*v))
    end=-h
    blocked=wick_hit(b[...,0],v[...,0],angle,xp)
    if branch!='full':
        # From the observer, t decreases. Intersect z<=wick top and the infinite tube.
        delta=xp.sqrt(xp.maximum(0.,(.00083/R)**2-b*b))
        outer=(delta+v*s)/xp.maximum(c,1e-8)
        roof=xp.where(s>1e-8,(.0069/H-1-v*c)/xp.maximum(s,1e-8),h)
        cut=xp.clip(xp.minimum(outer,roof),-h,h)
        end=cut if branch=='cut' else xp.where(blocked[...,None],cut,-h)
    t=h-(h-end)*(xp.arange(n,dtype=b.dtype)+.5)/n
    r=R*xp.sqrt((t*c-v*s)**2+b*b)
    z=H*(1+t*s+v*c)
    ds=(h-end)*xp.sqrt((R*c)**2+(H*s)**2)/n
    T,a,_=profile(r,z,xp,model)
    dt=a*ds
    data=T,dt,xp.cumsum(dt,axis=-1)-dt,blocked,dt.sum(axis=-1)
    if model=='soot':
        return data
    assert model=='zoned'
    q=xp.clip(z/(2*H),0.,1.)
    width=R*xp.sqrt(4*q*(1-q))*(1.00-.62*q)
    u=r/xp.maximum(width,1e-7)
    # CH* sensitivity function, not a measured absolute emission strength.
    layer=xp.exp(-((q-.18)/.123)**2-((u-.912)/.098)**2)*xp.clip((q-.037)/.08,0.,1.)
    # End cap / char on the upper part of an opaque wick.
    z0=H*(1.+end[...,0]*s[...,0]+v[...,0]*c[...,0])
    wickT=670.+570.*xp.clip((z0-.0048)/.0021,0.,1.)**2
    return data+(CH_STRENGTH*layer*ds,wickT)

def line(data,w,xp=np):
    dt=data[1]*(550./w)
    source=xp.exp(-.5*((w-CH_CENTER)/CH_SIGMA)**2)
    # Emission j ds; this term remains nonzero even when there is no soot.
    average=xp.where(dt<1e-6,1.-dt*.5,-xp.expm1(-dt)/xp.maximum(dt,1e-20))
    return source*xp.sum(data[5]*average*xp.exp(-data[2]*(550./w)),axis=-1)

def integrate(data,w,thin=False,xp=np):
    T,dt,pre=data[:3]
    factor=550./w
    src=planck(w,T,xp)
    if thin:
        return xp.sum(src*dt*factor,axis=-1)
    return xp.sum(src*xp.exp(-pre*factor)*(-xp.expm1(-dt*factor)),axis=-1)

def trace(b,v,a,n=128,xp=np,branch="auto",model="soot"):
    data=field(b,v,a,n,xp,branch,model)
    values=[]
    for l in NODES:
        val=integrate(data,float(l),xp=xp)
        values.append(val)
    values.append(xp.exp(-data[4]) if branch!="auto" else xp.where(data[3],0.,xp.exp(-data[4])))
    if model=='zoned':
        values.append(line(data,CH_CENTER,xp))
        if branch=='auto':
            # These two are derived per ray at render time (no extra GPU texture).
            values.extend([data[6],xp.where(data[3],xp.exp(-data[4]),0.)])
    return xp.stack(values,axis=-1)

def weights(w):
    h=1000./NODES
    x=1000./w
    return [((x-h[i-1])*(x-h[i-2]))/((h[i]-h[i-1])*(h[i]-h[i-2])) for i in range(3)]

def recover(lut,w,include_line=True):
    # Interpolate log(L_lambda * lambda^6) in 1/lambda.
    logs=np.log(np.maximum(lut[...,:3],1e-28)*(NODES/550.)**6)
    cont=np.exp(logs@np.stack(weights(w)))*(550./w)**6
    if lut.shape[-1]==7:
        cont+=planck(w,lut[...,5,None])*lut[...,6,None]**(550./w)
    if lut.shape[-1]>=5 and include_line:
        cont+=lut[...,4,None]*np.exp(-.5*((w-CH_CENTER)/CH_SIGMA)**2)
    return cont

def xyz(spec):
    return (683*spec)@CIE

def intensity(angle,n=128,side=128,model='soot',include_line=True):
    u=(np.arange(side)+.5)*2/side-1
    b,v=np.meshgrid(u,u)
    a=np.arctan2(np.sin(angle)/H,np.cos(angle)/R)
    area=np.pi*R*np.hypot(R*np.sin(angle),H*np.cos(angle))
    total=np.zeros(3)
    for i in range(0,side,8):
        L=trace(b[i:i+8],v[i:i+8],np.asarray(a),n,model=model)
        total+=xyz(recover(L,W,include_line)).sum(axis=(0,1))
    return total*area*4/(np.pi*side**2)

def zoned_validation(b,v,a):
    # Same rays for comparing the continuum-only reconstruction and the line.
    lut=trace(b,v,a,256,model='zoned')
    data=field(b,v,a,256,model='zoned')
    def eval_w(l):
        char=np.where(data[3],planck(l,data[6])*np.exp(-data[4]*(550./l)),0.)
        return integrate(data,l)+char+(line(data,l) if abs(l-CH_CENTER)<=50 else 0.)
    spec=np.stack([eval_w(l) for l in W],axis=-1)
    true=xyz(spec)
    mask=true[:,1]>true[:,1].max()*.01
    xy=lambda x:x[mask,:2]/x[mask].sum(axis=1)[:,None]
    print('zoned, rays Y>1% of max',mask.sum())
    joint=lut[:,:5].copy()
    joint[:,:3]+=planck(NODES,lut[:,5,None])*lut[:,6,None]**(550./NODES)
    for tag,val in [('omit CH',recover(lut,W,False)),('include wick in anchors',recover(joint,W)),
                    ('separate char and CH',recover(lut,W))]:
        x=xyz(val)
        dY=abs(x[mask,1]/true[mask,1]-1)
        dxy=np.linalg.norm(xy(x)-xy(true),axis=1)
        band=abs(val[:,71]-spec[:,71])
        print(tag,'Y % median p95 max',*np.percentile(100*dY,[50,95,100]),
              'xy max',dxy.max(),'431nm L1 %',100*band.sum()/spec[:,71].sum())
        if tag=='omit CH':
            assert band.sum()/spec[:,71].sum()>.10 and dxy.max()>.02
        if tag=='include wick in anchors':
            assert dY.max()>.01
    assert dY.max()<.01 and dxy.max()<.002
    assert band.sum()/spec[:,71].sum()<.01
    for model in ('soot','zoned'):
        z=np.linspace(0.,2*H,321)[:,None]
        r=np.linspace(0.,R,200)[None,:]
        k=profile(r,z,model=model)[1]
        peak=z[np.argmax((k*r).sum(axis=1)),0]
        cd=intensity(0,128,96,model)[1]
        print(model,'peak integrated opacity height mm',peak*1e3,'fraction',peak/(2*H),'cd',cd)
        assert .45<peak/(2*H)<.55
    near=np.array([.004,.005,.006,.007,.008,.016])/H-1
    for model in ('soot','zoned'):
        t=trace(near*0,near,np.array(0.),256,model=model)
        print(model,'center Y cd/m2 at 4 5 6 7 8 16 mm',xyz(recover(t,W))[:,1])
    print('zoned no CH cd',intensity(0,128,96,'zoned',False)[1])
    # 471 wavelength tabulation vs anchors. Both count transmittance.
    cells=97*257*129+193*129*65
    for k in [472,4,5]:
        print('LUT channels',k,'bytes',cells*k*4,'saved %',100*(1-k/472))
    # Linear sRGB (D65) and BT.2020 both require signed components.
    M=np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],[.0193339,.1191920,.9503041]])
    wide=np.array([[.627404,.329282,.043314],[.069097,.919540,.011363],[.016391,.088013,.895596]])
    to_xyz=M@np.linalg.inv(wide)
    ch=xyz(np.exp(-.5*((W-CH_CENTER)/CH_SIGMA)**2))
    ch/=ch[1]
    for name,mat in [('sRGB',M),('BT.2020',to_xyz),('XYZ',np.eye(3))]:
        v=np.linalg.solve(mat,ch)
        clamped=np.maximum(v,0)
        print('CH alone, no adaptation',name,v,'clamped Y / Y',mat[1]@clamped)
        if name=='XYZ':
            assert np.all(v>0) and np.isclose(mat[1]@clamped,1.)
        else:
            assert v.min()<0 and mat[1]@clamped>2

def validation():
    rng=np.random.default_rng(128)
    r=np.sqrt(rng.random(512))
    phi=rng.random(512)*2*np.pi
    b,v=r*np.cos(phi),r*np.sin(phi)
    a=rng.uniform(-np.pi/2,np.pi/2,512)
    d=field(b,v,a,256)
    lut=trace(b,v,a,256)
    reference=np.stack([integrate(d,l) for l in W],axis=-1)
    thin=np.stack([integrate(d,l,True) for l in W],axis=-1)
    restored=recover(lut,W)
    true=xyz(reference)
    assert (thin+1e-12>=reference).all()
    assert np.isfinite(restored).all()
    mask=true[:,1]>true[:,1].max()*.01
    print('512 rays, Y>1% of max count',mask.sum())
    for name,spec in [('thin',thin),('3 anchor',restored)]:
        cand=xyz(spec)
        diff=abs(cand[mask,1]/true[mask,1]-1)*100
        xy=lambda x:x[mask,:2]/x[mask].sum(axis=1)[:,None]
        error=np.linalg.norm(xy(cand)-xy(true),axis=-1)
        print(name,'|dY| % median p95 max',*np.percentile(diff,[50,95,100]),
              'xy max',error.max(),'Y sum ratio',cand[:,1].sum()/true[:,1].sum())
    assert np.max(abs(xyz(restored)[mask,1]/true[mask,1]-1))<.004
    assert np.max(abs(xyz(thin)[mask,1]/true[mask,1]-1))>.50
    assert np.allclose(recover(lut,NODES),lut[:,:3],rtol=1e-12,atol=1e-25)
    for m in [32,64,128,256]:
        result=intensity(0,m,96)
        print('horizontal',m,'cd',result[1],'xy',*(result[:2]/result.sum()))
    for angle in [-90,-45,0,45,90]:
        result=intensity(np.radians(angle),128,96)
        print(angle,'cd',result[1],'xy',*(result[:2]/result.sum()))
    # Isothermal analytic slab, no opaque wick.
    dt=np.full(128,.35/128)
    case=(np.full(128,1810.),dt,dt.cumsum()-dt,False)
    for wave in [390.,550.,720.]:
        expected=planck(wave,1810.)*(-np.expm1(-.35*550/wave))
        assert np.isclose(integrate(case,wave),expected,rtol=1e-12,atol=0)
    print('slab ok')
    zoned_validation(b,v,a)

if __name__=='__main__':
    validation()
