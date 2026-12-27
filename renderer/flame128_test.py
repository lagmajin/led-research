"""Compare GPU evaluation, transmittance and sensor paths against separate references."""
import argparse
from flame128 import mi,dr,ref,folder,R,H,register,flame,generate,LightField
import numpy as np
import office_light

def run(field):
    rng=np.random.default_rng(128)
    r=np.sqrt(rng.random(4096))
    phi=rng.random(len(r))*2*np.pi
    b,v=r*np.cos(phi),r*np.sin(phi)
    a=rng.uniform(-np.pi/2,np.pi/2,len(r))
    x,z=np.cos(a),np.sin(a)
    p=mi.Point3f(-v*z*R,b*R,v*x*H)
    d=dr.normalize(mi.Vector3f(x*R,0.,z*H))
    raw=ref['trace'](b,v,a,256,model=field.model)
    waves=np.array([431. if field.model=='zoned' else 400.,500.,600.,700.])
    sp=mi.Spectrum(*waves.tolist())
    M=np.array(field.emission(p,d,sp)).T
    E=ref['recover'](raw,waves)
    tr=np.array(field.transmission(p,d,sp)).T
    tref=raw[:,3,None]**(550./waves)
    err=abs(M-E)
    print('L1 rel emission per band',err.sum(0)/E.sum(0))
    print('max / peak',err.max(0)/E.max(0))
    print('trans abs mean p99 max',abs(tr-tref).mean(),*np.percentile(abs(tr-tref),[99,100]))
    if field.split:
        assert np.max(err.sum(0)/E.sum(0))<.002
        assert np.max(err.max(0)/E.max(0))<.006 and abs(tr-tref).max()<.001
    else:
        assert abs(tr-tref).max()>.25

def camera(h=512,model='soot',tilt=0.):
    T=mi.ScalarTransform4f
    w=h//2
    # Camera sees 16x32 mm. One pixel covers (0.032/h)^2 m^2.
    pose=T.rotate([0,1,0],tilt)
    base=dict(type='scene',integrator=dict(type='volpath',max_depth=8,rr_depth=6),
            sensor=dict(type='orthographic',near_clip=.001,
                to_world=pose@T.look_at(origin=[0,-.1,H],target=[0,0,H],up=[0,0,1])@T.scale(.008),
                film=dict(type='hdrfilm',width=w,height=h,pixel_format='rgb',rfilter=dict(type='box'))))
    plane=dict(type='rectangle',to_world=T.look_at(origin=[0,.05,H],target=[0,0,H],up=[0,0,1]),
               emitter=dict(type='area',radiance=dict(type='uniform',value=1.)))
    Y=np.array([.2126729,.7151522,.072175])
    images={}
    def make(emit=True):
        return flame([0,0,0],emit,tilt=tilt)
    marginal=make()
    marginal['emitter']['nested_emitter']['radiance']=1.
    for name,props in [('source',dict(light=make())),('scalar',dict(light=marginal)),('white',dict(back=plane)),
                       ('filter',dict(volume=make(False),back=plane)),
                       ('combined',dict(light=make(),back=plane))]:
        s=mi.load_dict(dict(**base,**props))
        office_light.prepare_scene(s)
        im=np.array(mi.render(s,seed=128,spp=256))
        assert np.isfinite(im).all()
        images[name]=im
        np.save(folder/f'path-{model}-{tilt}-{name}.npy',im)
        print(name,im.mean((0,1)),(im@Y).max())
    normalization=np.mean(images['white']@Y)
    intensity=(images['source']@Y).sum()*(.032/h)**2*683*ref['CIE'][:,1].sum()/normalization
    print('image cd',intensity,'white Y',normalization)
    scalar_ratio=(images['scalar']@Y).sum()/(images['source']@Y).sum()
    print('scalar cd',intensity*scalar_ratio,'change %',100*(scalar_ratio-1))
    assert abs(scalar_ratio-1)>.02
    residual=(images['source']+images['filter']-images['combined'])@Y
    print('superposition max/rms',abs(residual).max(),(residual**2).mean()**.5)
    print('center Y transmission',np.mean((images['filter']@Y)[h//2-3:h//2+3,w//2-3:w//2+3])/normalization)
    print('wick',np.mean((images['filter']@Y)[int(h*.88):int(h*.89),w//2-3:w//2+3])/normalization)
    assert np.max(np.abs(images['filter'][int(h*.88):int(h*.89),w//2-3:w//2+3]))<1e-6
    assert abs(residual).max()<5e-6
    assert 0.70 < (images['filter']@Y)[h//2-3:h//2+3,w//2-3:w//2+3].mean()/normalization < .77
    assert abs(intensity/ref['intensity'](0,128,96,model)[1]-1)<.01
    return intensity

def setup_spectra():
    si=mi.SurfaceInteraction3f()
    si.wi=mi.Vector3f(0.,0.,1.)
    si.wavelengths=mi.Spectrum(410.,480.,560.,700.)
    for typ,value in [('scalar',1.),('uniform',dict(type='uniform',value=1.))]:
        obj=mi.load_dict(dict(type='area',radiance=value))
        data=np.asarray(obj.eval(si)).ravel()
        print('unit',typ,data)
        if typ=='uniform':
            assert np.all(data==1)

def receiver(distance=.5):
    """Check NEE by independently recovering axial cd from a small Lambertian patch."""
    T=mi.ScalarTransform4f
    D=distance
    # Floor normal +Y, camera at positive y, looking at (0, -D, H).
    center=[0,-D,H]
    patch=dict(type='rectangle',to_world=T.look_at(origin=center,target=[0,0,H],up=[0,0,1])@T.scale(.05),
               bsdf=dict(type='diffuse',reflectance=.7))
    sensor=dict(type='orthographic',near_clip=.001,
        to_world=T.look_at(origin=[0,-D+.05,H],target=center,up=[0,0,1])@T.scale(.001),
        film=dict(type='hdrfilm',width=64,height=64,rfilter=dict(type='box')))
    values=[]
    for kind in ['path','volpath']:
        scene=mi.load_dict(dict(type='scene',integrator=dict(type=kind,max_depth=3),
                                sensor=sensor,screen=patch,light=flame([0,0,0])))
        office_light.prepare_scene(scene)
        trials=[]
        for seed in range(3):
            rgb=np.array(mi.render(scene,seed=512+seed,spp=256)).mean((0,1),dtype=float)
            L=(rgb@[.2126729,.7151522,.072175])*683*ref['CIE'][:,1].sum()
            trials.append(L*np.pi*D**2/.7)
        print('patch',kind,'m',D,'cd',np.mean(trials),'SE',np.std(trials,ddof=1)/np.sqrt(3))
        values.append(np.mean(trials))
    return np.array(values)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant',default='cuda_ad_spectral')
    parser.add_argument('--model',choices=['soot','zoned'],default='soot')
    parser.add_argument('--unsplit',action='store_true',help='Also test the original single interpolant.')
    args=parser.parse_args()
    mi.set_variant(args.variant)
    if args.unsplit:
        assert args.model=='soot'
        print('single table')
        run(LightField(generate(branch='auto'),split=False))
    print('two tables plus analytic branch')
    f=register(model=args.model)
    run(f)
    setup_spectra()
    axis=camera(model=args.model)
    rotated=camera(model=args.model,tilt=-4.)
    print('rotated/axis',rotated/axis)
    assert abs(rotated/axis-1)<1e-4
    patch=receiver()
    print('ratio',patch/axis)
    assert np.max(abs(patch/axis-1))<.02
