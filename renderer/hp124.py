"""CIE HP1..5 in a common diffuse ceiling fixture, lengths in metres."""
import argparse
from pathlib import Path
import runpy
import numpy as np
import office_realistic as room
from office_realistic import mi
from PIL import Image

def render(ids,spp):
    out = room.HERE/'output124'
    mesh = out/'meshes'
    mesh.mkdir(parents=True,exist_ok=True)
    room.scene_meshes(mesh)
    mi.set_variant('cuda_ad_spectral')
    T = mi.ScalarTransform4f
    scene = dict(type='scene',integrator=dict(type='path',max_depth=12),
        sensor=dict(type='perspective',to_world=T.look_at(origin=[5.5,19.4,19.75],
            target=[1.15,22.,19.4],up=[0,0,1]),fov=65.,
            film=dict(type='hdrfilm',width=1920,height=1080,rfilter=dict(type='box'))))
    for key in 'ceiling chairs couch cupboard desk_legs desk door floor walls monitors frame'.split():
        spec = room.spectrum(room.DATA/f'T70_office_{key}.csv')
        scene[key]=dict(type='ply',filename=str(mesh/f'{key}.ply'),
            bsdf=dict(type='twosided',material=dict(type='diffuse',reflectance=spec)))
    _,_,powers = runpy.run_path(str(room.HERE.parent/'experiments/discharge/124-hp/check.py'))['lamps']()
    for i in ids:
        # Four one-sided 60 cm squares, each 3000 lm
        L = powers[i-1]*3/(np.pi*.36)
        for x in (1.9,4.1):
            for y in (20.2,22.4):
                scene[f'l{int(x*10)}_{int(y*10)}']=dict(type='rectangle',
                    to_world=T.translate([x,y,20.87])@T.scale([.3,-.3,-1]),
                    emitter=dict(type='area',radiance=dict(type='regular',wavelength_min=380.,
                        wavelength_max=780.,values=','.join(map(str,L)))))
        s=mi.load_dict(scene)
        rgb=np.array(mi.render(s,spp=spp,seed=124))
        print(i,rgb.mean((0,1)),flush=True)
        assert np.isfinite(rgb).all() and rgb.mean()>0
        np.save(out/f'hp{i}.npy',rgb)
        a=np.maximum(rgb,0)*145
        Image.fromarray(np.uint8(255*(a/(1+a))**(1/2.2))).save(out/f'hp{i}.png')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--hp',type=int,nargs='+',choices=range(1,6),default=list(range(1,6)))
    p.add_argument('--spp',type=int,default=256)
    args=p.parse_args()
    render(args.hp,args.spp)
