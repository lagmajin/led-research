"""Downward OLED panel, colour and shadow test. Run from repo root."""
import runpy
import numpy as np
from PIL import Image
import office_realistic as room
from office_realistic import mi
import office_light
mi.set_variant('cuda_ad_spectral')
T=mi.ScalarTransform4f
data=runpy.run_path(str(room.HERE.parent/'experiments/oled/127-panel/check.py'))
out=room.HERE/'output127'
out.mkdir(exist_ok=True)
def angular(w,uv,wl):
    return 1+data['k']*(wl-data['pivot'])*(1-w.z*w.z)

def modulation(w,uv,wl):
    r2=((2*uv.x-1)**2+(2*uv.y-1)**2)*.5
    return ((1-.112*r2)/(1-.112/3))*angular(w,uv,wl)

def build(mode):
    scene=dict(type='scene',integrator=dict(type='path',max_depth=10),
        sensor=dict(type='perspective',to_world=T.look_at(origin=[1.22,-2.48,1.38],
            target=[0,0,1.16],up=[0,0,1]),fov=58.,
            film=dict(type='hdrfilm',width=1920,height=1080,rfilter=dict(type='box'))))
    def mat(c,gloss=False):
        rgb=dict(type='rgb',value=c)
        if gloss:
            return dict(type='roughplastic',alpha=.12,diffuse_reflectance=rgb)
        return dict(type='diffuse',reflectance=rgb)
    def box(pos,size,c,angle=0,gloss=False):
        scene['box'+str(len(scene))]=dict(type='cube',to_world=T.translate(pos)@T.rotate([0,0,1],angle)@T.scale(np.array(size)*.5),bsdf=mat(c,gloss))
    def rod(a,b,r,c):
        scene['rod'+str(len(scene))]=dict(type='cylinder',p0=a,p1=b,radius=r,bsdf=mat(c,True))
    wall=[.62,.64,.63]
    wood=[.36,.16,.065]
    dark=[.035,.046,.05]
    ivory=[.77,.76,.69]
    box([0,0,-.05],[6,7,.1],wood)
    box([0,0,3],[6,7,.1],wall)
    for x in [-2,2]:
        box([x,0,1.5],[.1,7,3],wall)
    for y in [-3,1.26]:
        box([0,y,1.5],[5,.1,3],wall)
    for j in range(19):
        box([-1.86+j*.064,1.17,1.47],[.045,.075,2.94],wood)
    box([.38,1.18,1.46],[1.16,.045,.86],dark)
    box([.38,1.15,1.46],[1.12,.02,.82],ivory)
    for j,col in enumerate([[.04,.16,.19],[.68,.23,.11],[.66,.48,.22]]):
        box([.06+j*.32,1.134,1.46],[.30,.01,.60-j*.115],col)
    box([0,0,.70],[2.52,1.22,.08],wood)
    box([0,0,.745],[2.50,1.20,.01],wall)
    for x in [-1.08,1.08]:
        for y in [-.47,.47]:
            box([x,y,.33],[.07,.07,.66],dark)
    for j,c in enumerate([dark,wood,ivory]):
        box([-.75,.18,.776+.052*j],[.39,.29,.052],c,6-4*j)
    for j,c in enumerate([[.64,.055,.022],[.065,.31,.27],[.82,.53,.09]]):
        scene[f'sphere{j}']=dict(type='sphere',center=[-.30+.36*j,.22,.89],radius=.14,bsdf=mat(c,True))
    box([.015,-.18,.875],[.13,.13,.25],ivory,15)
    box([.71,.13,.95],[.14,.14,.40],dark,15)
    for j,c in enumerate([[.50,.03,.02],[.02,.18,.05],[.025,.07,.42],ivory]):
        box([-.82+.15*j,-.34,.755],[.14,.18,.01],c)
    L,H=(.03,.03) if mode=='small' else (.45,.25)
    x,y,z=-.43,-.24,1.85
    box([x,y,z+.014],[L+.02,H+.02,.026],dark)
    for side in (-1,1):
        a=x+side*.4*L
        rod([a,y,z+.026],[a,y,2.96],.003,dark)
    profile=data['profile']
    spec=data['p']*profile[0]/(L*H)
    scene['panel']=dict(type='rectangle',to_world=T.translate([x,y,z])@T.scale([L/2,-H/2,-1]),
        emitter=dict(type={'oled':'oled','angle':'panel127_angle'}.get(mode,'panel127_base'),
            nested_emitter=dict(type='area',radiance=dict(type='regular',wavelength_min=380.,
                wavelength_max=780.,values=','.join(map(str,spec))))))
    return scene

if __name__=='__main__':
    import sys
    profile=np.stack([data['profile']]*2)
    office_light.register(profile,'panel127_base')
    office_light.register(profile,'oled',modulation=modulation)
    office_light.register(profile,'panel127_angle',modulation=angular)
    for mode in (sys.argv[1:] or ['small','uniform','angle','oled']):
        s=mi.load_dict(build(mode))
        office_light.prepare_scene(s)
        im=sum(np.array(mi.render(s,spp=128,seed=127+j)) for j in range(8))/8
        assert np.isfinite(im).all() and im.mean()>0
        print(mode,np.percentile(im,[10,50,90,99]),flush=True)
        np.save(out/f'{mode}.npy',im)
        a=np.maximum(im,0)*12000
        img=Image.fromarray(np.uint8(255*(a/(1+a))**(1/2.2)))
        img.save(out/f'{mode}.png')
        img.resize((512,288)).save(out/f'{mode}-small.png')

        if mode!='small':
            crop=np.maximum(im[58:130,450:840],0)*170
            Image.fromarray(np.uint8(255*np.clip(crop,0,1)**(1/2.2))).resize((1170,216)).save(out/f'{mode}-panel.png')
