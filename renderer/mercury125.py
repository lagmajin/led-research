"""Controlled mercury high-bay comparison. Run python renderer/mercury125.py."""
import runpy
import numpy as np
from PIL import Image
import office_realistic as room
from office_realistic import mi
import office_light

data=runpy.run_path(str(room.HERE.parent/'experiments/discharge/125-mercury/check.py'))
out=room.HERE/'output125'
out.mkdir(exist_ok=True)
mi.set_variant('cuda_ad_spectral')
T=mi.ScalarTransform4f
for up in (0,1):
    angle=np.arange(181)*.5
    v=data['intensity'](180-angle if up else angle)
    office_light.register(np.stack([v,v]),f'hg{up}',bool(up),89.)

def shade():
    # Ring profile inspired by DZ001828, lengths assumed.
    rings=[(.245,0),(.245,.025),(.223,.095),(.18,.16),(.108,.22),(.058,.34),(.055,.35)]
    verts=[]
    faces=[]
    for k,(r,z) in enumerate(rings):
        for j in range(96):
            a=j*np.pi/48
            radius=r+(.006 if j%3==1 and 2<=k<=4 else 0)
            verts.append((radius*np.cos(a),radius*np.sin(a),z))
            if k:
                i=k*96+j
                b=k*96+(j+1)%96
                faces.extend([(i-96,b-96,b),(i-96,b,i)])
    path=out/'shade.obj'
    path.write_text(''.join('v %f %f %f\n'%p for p in verts)+
                    ''.join('f %d %d %d\n'%tuple(np.array(p)+1) for p in faces))
    return str(path)

def paint(c):
    return dict(type='diffuse',reflectance=dict(type='rgb',value=c))

def build(i):
    scene=dict(type='scene',integrator=dict(type='path',max_depth=10),
        sensor=dict(type='perspective',to_world=T.look_at(origin=[-3,-7,1.65],
            target=[.45,1,2.55],up=[0,0,1]),fov=77.,
            film=dict(type='hdrfilm',width=1920,height=1080,rfilter=dict(type='box'))))
    def box(pos,size,col):
        scene['box'+str(len(scene))]=dict(type='cube',to_world=T.translate(pos)@T.scale(np.array(size)*.5),bsdf=paint(col))
    steel=[.12,.15,.18]
    wall=[.55,.56,.55]
    box([0,0,-.1],[12,16,.2],[.22,.23,.24])
    box([0,0,5.8],[12,16,.2],wall)
    for x in (-6,6):
        box([x,0,3],[.15,16,6],wall)
    for y in (-8,8):
        box([0,y,3],[12,.15,6],wall)
    for y in range(-6,8,2):
        box([0,y,5.54],[12,.12,.32],steel)
        for x in (-5.8,5.8):
            box([x,y,2.7],[.22,.22,5.4],steel)
    for x in (-4.5,4.5):
        for y in (-2,1,4):
            for dx in (-.75,.75):
                for dy in (-1.44,1.44):
                    box([x+dx,y+dy,1.6],[.08,.08,3.2],steel)
            for k in range(3):
                box([x,y,.24+k],[1.6,2.95,.1],[.65,.21,.04])
                for j in range(3):
                    h=.45+.12*((j+k)%3)
                    box([x,y+j*.91-.91,.29+k+h/2],[1.3,.85,h],[.48,.31,.17])
    for x in (-2.6,2.6):
        box([x,0,.002],[.09,15,.004],[.85,.56,.04])
    for j,c in enumerate([[.7,.02,.015],[.04,.34,.08],[.03,.1,.64],[.7,.7,.7]]):
        x=j*1.08-1.62
        box([x,2,.6],[1,1,1.2],c)
        scene[f'ball{j}']=dict(type='sphere',center=[x,2,1.6],radius=.4,bsdf=paint(c))
    obj=shade()
    p=data['spectrum'](i)[0]
    for j,(x,y) in enumerate([(-1.8,-2),(1.8,-2),(-1.8,3),(1.8,3)]):
        z=4.35
        scene[f'shade{j}']=dict(type='obj',filename=obj,to_world=T.translate([x,y,z]),
            face_normals=True,bsdf=dict(type='twosided',material=paint([.62,.63,.65])))
        scene[f'rod{j}']=dict(type='cylinder',p0=[x,y,z+.35],p1=[x,y,5.7],radius=.012,bsdf=paint(steel))
        for up,r,h,axis in [(0,.245,-.001,318),(1,.055,.351,1)]:
            L=p*22*axis/(np.pi*r*r)
            scene[f'light{j}_{up}']=dict(type='disk',
                to_world=T.translate([x,y,z+h])@T.scale([r,r if up else -r,1 if up else -1]),
                emitter=dict(type=f'hg{up}',nested_emitter=dict(type='area',
                    radiance=dict(type='regular',wavelength_min=380.,wavelength_max=700.,
                                  values=','.join(map(str,L))))))
    return scene

if __name__=='__main__':
    for i,name in enumerate(['clear','deluxe']):
        s=mi.load_dict(build(i))
        office_light.prepare_scene(s)
        rgb=sum(np.array(mi.render(s,spp=128,seed=125+j)) for j in range(16))/16
        assert np.isfinite(rgb).all() and rgb.mean()>0
        print(name,rgb.mean((0,1)),np.percentile(rgb,[10,50,90]),flush=True)
        np.save(out/f'{name}.npy',rgb)
        a=np.maximum(rgb,0)*1750
        im=Image.fromarray(np.uint8(255*(a/(1+a))**(1/2.2)))
        im.save(out/f'{name}.png')
        im.resize((480,270)).save(out/f'{name}-small.png')
