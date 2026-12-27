"""Indoor GU10 study with switchable measured-profile and physical source models.

Run from repo root. The existing office entry point is left unchanged: its scene
dictionary is augmented at load time. The default projects measured far-field
data; ``--model physical`` traces the filament and ideal reflector without it.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import runpy
import sys
import urllib.request
import zipfile

import numpy as np
import office_realistic  # makes the local Mitsuba installation available
import mitsuba as mi

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'local-data' / 'halogen114'
DATA.mkdir(parents=True, exist_ok=True)


def fetch(name, url, digest):
    path = DATA / name
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, f'Unexpected source: {path}'
    return path


def measured_inputs():
    ldt = fetch('gamma-gu10.ldt', 'https://www.olino.org/wp-content/uploads/2009/02/gamma_35w_gu10_halogen_eulumdat_c0_90degcw.ldt', 'b9f15f65630e8c25573d8c907137216419254c24961cd502da28b2da768076a1')
    archive = fetch('oftp-v2.zip', 'https://www.hdm-stuttgart.de/open-film-tools/english/cinelight_spectra/OFTP_full-sample-package_v2.zip', '0e47c994eca27e32217ba81705efd057b25ff9bf835bdd252540394d9fa30934')
    lines = [x.strip() for x in ldt.read_text().splitlines() if x.strip()]
    assert lines[8] == 'Gamma 35W GU10 Halogen' and int(lines[5]) == 37
    theta = np.array(lines[67:104], dtype=float)
    candela_per_klm = np.array(lines[104:141], dtype=float)
    assert np.allclose(theta, np.arange(0, 90.01, 2.5)) and float(lines[28]) == 138
    with zipfile.ZipFile(archive) as z:
        rows = list(csv.reader(io.StringIO(z.read('Dedolight_TU_v2.csv').decode('utf-8-sig')), delimiter=';'))
    wavelengths = np.asarray(rows[0][1:], dtype=float)
    row = next(r for r in rows if r[0] == 'Dedolight_Aspheric2_TU_L1_3400K_Flood')
    values = np.asarray(row[1:len(wavelengths)+1], dtype=float)
    assert len(wavelengths) == 101 and np.all(np.isfinite(values)) and np.all(values >= 0)
    return theta, candela_per_klm, wavelengths, values


def gamma_chart_spectrum(w):
    from PIL import Image
    chart=fetch('gamma-spectrum.png','https://www.olino.org/wp-content/uploads/2009/02/gamma_35w_gu10_halogen_powerspectrum.png','d7f3784212870fef6b3f05387822a205a9a3ae6df0f0a5e183f350082c2df96a')
    image=np.asarray(Image.open(chart).convert('RGB'))
    points=np.arange(390.,771.,10.); extracted=[]
    for nm in points:
        x=int(round(81+(nm-380)*694/400))
        pixels=np.where(np.all(image[38:383,x-2:x+3]<35,axis=2))[0]+38
        assert len(pixels)>0
        extracted.append((382-float(np.median(pixels)))*.024/344)
    return np.interp(w,points,extracted)


def nist_al_reflectance(w):
    # SRM 2003c, Table 1, 6-degree incidence. Linear interpolation only.
    return np.interp(w,[375,400,450,500,550,600,632.8,650,700,750],
                     [.919,.919,.918,.916,.913,.909,.905,.903,.894,.880])


def reflector_mesh(path, n=64, inner_top=.006):
    # A 50 mm OD, 42 mm aperture, 56 mm long rotational shell based on LDT
    # outside dimensions; the unmeasured internal cone profile is assumed.
    rings = [(.011, .056), (.025, .045), (.025, .001), (.021, 0), (inner_top, .039)]
    vertices = [(r*np.cos(t), r*np.sin(t), z) for r, z in rings for t in np.arange(n)*2*np.pi/n]
    faces = []
    for k in range(len(rings)-1):
        for i in range(n):
            j = (i+1) % n; a=k*n+i; b=k*n+j; c=(k+1)*n+i; d=(k+1)*n+j
            faces.extend([(a,c,b),(b,c,d)])
    with path.open('w', newline='\n') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n')
        for v in vertices: f.write('%g %g %g\n' % v)
        for face in faces: f.write('3 %d %d %d\n' % face)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--width', type=int, default=1920); p.add_argument('--height', type=int, default=1080)
    p.add_argument('--spp', type=int, default=512); p.add_argument('--passes', type=int, default=4)
    p.add_argument('--seed', type=int, default=11401); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--spectrum', choices=('gamma-chart', 'measured', 'blackbody'), default='gamma-chart')
    p.add_argument('--camera', choices=('office','close'), default='office')
    p.add_argument('--model', choices=('measured-profile','physical'), default='measured-profile')
    p.add_argument('--integrator', choices=('path','ptracer'), default='path')
    p.add_argument('--source-lm', type=float, default=157.5, help='physical model emitted filament flux before losses, lm')
    p.add_argument('--inner-top-mm',type=float,default=6.,help='assumed mirror small-end radius, mm')
    p.add_argument('--reflectance',type=float,default=1.,help='assumed gray mirror reflectance')
    p.add_argument('--mirror',choices=('gray','nist-al'),default='gray')
    p.add_argument('--mirror-facets',type=int,default=512,help='assumed number of azimuth mirror facets')
    p.add_argument('--tilt-deg',type=float,default=0.,help='assumed filament rotation about x, degrees')
    p.add_argument('--sampler',choices=('independent','ldsampler','multijitter'),default='independent')
    p.add_argument('--rr-depth',type=int,default=5,help='Russian roulette starts at this path depth')
    p.add_argument('--capsule',action='store_true',help='add assumed thin dielectric capsule')
    p.add_argument('--leads',action='store_true',help='add assumed bent absorbing leads')
    a = p.parse_args()
    if not 2.5<a.inner_top_mm<20 or not 0<a.reflectance<=1 or a.source_lm<=0:p.error('invalid assumed geometry or reflectance')
    if a.mirror_facets<8 or a.mirror_facets>1024 or abs(a.tilt_deg)>15 or a.rr_depth<1:p.error('invalid facet count, filament tilt, or roulette depth')
    theta, intensity, wave, spd = measured_inputs()
    mi.set_variant('cuda_ad_spectral')
    a.output.mkdir(parents=True, exist_ok=True)
    # The spot projects a texture onto a plane at z=1. Cutoff 76° and a
    # one-degree transition are applied explicitly; 76–90° is omitted.
    # Odd resolution gives an exact texel at the optical axis; a 1024² map
    # smears the steep first interval and underestimates the peak.
    size=2049; cutoff=76.; beam=75.
    if a.model=='measured-profile':
        q=(np.arange(size)+.5)/size*2-1
        xx,yy=np.meshgrid(q,q)
        angle=np.rad2deg(np.arctan(np.sqrt(xx*xx+yy*yy)*np.tan(np.deg2rad(cutoff))))
        profile=np.interp(angle,theta,intensity,left=intensity[0],right=0)/intensity[0]
        mi.Bitmap(profile.astype('float32')).write(str(a.output/'distribution.exr'))
    mesh=a.output/'reflector.ply'; reflector_mesh(mesh, n=a.mirror_facets if a.model=='physical' else 64,inner_top=a.inner_top_mm/1000)
    if a.capsule or a.leads:
        import halogen119_geometry
        capsule_mesh=a.output/'capsule.ply';halogen119_geometry.capsule_mesh(capsule_mesh)
    w=np.arange(380.,731.)
    if a.spectrum=='gamma-chart':
        values=gamma_chart_spectrum(w)
    elif a.spectrum=='measured':
        values=np.interp(w,wave,spd)
    else:
        lam=w*1e-9; values=1/(lam**5*np.expm1(1.438776877e-2/(lam*2620)))
    cmf=np.loadtxt(ROOT.parent/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
    V=np.interp(w,cmf[:,0],cmf[:,2]); values=values/np.trapezoid(values*V,w)
    # 312.26364 cd converted by 683 lm/W and renderer's CIE Y normalization.
    # The office is legacy relative-unit content, so exposure and scene lux
    # are not certified even when the direct point-light conversion is used.
    values*=312.26364/683.0/0.009367658735689113
    spectrum={'type':'regular','wavelength_min':380.,'wavelength_max':730.,'values':', '.join(str(float(v)) for v in values)}
    original=mi.load_dict
    def load(obj,*args,**kwargs):
        if isinstance(obj,dict) and obj.get('type')=='scene':
            obj['integrator']['type']=a.integrator
            obj['integrator']['rr_depth']=a.rr_depth
            if a.camera=='office':
                obj['sensor']['to_world']=mi.ScalarTransform4f.look_at(origin=[5.5,19.4,19.65],target=[2.7,21.4,20.1],up=[0,0,1])
            else:
                obj['sensor']['to_world']=mi.ScalarTransform4f.look_at(origin=[2.2,20.46,20.32],target=[2.2,20.5,20.73],up=[0,1,0]);obj['sensor']['fov']=25.
            for key in list(obj):
                if key.startswith('tube') or key=='desk_lamp_emitter':
                    if isinstance(obj[key],dict): obj[key].pop('emitter',None)
            for idx,(x,y) in enumerate([(2.2,20.5),(2.2,22.0),(4.3,20.5),(4.3,22.0)]):
                z=20.70
                reflect={'type':'regular','wavelength_min':380.,'wavelength_max':730.,'values':', '.join(str(float(v)) for v in nist_al_reflectance(w))} if a.mirror=='nist-al' else {'type':'uniform','value':a.reflectance}
                metal={'type':'conductor','material':'none','specular_reflectance':reflect} if a.model=='physical' else {'type':'roughconductor','material':'Al','alpha':.13}
                obj[f'halogen_reflector_{idx}']={'type':'ply','filename':str(mesh.resolve()),'to_world':mi.ScalarTransform4f.translate([x,y,z]),'bsdf':{'type':'twosided','material':metal}}
                if a.model=='physical':
                    obj[f'halogen_back_{idx}']={'type':'disk','to_world':mi.ScalarTransform4f.translate([x,y,z+.039]) @ mi.ScalarTransform4f.scale(a.inner_top_mm/1000),'bsdf':{'type':'twosided','material':{'type':'diffuse','reflectance':{'type':'uniform','value':0}}}}
                if a.capsule or a.leads:
                    halogen119_geometry.add_shapes(obj,mi,capsule_mesh,(x,y,z),capsule=a.capsule,lead=a.leads,prefix=f'fixture{idx}_',tilt_deg=a.tilt_deg)
                # Tiny visible glowing helix: separately added visual energy,
                # not the source of the measured-profile projection.
                for j in range(20):
                    t0=j*2*np.pi/5; t1=(j+1)*2*np.pi/5
                    def rotated_point(t,jj):
                        dy=.002*np.sin(t);dz=.022+jj*.00055-.0275;angle=np.deg2rad(a.tilt_deg)
                        return [x+.002*np.cos(t),y+np.cos(angle)*dy-np.sin(angle)*dz,z+.0275+np.sin(angle)*dy+np.cos(angle)*dz]
                    pos0=rotated_point(t0,j);pos1=rotated_point(t1,j+1)
                    # The complete ideal cylinders add about 0.276 lm per
                    # fixture (0.2% of 138 lm); they are visual proxies, not
                    # a calibrated model of the hot filament's radiance.
                    area=2*np.pi*.00025*20*np.sqrt((2*.002*np.sin(np.pi/5))**2+.00055**2)
                    scale=a.source_lm/(312.26364*np.pi*area) if a.model=='physical' else 3.7
                    glow=dict(spectrum); glow['values']=', '.join(str(float(v*scale)) for v in values)
                    obj[f'filament_{idx}_{j}']={'type':'cylinder','p0':pos0,'p1':pos1,'radius':.00025,'bsdf':{'type':'diffuse','reflectance':{'type':'uniform','value':0}},'emitter':{'type':'area','radiance':glow}}
                if a.model=='measured-profile':
                    obj[f'halogen_spot_{idx}']={'type':'spot','to_world':mi.ScalarTransform4f.look_at(origin=[x,y,z-.002],target=[x,y,z-1],up=[0,1,0]),'cutoff_angle':cutoff,'beam_width':beam,'intensity':spectrum,'texture':{'type':'bitmap','filename':str((a.output/'distribution.exr').resolve()),'raw':True}}
            print('halogen source model',a.model,'spectrum',a.spectrum,'integrator',a.integrator,flush=True)
        return original(obj,*args,**kwargs)
    mi.load_dict=load
    sys.argv=['office_mixed_lighting.py','--lamp','fluorescent','--lights','ceiling','--camera','office','--asset-pbr','--geometry-cache','--cc0-chair','--width',str(a.width),'--height',str(a.height),'--spp',str(a.spp),'--depth','16','--passes',str(a.passes),'--sampler',a.sampler,'--seed',str(a.seed),'--output',str(a.output)]
    runpy.run_path(str(ROOT/'office_mixed_lighting.py'),run_name='__main__')
    source={'gamma-chart':'Gamma GU10 spectrum chart digitized at 10 nm; relative only, absolute scale not validated','measured':'Dedolight Aspheric2 TU L1 3400K Flood; separate product','blackbody':'ideal blackbody 2620K; surrogate'}[a.spectrum]
    (a.output/'halogen114.json').write_text(json.dumps({'spectrum':a.spectrum,'spectrum_source':source,'model':a.model,'integrator':a.integrator,'sampler':a.sampler,'rr_depth':a.rr_depth,'capsule':a.capsule,'leads':a.leads,'source_lm':a.source_lm if a.model=='physical' else None,'profile_source':'OliNo Gamma 35W GU10; measured azimuth average','profile_used_for_emission':a.model=='measured-profile','cutoff_deg':cutoff if a.model=='measured-profile' else None,'transition_start_deg':beam if a.model=='measured-profile' else None,'peak_cd_assuming_138lm':312.26364,'reflector_and_filament':'specular mirror and emissive cylinders; no measured-profile spot' if a.model=='physical' else 'approximate visible geometry; spotlight is separate point emitter','inner_top_radius_mm':a.inner_top_mm,'mirror_facets':a.mirror_facets,'tilt_deg':a.tilt_deg,'mirror':a.mirror,'gray_reflectance':a.reflectance if a.mirror=='gray' else None,'dimensions_mm':{'diameter':50,'length':56,'aperture':42}},indent=2),encoding='utf-8')


if __name__=='__main__': main()
