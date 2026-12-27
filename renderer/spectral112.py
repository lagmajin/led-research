"""Keep all emitters and occluders while selecting their emitted radiance."""
def apply(scene, component, depth):
    if component not in ('all','sodium','led','environment'):
        raise ValueError('unknown source')
    if depth not in (1,2,16):
        raise ValueError('depth must be 1, 2, or 16')
    scene['integrator']['max_depth']=depth
    for n,label in ((0,'sodium'),(1,'led')):
        if component not in ('all',label):
            scene[f'face108_{n}']['emitter']['nested_emitter']['radiance']={'type':'uniform','value':0.0}
    if component not in ('all','environment'):
        scene['nightfill']['scale']=0.
    print('spectral component',component,'max path depth',depth,flush=True)
