"""Build signed spectral contribution cubes and a local FHD inspection page.

Run after the nine component/depth renders. Raw values are linear band integrals;
the PNG previews alone clip negatives and apply a common logarithmic display map.
"""
import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'output112-spectral-view'
SOURCES = ('sodium', 'led', 'environment')
STAGES = ('direct', 'single', 'multi', 'all')
H, W, C = 1080, 1920, 39
BAND_INFO = json.loads((ROOT / 'output110-spectral-fhd' / 'spectral-bands.json').read_text())
NAMES = BAND_INFO['channels']
AREAS = np.array([BAND_INFO['bands'][n]['area_nm'] for n in NAMES], dtype=np.float32)
# Fixed reference from the previous high-sample mixed-light image. This is a
# display scale only, never a calibration or a change to the saved radiance.
SCALE = 0.0038549540331587265


def open_passes(source, depth):
    folder = ROOT / f'output112-{source}-{depth}'
    bands = json.loads((folder / 'spectral-bands.json').read_text())
    assert bands['channels'] == NAMES
    return [np.load(folder / f'pass-{seed}.npy', mmap_mode='r') for seed in range(16001, 16005)]


def create_cubes():
    for source in SOURCES:
        inputs = {d: open_passes(source, d) for d in (1, 2, 16)}
        dest = {s: np.lib.format.open_memmap(OUT / f'{source}__{s}.npy', mode='w+', dtype='float32', shape=(H, W, C)) for s in STAGES}
        for y in range(0, H, 20):
            means = {d: sum(np.asarray(a[y:y+20], dtype=np.float64) for a in passes) / 4 for d, passes in inputs.items()}
            dest['direct'][y:y+20] = means[1]
            dest['single'][y:y+20] = means[2] - means[1]
            dest['multi'][y:y+20] = means[16] - means[2]
            dest['all'][y:y+20] = means[16]
        del dest
        print('cubes:', source, flush=True)
    for stage in STAGES:
        inp = [np.load(OUT / f'{source}__{stage}.npy', mmap_mode='r') for source in SOURCES]
        out = np.lib.format.open_memmap(OUT / f'all__{stage}.npy', mode='w+', dtype='float32', shape=(H, W, C))
        for y in range(0, H, 20):
            out[y:y+20] = sum(np.asarray(a[y:y+20], dtype=np.float64) for a in inp)
        del out
        print('combined:', stage, flush=True)


def previews():
    groups = [f'{s}__{t}' for s in ('all', *SOURCES) for t in STAGES]
    probe = np.empty((len(groups), 54, 96, C), dtype='<f4')
    negative = {}
    for g, group in enumerate(groups):
        cube = np.load(OUT / f'{group}.npy', mmap_mode='r')
        if group == 'all__all':
            from tube_hdr import pixels
            xyz = np.asarray(cube[:, :, [NAMES.index('xyz' + k) for k in 'XYZ']], dtype='float32') * 0.009367658735689113
            matrix = np.array([[3.240479, -1.537150, -.498535], [-.969256, 1.875991, .041556], [.055648, -.204043, 1.057311]], dtype='float32')
            Image.fromarray(pixels(xyz @ matrix.T, 800)).save(OUT / 'all-rgb.png')
        nneg = 0
        packed = [np.zeros((H, W, 3), np.uint8) for _ in range(12)]
        for y in range(0, H, 20):
            strip = np.asarray(cube[y:y+20])
            probe[g, y//20] = strip.reshape(20, 96, 20, C).mean(axis=(0, 2), dtype=np.float64)
            nneg += int(np.count_nonzero(strip < 0))
            for i in range(34):
                v = np.maximum(strip[:, :, i], 0) / (AREAS[i] * SCALE)
                packed[i//3][y:y+20, :, i%3] = np.uint8(np.clip(np.log1p(60*v)/np.log(61), 0, 1)*255 + .5)
        negative[group] = nneg / (H*W*C)
        for i, image in enumerate(packed):
            Image.fromarray(image).save(OUT / f'{group}-p{i}.png', compress_level=1)
        print('preview:', group, 'negative fraction', negative[group], flush=True)
    return groups, probe, negative


def validate():
    reference = [np.load(ROOT / 'output110-spectral-fhd' / f'pass-{s}.npy', mmap_mode='r') for s in range(16001, 16005)]
    combined = np.load(OUT / 'all__all.npy', mmap_mode='r')
    numerator = np.zeros(C, dtype=np.float64)
    denominator = np.zeros(C, dtype=np.float64)
    max_abs = 0.0
    for y in range(0, H, 20):
        ref = sum(np.asarray(a[y:y+20], dtype=np.float64) for a in reference) / 4
        delta = np.asarray(combined[y:y+20], dtype=np.float64) - ref
        numerator += np.sum(delta*delta, axis=(0, 1))
        denominator += np.sum(ref*ref, axis=(0, 1))
        max_abs = max(max_abs, float(np.max(np.abs(delta))))
    relative = np.sqrt(np.sum(numerator)/np.sum(denominator))
    print('FHD source closure relative RMS', relative, 'max absolute', max_abs, flush=True)
    assert relative < 1e-5, 'Source sum differs from same-seed full render'
    return {'relative_rms': float(relative), 'max_abs': max_abs,
            'relative_rms_per_channel': dict(zip(NAMES, np.sqrt(numerator / np.maximum(denominator, 1e-300)).tolist()))}


def main():
    OUT.mkdir(exist_ok=True)
    create_cubes()
    validation = validate()
    groups, probe, negative = previews()
    metadata = {'groups': groups, 'names': NAMES, 'areas_nm': AREAS.tolist(),
                'scale_per_nm': SCALE, 'negative_fraction': negative, 'validation': validation,
                'probe_shape': list(probe.shape), 'probe_base64': base64.b64encode(probe.tobytes()).decode('ascii')}
    (OUT / 'data.js').write_text('window.DATA112=' + json.dumps(metadata, separators=(',', ':')) + ';', encoding='utf-8')
    (OUT / 'index.html').write_text((ROOT / 'spectral112_view.html').read_text(encoding='utf-8'), encoding='utf-8')
    (OUT / 'validation.json').write_text(json.dumps(validation, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
