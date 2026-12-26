"""Bake RGL spectral measured BRDF into the existing GPU renderer's table layout.

Requires numpy and Mitsuba 3 (CUDA variant by default). See rgl_data.md.
"""
from pathlib import Path
import argparse
import hashlib
import urllib.request
import numpy as np

NAME = 'laika_ceiling_paint_18_gray'
URL = f'https://d38rqfq1h7iukm.cloudfront.net/media/materials/{NAME}/{NAME}_spec.bsdf'
SHA256 = 'fc9b2fc0bb609ed7c1bb073f210ff0df8e8ec2811844107b633b214e1a23395f'
GI = np.arange(0, 73, 3., dtype=np.float32)
GO = np.arange(0, 67.51, 2.5, dtype=np.float32)
GP = np.arange(0, 181, 5., dtype=np.float32)
WAVE = np.arange(400, 751, 5., dtype=np.float32)


def fetch(path):
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError('downloaded BSDF hash mismatch')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError('local BSDF hash mismatch')


def evaluate(mi, material, ti, to, phi, wavelengths):
    """Returns f_r, not Mitsuba's f_r*cos(theta_o), for vectorized directions."""
    a, b, c = (np.deg2rad(np.asarray(x, dtype=np.float32)) for x in (ti, to, phi))
    si = mi.SurfaceInteraction3f()
    si.wi = mi.Vector3f(mi.Float(np.sin(a)), 0, mi.Float(np.cos(a)))
    wo = mi.Vector3f(mi.Float(np.sin(b)*np.cos(c)),
                     mi.Float(np.sin(b)*np.sin(c)), mi.Float(np.cos(b)))
    si.wavelengths = mi.Spectrum(*[mi.Float(float(w)) for w in wavelengths])
    return np.asarray(material.eval(mi.BSDFContext(), si, wo)) / np.cos(b)[None, :]


def interpolate(table, ti, to, phi, wi):
    coords = (ti / 3, to / 2.5, phi / 5, wi / 5)
    limits = (24, 27, 36, 70)
    low = [np.minimum(np.floor(x).astype(int), n-1) for x, n in zip(coords, limits)]
    frac = [x - l for x, l in zip(coords, low)]
    out = np.zeros_like(ti)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                for d in (0, 1):
                    inds = (a, b, c, d)
                    weight = np.ones_like(out)
                    for f, bit in zip(frac, inds):
                        weight *= f if bit else 1-f
                    out += weight * table[low[0]+a, low[1]+b, low[2]+c, low[3]+d]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bsdf', type=Path, default=Path('renderer/local-data') / (NAME + '_spec.bsdf'))
    p.add_argument('--output', type=Path, default=Path('renderer/local-data/rgl_laika.npz'))
    p.add_argument('--variant', default='cuda_ad_spectral')
    args = p.parse_args()
    fetch(args.bsdf)
    import mitsuba as mi
    mi.set_variant(args.variant)
    material = mi.load_dict({'type': 'measured', 'filename': str(args.bsdf.resolve())})
    ti, to, phi = [x.ravel() for x in np.meshgrid(GI, GO, GP, indexing='ij')]
    result = np.empty((ti.size, len(WAVE)), dtype=np.float32)
    for i in range(0, len(WAVE), 4):
        indices = np.minimum(np.arange(i, i+4), len(WAVE)-1)
        v = evaluate(mi, material, ti, to, phi, WAVE[indices])
        result[:, i:min(i+4, len(WAVE))] = v[:min(4, len(WAVE)-i)].T
    table = result.reshape(len(GI), len(GO), len(GP), len(WAVE))
    assert np.isfinite(table).all() and np.min(table) >= 0

    # Compare quadrilinear table interpolation with the original representation at
    # held-out continuous angles and wavelengths, not independent measurements.
    rng = np.random.default_rng(7801)
    x = [rng.uniform(0, limit, 4096) for limit in (72, 67.5, 180, 350)]
    approx = interpolate(table, *x)
    # A single packet with vector-valued wavelengths performs all queries at once.
    a, b, c = (np.deg2rad(z.astype(np.float32)) for z in x[:3])
    si = mi.SurfaceInteraction3f()
    si.wi = mi.Vector3f(mi.Float(np.sin(a)), 0, mi.Float(np.cos(a)))
    wo = mi.Vector3f(mi.Float(np.sin(b)*np.cos(c)), mi.Float(np.sin(b)*np.sin(c)), mi.Float(np.cos(b)))
    w = mi.Float((400 + x[3]).astype(np.float32))
    si.wavelengths = mi.Spectrum(w, w, w, w)
    reference = np.asarray(material.eval(mi.BSDFContext(), si, wo))[0] / np.cos(b)
    error = approx-reference
    print('samples', len(error), 'mae', np.mean(np.abs(error)), 'p95_abs', np.quantile(np.abs(error), .95),
          'max_abs', np.max(np.abs(error)), 'relative_rmse', np.sqrt(np.mean(error**2)/np.mean(reference**2)))
    assert np.isfinite(reference).all() and np.isfinite(approx).all()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, table=table, wave=WAVE, theta_in=GI, theta_out=GO, phi=GP,
                        source_sha256=SHA256, source_url=URL, variant=args.variant)
    print('saved', args.output, 'shape', table.shape, 'range', float(table.min()), float(table.max()))


if __name__ == '__main__':
    main()
