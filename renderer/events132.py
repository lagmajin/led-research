"""Replay native volpath with event vetoes on just the tea interface.
The scene still samples all scattering events normally up to a veto.
"""

from race132 import mi, base, build, config, folder
import numpy as np
import drjit as dr
import json

# Bits: external reflection, entry, exit, non-TIR inside reflection, TIR
EXT, IN, OUT, INNER, TIR = 1, 2, 4, 8, 16
MASKS = dict(
    all=0, dry=31, noentry=30, noexit=28, nointernal=INNER | TIR, notir=TIR, firstR=32, firstT=64
)


def event(si, b):
    outside = si.wi.z > 0.0
    transmit = mi.has_flag(b.sampled_type, mi.BSDFFlags.DeltaTransmission)
    total = 1.333**2 * (1.0 - si.wi.z * si.wi.z) >= 1.0
    code = dr.select(
        outside, dr.select(transmit, IN, EXT), dr.select(transmit, OUT, dr.select(total, TIR, INNER))
    )
    return mi.UInt32(code)


class Gate(mi.BSDF):
    mask = mi.UInt32(0)

    def __init__(self, p):
        super().__init__(p)
        self.inner = p["nested"]
        self.m_flags = self.inner.flags()
        self.m_components = [self.inner.flags(i) for i in range(self.inner.component_count())]

    def sample(self, ctx, si, s, u, active=True):
        b, w = self.inner.sample(ctx, si, s, u, active)
        code = event(si, b)
        # First-hit partition by flight distance, validated independently by replay.
        code = code | dr.select(
            si.t > 0.65, dr.select(code == IN, mi.UInt32(32), mi.UInt32(64)), mi.UInt32(0)
        )
        return b, dr.select((code & Gate.mask) != 0, mi.Spectrum(0.0), w)

    def eval(self, ctx, si, wo, active=True):
        return mi.Spectrum(0.0)

    def pdf(self, ctx, si, wo, active=True):
        return mi.Float(0.0)

    def eval_pdf(self, ctx, si, wo, active=True):
        return mi.Spectrum(0.0), mi.Float(0.0)

    def to_string(self):
        return "InterfaceEventGate[]"


def run(arm, blocks=8, spp=1024):
    a = config("E" if arm in ("N","T") else arm)
    if arm=="T":a.tir=.56
    prefix="r133" if arm in ("N","T") else "r132"
    masks={"all":0,"notir":16} if prefix=="r133" else MASKS
    a.patch = [1000, 740, 140, 25]
    a.spp = spp
    base.flame.register(model="zoned", ch_scale=0.022, bent=True)
    mi.register_bsdf("gate132", lambda p: Gate(p))
    desc = build(a)
    top = desc["liquid130"]
    top["bsdf"] = dict(type="gate132", nested=top["bsdf"])
    s = mi.load_dict(desc)
    base.office_light.prepare_scene(s)
    values = {}
    for label, mask in masks.items():
        Gate.mask = dr.opaque(mi.UInt32, mask, 1)
        chunks = []
        for i in range(blocks):
            x = np.array(mi.render(s, seed=139700 + i, spp=spp))
            assert np.isfinite(x).all()
            chunks.append(x)
        values[label] = np.stack(chunks)
        print(arm, label, mask, values[label].mean((0, 1, 2), dtype=float), flush=True)
    np.savez_compressed(folder / f"{prefix}-events-{arm}.npz", **values)
    (folder / f"{prefix}-events-{arm}.json").write_text(
        json.dumps(dict(arm=arm, seed=139700, blocks=blocks, spp=spp, masks=masks))
    )


if __name__ == "__main__":
    import sys

    run(sys.argv[1], *map(int, sys.argv[2:]))
