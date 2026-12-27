"""Two-sided Lambertian sheet for the full-lobe spectral path integrator."""

import mitsuba as mi
import drjit as dr


class Leaf(mi.BSDF):
    def __init__(self, props):
        super().__init__(props)
        self.r = props["rho"]
        both = mi.BSDFFlags.FrontSide | mi.BSDFFlags.BackSide
        self.m_components = [
            both | mi.BSDFFlags.DiffuseReflection,
            both | mi.BSDFFlags.DiffuseTransmission,
        ]
        self.m_flags = self.m_components[0] | self.m_components[1]

    def sample(self, ctx, si, s1, s2, active=True):
        bs = mi.BSDFSample3f()
        transmit = s1 >= 2 / 3
        wo = mi.warp.square_to_cosine_hemisphere(s2)
        wo.z = dr.select((si.wi.z < 0) ^ transmit, -wo.z, wo.z)
        bs.wo = wo
        bs.eta = 1
        bs.pdf = self.pdf(ctx, si, wo, active)
        bs.sampled_component = dr.select(transmit, mi.UInt32(1), mi.UInt32(0))
        bs.sampled_type = dr.select(
            transmit,
            mi.UInt32(+mi.BSDFFlags.DiffuseTransmission),
            mi.UInt32(+mi.BSDFFlags.DiffuseReflection),
        )
        return bs, dr.select(active & (bs.pdf > 0), 1.5 * self.r.eval(si, active), 0)

    def eval(self, ctx, si, wo, active=True):
        return self.r.eval(si, active) * 1.5 * self.pdf(ctx, si, wo, active)

    def pdf(self, ctx, si, wo, active=True):
        return dr.select(
            active,
            dr.abs(wo.z) * dr.inv_pi * dr.select(si.wi.z * wo.z < 0, 1 / 3, 2 / 3),
            0,
        )

    def eval_pdf(self, ctx, si, wo, active=True):
        return self.eval(ctx, si, wo, active), self.pdf(ctx, si, wo, active)

    def to_string(self):
        return "Leaf160[]"


mi.register_bsdf("leaf160", lambda props: Leaf(props))
