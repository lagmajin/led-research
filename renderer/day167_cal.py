from day166 import mi, np, setup, dest as prev

dest = prev.with_name("output167")
dest.mkdir(exist_ok=True)
exp = dest.parents[1] / "experiments/radiometry/167-energy"


def integral(alpha, level, n, spec, bs=None, wl=550):
    if bs is None:
        bs = mi.load_dict(
            dict(
                type="roughplastic",
                alpha=alpha,
                distribution="ggx",
                int_ior=1.5,
                ext_ior=1.0,
                diffuse_reflectance=level,
                specular_reflectance=spec,
            )
        )
    x, w = np.polynomial.legendre.leggauss(n)
    m = (1 + x) / 2
    f = np.pi * m**2
    # azimuth mirrored around specular, integral over 2*pi
    wf = 2 * np.pi * m * w
    a, b, c = [t.ravel().astype("f") for t in np.meshgrid(m, m, f, indexing="ij")]
    import drjit as dr

    si = dr.zeros(mi.SurfaceInteraction3f, 1)
    si.sh_frame = mi.Frame3f(mi.Normal3f(0, 0, 1))
    si.n = mi.Normal3f(0, 0, 1)
    si.wi = mi.Vector3f(np.sqrt(1 - a * a), 0, a)
    si.wavelengths = mi.Spectrum(wl)
    t = np.sqrt(1 - b * b)
    wo = mi.Vector3f(-t * np.cos(c), t * np.sin(c), b)
    y = np.asarray(bs.eval(mi.BSDFContext(), si, wo)[0]).reshape(n, n, n)
    v = (y @ wf) @ (w / 2)
    return (m * w) @ v, np.interp(0.37, m, v)


if __name__ == "__main__":
    sc, _ = setup(0.3, True)
    rho = np.array(
        mi.traverse(sc)["GreyTableTop.bsdf.brdf_0.diffuse_reflectance.values"]
    )
    print(rho.min(), rho.max())
    rows = []
    for alpha in [0.3, 0.08]:
        for n in [48, 96, 144]:
            for l, spec in [(0.0, 1.0), (1.0, 1.0), (0.5, 1.0), (0.3, 0.95)]:
                rows.append([alpha, n, l, spec, *integral(alpha, l, n, spec)])
        a, b = np.array(rows[-4:-2])[:, 4]
        spec = np.minimum(1.0, rho / 0.082)
        diffuse = (rho - a * spec) / (b - a)
        assert np.all((diffuse >= 0) & (diffuse <= 1))
        np.savetxt(exp / f"params{alpha}.csv", np.c_[rho, spec, diffuse], delimiter=",")
    np.savetxt(exp / "quad.csv", rows, delimiter=",")
