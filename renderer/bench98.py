"""CUDA-event test of one 21-band bake. Includes the common SH reconstruction."""

from model98 import *
from model96 import shop, modes
import cupy as cp, json


def cpu(y):
    return cp.asnumpy(y)


def rms(x):
    return float(np.sqrt(np.mean(x.astype(float) ** 2)))


def run():
    # GPU timing excludes input upload and the common construction of the source bands.
    q = cp.asarray(shopq(), dtype="f")
    bands = cp.asarray(basis(shop))
    models = {k: Model(k) for k in modes}
    for k, m in models.items():
        y = m.apply(q) @ bands
        assert bool(cp.isfinite(y).all())
    cp.cuda.Stream.null.synchronize()
    times = {k: [] for k in modes}
    rng = np.random.default_rng(980)
    for _ in range(15):
        for k in rng.permutation(modes):
            m = models[k]
            start, end = cp.cuda.Event(), cp.cuda.Event()
            start.record()
            result = m.apply(q) @ bands
            end.record()
            end.synchronize()
            times[k].append(cp.cuda.get_elapsed_time(start, end))
    config = cp.asarray(testset(), dtype="f")
    d = {}
    for label, params in [("holdout", config), ("shop", q)]:
        # MC reference made with independent seeds.
        ref = cpu(transport(params, 9888, 524288))
        ref2 = cpu(transport(params, 9942, 524288))
        target = (ref[:, :32] + ref2[:, :32]) * 0.5
        d[label] = dict(
            trunc=float(max(ref[:, 32].max(), ref2[:, 32].max())),
            multi=float(ref[:, 33].mean()),
            noise=rms((ref[:, :32] - ref2[:, :32]) * 0.5),
            ref=target[:, 0].tolist(),
        )
        if label == "shop":
            field = target @ cpu(bands)
        for k, m in models.items():
            z = (
                np.stack([cpu(m.apply(params, i)) for i in range(4)])
                if k == "corrected"
                else cpu(m.apply(params))[None]
            )
            if k == "full":
                full = z[0]
            if k == "corrected":
                assert abs(z.mean(0) - full).max() < 1e-5
            diff = z - target
            v = dict(
                rmse=rms(diff),
                flux=rms(diff[:, :, 0]),
                p95=float(np.percentile(abs(diff), 95)),
                maximum=float(abs(diff).max()),
                meanMax=float(abs(z.mean(0) - full).max()),
                modelBytes=sum(x.nbytes for x in m.data) + m.lo.nbytes + m.scale.nbytes,
            )
            if label == "shop":
                v["field"] = rms(z @ cpu(bands) - field)
                v["selected"] = rms(z[1 % len(z)] @ cpu(bands) - field)
            d[label][k] = v
    d["ms"] = times
    # Non-pooled allocator records live allocation bytes, excluding shared inputs.
    for k, m in models.items():
        pool = cp.cuda.MemoryPool()
        with cp.cuda.using_allocator(pool.malloc):
            tmp = m.apply(q) @ bands
            cp.cuda.Stream.null.synchronize()
            d["shop"][k]["reserved"] = pool.total_bytes()
            del tmp
        print(k, np.percentile(times[k], [25, 50, 75]), d["shop"][k], flush=True)
    kernel = cp.RawKernel(
        "#define BANDS 64\n" + (root / "shell98.cu").read_text(), "transport"
    )
    temp = cp.zeros((len(q), 2048, 66), "f")
    kernel((2048, len(q)), (256,), (q, temp, np.uint32(9888), np.int32(4096)))
    moments = cpu(temp.sum(1) / 524288)[:, :64]
    assert np.allclose(moments[:, :32], ref[:, :32], atol=3e-6)
    high = basis(shop, 64)
    d["tailRMS"] = rms(moments[:, 32:] @ high[32:])
    d["halfRMS"] = rms(moments[:, 16:32] @ high[16:32])
    d["holdout"]["trunc512"] = float(
        cpu(transport(config, 9888, 65536, 512))[:, 32].max()
    )
    d["shop"]["noiseField"] = rms((ref[:, :32] - ref2[:, :32]) * 0.5 @ cpu(bands))
    d["shop"]["low"] = float(field.min())
    d["shop"]["high"] = float(field.max())
    noabs = cp.array([[2.6, 2.8, 0], [1.0, 0.25, 0], [4.0, 3.5, 0]], "f")
    conserved = cpu(transport(noabs, 4473))
    d["conserveMax"] = float(abs(conserved[:, 0] + conserved[:, 32] - 1).max())
    assert d["conserveMax"] < 1e-6
    d["shared"] = bands.nbytes + q.nbytes
    (root / "output98-rfull" / "gpu.json").write_text(json.dumps(d, indent=2))


if __name__ == "__main__":
    run()
