"""Variance in linear Y. Four nested event sets, covariance retained for the one-pass estimate."""

from full135 import folder, SEEDS, np, json
from study128_display import XYZ
import time


def path(seed, suffix):
    return folder / f"r135-{seed}-{suffix}"


def plan(seed):
    f = np.load(path(seed, "plan.npz"))
    return f["ids"], f["count"]


ids, _ = plan(SEEDS[0])
x, y = ids % 1920, ids // 1920
center = (x >= 1000) & (x < 1140) & (y >= 740) & (y < 765)
assert center.sum() == 3500


def calibration():
    start = time.perf_counter()
    gates = [np.load(folder / f"r135-gate-{k}.npz") for k in "CT"]
    cov = np.zeros((2, 2, 4, 4))
    # First twelve paired blocks train, last twelve are disjoint test blocks.
    for i, f in enumerate(gates):
        train = f["layers"][:12] @ XYZ[1] * 1e6
        residual = train - train.mean(0)
        for j, mask in enumerate((center, ~center)):
            z = residual[:, :, mask]
            cov[i, j] = np.einsum("spi,sqi->pq", z, z) / (11 * mask.sum()) * 128
            np.testing.assert_allclose(
                cov[i, j].sum(), train.sum(1)[:, mask].var(0, ddof=1).mean() * 128
            )
    assert np.all(cov.diagonal(axis1=-2, axis2=-1) > 0)
    elapsed = time.perf_counter() - start
    result = dict(
        cov=cov.tolist(),
        seconds=elapsed + sum(float(f["times"][:12].sum()) + float(f["pilot"]) for f in gates),
    )
    (folder / "r135-cov.json").write_text(json.dumps(result))
    print(result["seconds"], cov.diagonal(axis1=-2, axis2=-1), cov.sum((2, 3)))


def weight(var, n, m):
    v0 = var[0] / n
    v1 = var[1] / m
    return v1 / (v0 + v1)


def blocks(seed):
    full = json.loads(path(seed, "C.json").read_bytes())
    info = json.loads(path(seed, "L.json").read_bytes())
    assert sum(full[:-1]) < 20 <= sum(full)
    base = sum(full[:-1]) + info["pilot"]
    times = base + np.cumsum(info["times"])
    k = int(np.sum(times < 30))
    assert 2 <= k < len(times)
    return len(full) - 1, k, float(times[k - 1]), base


def counts(n):
    return np.array([(n + 1) // 2, n // 2, n])


def sums(seed, key, n, index=None):
    a = [0.0, 0.0]
    for i in range(n):
        v = np.load(path(seed, f"{key}-{i}.npy"), mmap_mode="r").reshape(-1, 3)
        if index is not None:
            v = v[index]
        a[i % 2] += np.float64(v)
    return [a[0], a[1], sum(a)]


def capture(seed):
    n, m, seconds, base = blocks(seed)
    index, reps = plan(seed)
    np.testing.assert_array_equal(index, ids)
    c = sums(seed, "C", n, ids)
    pilot = sums(seed, "C", 4, ids)
    l = sums(seed, "L", m)
    nc = counts(n) - counts(4)
    nl = counts(m)[:, None] * reps
    a = np.stack([v - p for v, p in zip(c, pilot)]) / nc[:, None, None]
    b = np.stack([np.add.reduceat(v, reps.cumsum() - reps, axis=0) for v in l]) / nl[:, :, None]
    assert np.isfinite(b).all()
    return a, b, nc[:, None] * 32, nl * 128


def combine(cov, a, b, n, m):
    # Common coefficient across event types, so no per-frame replays.
    v = cov.sum((2, 3))[:, (~center).astype(int)]
    w = weight(v, n, m)
    return b + w[:, :, None] * (a - b), w


def exact(seed, cov):
    i = 12 + 4 * SEEDS.index(seed)
    f, g = [np.load(folder / f"r135-gate-{k}.npz") for k in "CT"]
    times = np.cumsum(f["times"][i : i + 4] + g["times"][i : i + 4]) + float(f["pilot"] + g["pilot"])
    # At least one pair per half. Explicitly record any budget overrun.
    k = max(2, int(np.sum(times < 30 - blocks(seed)[3])))
    a, b = [z["layers"][i : i + k] for z in (f, g)]
    var = cov.diagonal(axis1=-2, axis2=-1)[:, (~center).astype(int), :].transpose(0, 2, 1)
    w = weight(var, 128 * k, 128 * k)
    result = (b + w[:, :, None] * (a - b)).sum(1)
    return np.stack([result[::2].mean(0), result[1::2].mean(0), result.mean(0)]), float(times[k - 1]), k


if __name__ == "__main__":
    calibration()
