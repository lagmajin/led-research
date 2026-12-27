"""Use independent full-frame prefix for a regularized variance estimate."""

from race134 import Plan, base, setup, sample, folder, np, time, json, copy


def run():
    base.flame.register(model="zoned", ch_scale=0.022, bent=True)
    plan = Plan()
    s, a = setup("T", plan)
    a.seed = 134990
    a.spp = 128
    a.name = "r134-U"
    for i in [-2, -1]:
        _, a.warm = sample(s, a, i)
    w = copy(a)
    w.name = "r134-W"
    w.times = []
    start = time.perf_counter()
    x = np.stack(
        [
            np.load(folder / f"r134-C-{i:03}.npy", mmap_mode="r").reshape(-1, 3)[plan.index]
            for i in range(4)
        ],
        axis=1,
    )
    plan.adapt(x, regularize=True)
    w.pilot += time.perf_counter() - start
    np.savez(folder / "r134-shared.npz", ids=plan.index, sigma=plan.sigma, count=plan.count)
    print("pilot", w.pilot, np.bincount(plan.count), flush=True)
    pairs = [(w, plan.adaptive), (a, plan.uniform)]
    i = 0
    while any(sum(k.times) < 21 for k, _ in pairs):
        for k, ids in pairs[:: (-1) ** i]:
            if sum(k.times) >= 21:
                continue
            plan.replace(ids)
            val, dt = sample(s, k, i)
            k.times.append(dt)
            np.save(folder / f"{k.name}-{i:03}.npy", val)
            print(k.name, i, round(sum(k.times), 3), val.mean(), flush=True)
        i += 1
    for k, _ in pairs:
        (folder / (k.name + ".json")).write_text(json.dumps(vars(k)))


if __name__ == "__main__":
    run()
