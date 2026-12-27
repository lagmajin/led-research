from full135 import SEEDS
from race134 import Plan, base, setup, sample, folder, np, time, json


def run(seeds=SEEDS):
    base.flame.register(model="zoned", ch_scale=0.022, bent=True)
    plan = Plan()
    s, a = setup("T", plan)
    a.spp = 128
    for i in [-2, -1]:
        sample(s, a, i)
    for seed in seeds:
        a.seed = seed + 1000
        start = time.perf_counter()
        x = np.stack(
            [
                np.load(folder / f"r135-{seed}-C-{i}.npy", mmap_mode="r").reshape(-1, 3)[plan.index]
                for i in range(4)
            ],
            axis=1,
        )
        plan.adapt(x, regularize=True)
        pilot = a.pilot + time.perf_counter() - start
        np.savez(folder / f"r135-{seed}-plan.npz", ids=plan.index, count=plan.count)
        times = []
        while sum(times) < 13:
            i = len(times)
            v, dt = sample(s, a, i)
            times.append(dt)
            np.save(folder / f"r135-{seed}-L-{i}.npy", v)
        print(seed, pilot, len(times), sum(times), flush=True)
        (folder / f"r135-{seed}-L.json").write_text(json.dumps(dict(times=times, pilot=pilot)))


if __name__ == "__main__":
    run()
