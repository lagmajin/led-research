from day140_fetch import root, extract, json, concurrent

w = {
    s[:16]: float(s.split(",")[1])
    for s in next(root.glob("Data/Measurements/SkyIrradiance/Raw_csv-txt/DL_NL*.csv"))
    .read_text()
    .splitlines()[1:]
}
l = []
for k, v in json.loads((root / "index.json").read_text()).items():
    if "/DL_NL_Sky_2003" not in k or not k.endswith(".hdr"):
        continue
    a = k.split("/")[-1].split("_")
    d = int(a[3][-2:])
    h, m, s = map(int, a[4][:8].split("-"))
    t = round((h * 60 + m + s / 60) / 6) * 6
    dni = w.get(f"{d:02}/03/2020 {t // 60:02}:{t % 60:02}", 0)
    if dni > 300 and 720 <= t <= 942:
        l.append((d, t, dni, k, v))
l.sort()

l = [v for v in l if v[1] % 30 == 0]
print(len(l), flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    list(pool.map(extract, [(k, v) for _, _, _, k, v in l]))
from day141 import cv2, np, solar
from pathlib import Path

out = Path(__file__).resolve().parents[1] / "experiments/radiometry/187-altitude"
rows = []
keys = []
for j, (day, t, dni, k, _) in enumerate(l):
    raw = cv2.imread(str(root / k), -1) @ np.array([0.0722, 0.7152, 0.2126])
    h = t / 60
    keys.append([j, day, h, *solar(h, date=f"2020-03-{day:02}"), dni, int("XXX" in k)])
    for cut in [0.6, 0.8]:
        n, labels, stats, centers = cv2.connectedComponentsWithStats(
            (raw >= cut * raw.max()).astype(np.uint8)
        )
        for q in np.argsort(-stats[1:, 4])[:6] + 1:
            rows.append(
                [j, cut, *centers[q], stats[q, 4], raw[labels == q].max() / raw.max()]
            )
np.savetxt(out / "keys.csv", keys, delimiter=",")
np.savetxt(out / "peaks.csv", rows, delimiter=",")
