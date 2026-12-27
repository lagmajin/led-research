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
    if dni > 300 and 810 <= t <= 1014:
        l.append((d, t, dni, k, v))
l.sort()


print(len(l), flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    list(pool.map(extract, [(k, v) for _, _, _, k, v in l]))
