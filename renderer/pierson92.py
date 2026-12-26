"""Compare only within the Pierson 2022 EL_NL dataset. CC BY 4.0."""

from pathlib import Path
import numpy as np, csv, zipfile, json
from zen92 import root
import cv2
from scipy.stats import spearmanr

out = root.parent.parent / "output92-validation"
out.mkdir(exist_ok=True)
cmf = np.loadtxt(
    root.parents[2] / "experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv",
    delimiter=",",
)
w = np.arange(380, 781)
V = np.interp(w, cmf[:, 0], cmf[:, 2])


def read(f):
    with f.open() as stream:
        r = csv.reader(stream)
        head = next(r)
        return head, np.array(list(r), float)


rows = []
for lamp in ["FL", "LEDWARM", "LEDCOOL"]:
    for seat in (1, 2, 3):
        prefix = f"EL_NL_{lamp}_Desk{seat}"
        _, x = read(
            root / f"Data/Measurements/Illuminance/Processed_csv/{prefix}_Vertical.csv"
        )
        measured = x[:, 3]
        record = dict(
            lamp=lamp, seat=seat, n=len(x), measured=measured.mean(), std=measured.std()
        )
        for f in sorted((root / "Data/Simulations").rglob(prefix + "_*.csv")):
            head, a = read(f)
            assert np.array_equal(np.array(head[3:], int), w)
            tool = f.name.split("_")[4]
            if tool == "ALFA":
                tool += f.parts[-3].split("passes")[0]
            e = 683 * np.trapezoid(a[:, 3:] * V, w, axis=1)
            record[tool] = e.mean()
        assert len(record) == 9 and np.all(np.isfinite(list(record.values())[1:]))
        rows.append(record)
        print(lamp, seat, *(round(v, 2) for v in list(record.values())[3:]))
with (out / "lux.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
for tool in ["Radiance", "Lark", "ALFA20", "ALFA75"]:
    ref = np.array([row["measured"] for row in rows])
    delta = np.array([row[tool] for row in rows]) - ref
    print(
        tool,
        "bias MAE RMSE MAPE",
        *(
            round(v, 4)
            for v in [
                delta.mean(),
                abs(delta).mean(),
                np.sqrt(np.mean(delta**2)),
                100 * np.mean(abs(delta) / ref),
            ]
        ),
    )
# Desk 2. The report has no lamp/time identifier for figure 3b.
from PIL import Image

pair = zipfile.ZipFile(root / "ExperimentalProtocol.docx").read("word/media/image6.png")
pic = cv2.imdecode(np.frombuffer(pair, np.uint8), 1)
assert pic.shape == (757, 1346, 3)
imgs = [pic[188:506, x - 159 : x + 159] for x in [514, 832]]
raw = np.rot90(cv2.imread(str(next(root.rglob("*Desk2*.hdr"))), -1))
assert raw.shape == (901, 676, 3)
y, x = np.mgrid[-159:159, -159:159].astype(np.float32)
# Center and approximate radius from valid fisheye bounds, no matching to predicted pixels.
raw = cv2.remap(
    raw, 340 + (x + 0.5) * 355 / 159, 465 + (y + 0.5) * 355 / 159, cv2.INTER_LINEAR
)


def gray(z):
    return z @ np.array([0.0722, 0.7152, 0.2126])


mask = (x * x + y * y) < (159 * 0.90) ** 2


def score(a, b):
    m, n = gray(a)[mask], gray(b)[mask]
    norm = lambda q: (q - q.mean()) / q.std()
    return [
        float(spearmanr(m, n).statistic),
        float(np.sqrt(np.mean((norm(m) - norm(n)) ** 2))),
    ]


stats = {
    "figure3b": score(*imgs),
    "hdr_ledcool_vs_unspecified_electric": score(raw, imgs[1]),
}
print(stats)
(out / "image.json").write_text(json.dumps(stats, indent=2))
# CC BY 4.0 Pierson 2022. Left: HDR normalized for preview only. Middle/right: protocol crops.
preview = np.uint8(255 * np.clip(raw / np.percentile(raw, 97), 0, 1) ** 0.45)
cv2.imwrite(str(out / "desk2.png"), np.hstack([preview, *imgs]))
if (out / "office.npy").exists():
    sim = np.load(out / "office.npy")
    v = np.load(out / "office_samples.npy")
    measured = np.loadtxt(out / "lux.csv", delimiter=",", skiprows=1, usecols=3)[-3:]
    estimates = v[:, :, [0, 2]].sum(2)
    err = estimates.mean(0) - measured
    result = dict(
        measured=measured.tolist(),
        predicted=estimates.mean(0).tolist(),
        se=(estimates.std(0, ddof=1) / np.sqrt(len(v))).tolist(),
        mae=np.abs(err).mean(),
        rmse=np.sqrt((err**2).mean()),
        rho=spearmanr(gray(raw)[mask], sim[mask]).statistic,
    )
    print(result)
    (out / "office.json").write_text(json.dumps(result, indent=2))
    mono = np.uint8(255 * np.clip(sim / np.percentile(sim, 97), 0, 1) ** 0.45)
    cv2.imwrite(
        str(out / "office.png"), np.hstack([preview, np.repeat(mono[:, :, None], 3, 2)])
    )
