from view92 import show, Image, encode, np, root, mi

p = root / "output94-panel"
a = np.load(p / "pass-141001.npy")
mi.Bitmap(a).write(str(p / "panel.exr"))
for k, x in [
    ("panel", a),
    (
        "point",
        np.mean([np.load(root / f"output92-final/bench-{i}.npy") for i in range(8)], 0),
    ),
]:
    im = Image.fromarray(encode(show(x), 1))
    im.save(p / (k + ".png"))
    im.resize((800, 450)).save(p / (k + "-small.png"))
    print(k, np.percentile(x, [50, 95, 99, 99.9, 100]))
    im = Image.fromarray(encode(np.maximum(x, 0) * 5.5, 1))
    im.crop((715, 0, 940, 185)).resize((450, 370)).save(p / (k + "-detail.png"))
