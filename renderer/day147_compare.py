from day147_fit import *
from day147_camera import camera
from PIL import Image
import json

cases = [(17, 158), (9, 160), (13, 159), (11, 160)]


def extract(im):
    sm = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(float), (15, 15), 3)
    g = sm[780:1061:5, 370:800] - sm[780:1061:5, 350:780]
    return np.argmax(g, 1) + 360, g.max(1)


def compare():
    rows = []
    sheet = Image.new("RGB", (1200, 676))
    for i, (day, h) in enumerate(cases):
        k = f"{day}_{h}"
        imgs = [cv2.imread(str(path / f"{name}_{k}.png")) for name in ["real", "base", "match"]]
        assert all(im.shape == (1080, 1920, 3) for im in imgs)
        e = [extract(im) for im in imgs]
        yy = np.arange(780, 1061, 5)
        for j, y in enumerate(yy):
            rows.append([day, h, y, *[x[j] for x, c in e], *[c[j] for x, c in e]])
        overlay = imgs[0].copy()
        for (x, c), colour in zip(e, [(255, 255, 255), (0, 90, 255), (255, 200, 0)]):
            cv2.polylines(overlay, [np.c_[x, yy].astype("int32")], False, colour, 2, cv2.LINE_AA)
        cv2.imwrite(str(path / f"edge_{k}.png"), overlay)
        if i in (0, 1):
            for col, im in enumerate([imgs[0], imgs[2]]):
                sheet.paste(
                    Image.fromarray(im[:, :, ::-1]).resize((600, 338), Image.Resampling.LANCZOS),
                    (600 * col, 338 * i),
                )
    sheet.save(path / "comparison.jpg", quality=96)
    np.savetxt(
        path / "edges.csv",
        rows,
        delimiter=",",
        fmt="%.7g",
        header="day,tenth_hour,row,photo_x,cad_x,fit_x,contrast_photo,cad,fit",
    )
    b, c, *_ = solve()
    pts = plane(c, 2, [[508, 355], [518, 355], [531, 355]], 0, 1.203)
    np.savetxt(path / "support.csv", pts, delimiter=",")


if __name__ == "__main__":
    compare()
