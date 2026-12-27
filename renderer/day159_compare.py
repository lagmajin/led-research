"""Compare image regions defined by the first visible object behind two panes."""

from day159 import camera, setup, mi, np, d, groups, cases, dest, gains
from day148_compare import cv2, out, image, y709, smooth, bgr, response, WEIGHTS

b, z, down, uv = camera()
sc, _ = setup(1.0, False)
sensor = sc.sensors()[0]
par = mi.traverse(sensor)
par["to_world"] = mi.Transform4f(
    d.T.look_at(origin=b[:3].tolist(), target=(b[:3] + z).tolist(), up=(-down).tolist())
)
par["x_fov"] = 110.0
par.update()
shapes = {o.id(): o for o in sc.shapes()}
y, x = np.mgrid[:1080, :1920]
pos = mi.Point2f(np.float32([(x.ravel() + 0.5) / 1920, (y.ravel() + 0.5) / 1080]))
ray, _ = sensor.sample_ray(0, 0.5, pos, mi.Point2f(0.5))
hit = sc.ray_intersect(ray)
desk = np.asarray(hit.shape == shapes["GreyTableTop"]).copy()
visible = True
for name in ["pane1", "pane0"]:
    visible = visible & (hit.shape == shapes[name])
    ray = hit.spawn_ray(ray.d)
    hit = sc.ray_intersect(ray)
masks = []
for group in groups:
    ok = False
    for k in group:
        ok = ok | (hit.shape == shapes[k])
    masks.append(np.asarray(visible & ok).copy())
masks.extend([np.asarray(visible & ~hit.is_valid()).copy(), desk])
masks = np.array(masks).reshape(-1, 1080, 1920)
print(masks.sum((1, 2)))
assert not np.any(masks.sum(0) > 1)
colors = np.uint8(
    [[70, 180, 190], [235, 147, 30], [75, 190, 70], [214, 140, 110], [128, 75, 180]]
)
cv2.imwrite(str(dest / "mask.png"), np.uint8(masks.transpose(1, 2, 0) @ colors))
matrix = np.loadtxt(out / "camera.csv", delimiter=",")[:3]
gamma, scale, _ = np.loadtxt(out / "response.csv", delimiter=",")
rows = []
boards = []
for j, (day, t) in enumerate(cases):
    key = f"{day}_{t}"
    f = cv2.rotate(cv2.imread(str(out / f"{key}.hdr"), -1), cv2.ROTATE_90_CLOCKWISE)
    jpg = image(1, day, t * 6)
    if j == 0:
        _, M = cv2.findTransformECC(
            np.float32(jpg.mean(2) / 255),
            np.minimum(np.float32(f.mean(2)) / 60, 1) ** 0.45,
            np.float32([[1.028, 0, -16], [0, 1.028, 100]]),
            cv2.MOTION_AFFINE,
            (3, 40, 1e-6),
        )
        mapxy = cv2.transform(uv, M)
    target = cv2.remap(jpg, uv, None, cv2.INTER_LINEAR)
    ref = y709(cv2.remap(f, mapxy, None, cv2.INTER_LINEAR))
    cv2.imwrite(str(dest / f"real_{key}.png"), target)
    frames = [target]
    for g in gains:
        xyz = smooth(np.load(dest / f"{key}_{g}.npy") * WEIGHTS[:, 1].sum().astype("f"))
        img = response(bgr(xyz) @ matrix, gamma, scale)
        cv2.imwrite(str(dest / f"view_{key}_{g}.png"), img)
        frames.append(img)
        rgb = cv2.absdiff(img, target).mean(2)
        for dx in [0, -8, 8]:
            real = ref[:, 8 + dx : 1912 + dx]
            sim = xyz[:, 8:1912, 1]
            m = masks[:, :, 8:1912]
            sky = tuple(np.median(a[m[3]]) for a in [real, sim])
            log = np.log2(np.maximum(sim, 1e-7) / sky[1]) - np.log2(
                np.maximum(real, 1e-7) / sky[0]
            )
            for i, region in enumerate(m):
                rows.append(
                    [
                        day,
                        t,
                        g,
                        dx,
                        i,
                        region.sum(),
                        np.median(real[region]) / sky[0],
                        np.median(sim[region]) / sky[1],
                        abs(log[region]).mean(),
                        rgb[:, 8:1912][region].mean(),
                    ]
                )
    boards.append(frames)
np.savetxt(dest / "regions.csv", rows, delimiter=",")


def score(g):
    return np.mean(
        [r[8] for r in rows if r[0] == 9 and r[2] == g and r[3] == 0 and r[4] in [1, 2]]
    )


winner = min(gains[:3], key=score)
print(winner)
preview = np.vstack(
    [
        np.hstack(
            [
                cv2.resize(frame[k], (400, 225), interpolation=cv2.INTER_AREA)
                for k in [0, 1, 1 + gains.index(winner), 4]
            ]
        )
        for frame in boards[1:]
    ]
)
cv2.imwrite(str(dest / "preview.jpg"), preview)

(dest / "index.html").write_text(
    """<!doctype html><html lang="ja"><meta charset="utf-8"><title>159 窓外の反射率</title>
<style>body{margin:1em;background:#161b21;color:white;font:17px sans-serif}select,button{font:inherit;padding:.3em}img{width:100%;display:block}main{position:relative;margin-top:1em}#real{position:absolute;inset:0}input{width:32vw}</style>
3月 <select id="date"><option value="17_158">17日 15:48</option><option value="13_159">13日 15:54</option><option value="11_160">11日 16:00</option><option value="9_160">9日 16:00 校正</option></select>
<select id="mode"><option value="0.0">個別倍率</option><option value="1.0">従来</option><option value="1.5">一律1.5倍</option><option value="0.6">一律0.6倍</option><option value="mask">分類</option></select>
実写 <input type="range" id="split" value="50" aria-label="実写の幅"> CG
<main><img id="cg" alt="再描画"><img id="real" alt="実写"></main>
地面は黄、建物は青、樹木は緑、天空は薄青、机は紫。個別倍率は地面1、建物と樹木1.5。
<p>実写を再投影・拡大　<a style="color:lightblue" href="https://doi.org/10.5281/zenodo.5919054">Clotilde Pierson DL_NL</a> · CC BY 4.0</p>
<script>
const el=id=>document.getElementById(id);
function update(){const d=el('date').value,m=el('mode').value;el('cg').src=m==='mask'?'mask.png':'view_'+d+'_'+m+'.png';el('real').src='real_'+d+'.png';}
el('date').onchange=el('mode').onchange=update;
el('split').oninput=()=>el('real').style.clipPath='inset(0 '+(100-el('split').value)+'% 0 0)';
update();el('split').oninput();
</script></html>""",
    encoding="utf-8",
)
