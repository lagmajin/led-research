from pathlib import Path
import subprocess as sp, numpy as np

root = Path(__file__).resolve().parent
out = root / "output103"
out.mkdir(exist_ok=True)
for tag in ["off", "on"]:
    a = np.mean(
        [np.load(root / f"output103-{tag}/pass-{231001 + j}.npy") for j in range(8)],
        axis=0,
        dtype=float,
    )
    assert a.shape == (1080, 1920, 3) and np.isfinite(a).all()
    a.tofile(out / (tag + ".bin"))
rev = sp.check_output(
    ["git", "-C", str(root.parent.parent / "camera-research"), "rev-parse", "HEAD"],
    text=True,
).strip()
assert rev == "0107c164b5da842a16ee8e82b5ad9474ed323e23"
sp.run(
    [
        "clang++",
        "-O2",
        "-std=c++17",
        "-Wno-deprecated-declarations",
        str(root / "bridge103.cpp"),
        "-o",
        "bridge103.exe",
    ],
    cwd=out,
    check=True,
)
(out / "camera.txt").write_bytes(sp.check_output([str(out / "bridge103.exe")], cwd=out))
