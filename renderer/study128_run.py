"""Reproduce the gallery in stages. Each GPU capture starts a clean process.
No arguments or --list prints the presets. GPU capture requires the dependencies
in experiments/combustion/128-candle-study/review.md.
"""

import argparse, os, subprocess, sys, json, shlex
from pathlib import Path

here = Path(__file__).resolve().parent
out = here / "output128"
experiment = here.parent / "experiments/combustion/128-candle-study"
CAFE = "--layout cafe --spp 32 --blocks 48 --depth 24 --source zoned --tilt -4 --melt --wax refractive --opacity 335 --asymmetry .44 --ch .22 --bent --wood wood_table_worn --aperture 4 --hdri comfy_cafe --yaw -50 --lux 1.4 --passes"
FINE = CAFE + " --refine --finish --relax"
MACRO = "--spp 32 --blocks 64 --passes --layout macro --ev -7.5 --aperture 5.6 --depth 48"
BAR = (
    MACRO
    + " --source zoned --tilt -4 --melt --wax refractive --opacity 335 --asymmetry .44 --ch .22 --hdri warm_bar --lux 75 --yaw -109"
)
POST = "--hdr --film --keep --compare"
DSK = POST + " --ev -.45 --wb 3800 --space xyz --scatter .0017"
OLD = POST + " --ev -7.5 --wb 4400"
BARPOST = POST + " --ev -7 --wb 4100 --space xyz --scatter .0034"
SHOTS = {
    "arranged": (
        "--layout study --spp 32 --blocks 32 --passes",
        [POST + " --suffix rt --ev -.4 --wb 3450 --scatter .001"],
    ),
    "cafe": (CAFE, [DSK]),
    "cafe-off": (CAFE + " --off", [DSK]),
    "cafe-point": (CAFE.replace("source zoned", "source point-zoned"), [DSK]),
    "cafe-small": (CAFE + " --source-scale .0625", [DSK]),
    "cafe-edges": (CAFE + " --refine", [DSK]),
    "cafe-glaze": (CAFE + " --refine --finish", [DSK]),
    "cafe-fine": (FINE, [DSK]),
    "macro-base": (MACRO, [OLD, OLD + " --space xyz --suffix=-xyz"]),
    "macro-field": (MACRO + " --source zoned", [OLD, OLD + " --space xyz --suffix=-xyz"]),
    "macro-still": (BAR, [BARPOST]),
    "macro-bent": (BAR + " --bent", [BARPOST]),
    "macro-narrow": (BAR.replace("source zoned", "source narrow") + " --bent", [BARPOST]),
    "cafe-ref": (FINE.replace("blocks 48", "blocks 256") + " --seed 19800", [DSK]),
}
OPTICAL = ["macro-bent", "macro-narrow", "cafe-fine"]
GROUPS = {
    "room": ["arranged"] + [k for k in SHOTS if k.startswith("cafe") and k != "cafe-ref"],
    "macro": [k for k in SHOTS if k.startswith("macro")],
    "all": ["controls", *SHOTS],
}


def launch(file, *args):
    cmd = [sys.executable, str(here / file), *args]
    print(">", subprocess.list2cmdline(cmd), flush=True)
    subprocess.run(cmd, cwd=here.parent, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"}, check=True)


def cache_ok(name):
    path = out / (name + ".json")
    if not path.exists():
        return False
    info = json.loads(path.read_text())
    files = [out / f"{name}-{s}.npy" for s in ("a", "b", "mean")]
    if info.get("passes"):
        files.extend(out / f"{name}-pass-{i:03d}.npy" for i in range(info["blocks"]))
    if not all(f.is_file() for f in files):
        raise FileNotFoundError(
            "Incomplete capture " + name + ". Inspect it and use --replace to regenerate it."
        )
    return True


def capture(name, replace):
    if name == "controls":
        modes = ("baseline", "bevel", "texture", "normal", "polish", "finish")
        todo = [m for m in modes if replace or not cache_ok("control-" + m)]
        if todo:
            launch("oled128_control.py", *todo)
        launch("diagnose128.py")
        return
    shot, post = SHOTS[name]
    if replace or not cache_ok(name):
        launch("candle128.py", "--name", name, *shlex.split(shot))
    else:
        print("Cached capture. Redeveloping", name, flush=True)
    for spec in post:
        launch("study128_develop.py", name, *shlex.split(spec))
    if name in OPTICAL:
        launch("study128_optics.py", name)


def verify():
    launch(str(experiment / "check.py"))
    launch("study128_contact.py")
    launch("study128_surface.py")
    for args in (
        "--unsplit",
        "--model zoned",
        "--model zoned --bent --size-control",
        "--model narrow --bent",
    ):
        launch("flame128_test.py", *shlex.split(args))
    launch("study128_envtest.py")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--fetch", action="store_true", help="Fetch models and reference JPEGs. HDRIs load on first use."
    )
    p.add_argument(
        "--verify", action="store_true", help="Verify the emitter on the GPU, meshes and IBL."
    )
    p.add_argument("--render", choices=[*GROUPS, "controls", *SHOTS], nargs="+")
    p.add_argument(
        "--replace", action="store_true", help="Recompute even when raw scene outputs already exist."
    )
    p.add_argument(
        "--measure", action="store_true", help="Compute metrics after all captures and verification."
    )
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    if a.list or len(sys.argv) == 1:
        for label, (shot, _) in SHOTS.items():
            print(label, shot)
        print("groups", GROUPS)
    if a.fetch:
        launch("study128_fetch.py")
        from study128_review import photo, photos

        for f in photos:
            photo(f, True)
    if a.verify:
        verify()
    if a.render:
        ordered = dict.fromkeys(k for item in a.render for k in GROUPS.get(item, [item]))
        for k in ordered:
            capture(k, a.replace)
    if a.measure:
        launch("diagnose128.py")
        launch("study128_results.py")
        launch("study128_review.py")
        launch("study128_fidelity.py")
        launch("study128_archive.py")
    print(here / "study128.html")


if __name__ == "__main__":
    main()
