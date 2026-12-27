"""Measure unprocessed FHD seed-to-seed errors in fixed center-ray regions."""

from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
DEST = ROOT.parent / "experiments/simulation/110-mixed-wavelength/measurements.json"
masks = {
    k: np.load(ROOT / f"output110-mask/{fn}.npy")
    for k, fn in (
        ("water", "water"),
        ("red", "panel108_0"),
        ("blue", "panel108_1"),
        ("yellow", "panel108_2"),
        ("sodium_face", "face108_0"),
        ("white_face", "face108_1"),
        ("sky", "sky"),
    )
}
assert all(m.shape == (1080, 1920) and m.any() for m in masks.values())
masks["all"] = np.ones((1080, 1920), dtype=bool)
coeff = np.array([0.2126729, 0.7151522, 0.0721750], dtype=np.float64)
result = {"pixels": {k: int(v.sum()) for k, v in masks.items()}, "cases": {}}
for scenario in ("mixed", "environment"):
    for method in ("baseline", "focused", "balanced", "broad"):
        folder = ROOT / f"output110-{scenario}-{method}"
        if scenario == "mixed":
            folder = ROOT / f"output110-{scenario}-{method}-corrected"
        prof = json.loads((folder / "profile.json").read_text(encoding="utf8"))
        assert prof["spp"] == 512 and prof["passes"] == 8 and prof["seed"] == 13001
        assert prof["mix110"] == scenario and prof["sampling110"] == method
        expected = method != "baseline"
        if prof.get("spectral_importance") != expected:
            # Runs started before the metadata flag was fixed; sampling110 records the actual method.
            prof["spectral_importance"] = expected
            prof["metadata_fix110"] = "spectral_importance inferred from sampling110"
            (folder / "profile.json").write_bytes(
                (json.dumps(prof, indent=2) + "\n").encode()
            )

        ys = []
        rgbmeans = {k: [] for k in masks if k != "all"}
        for seed in range(13001, 13009):
            img = np.load(folder / f"pass-{seed}.npy")
            assert img.shape == (1080, 1920, 3) and np.isfinite(img).all()
            ys.append(np.einsum("ijk,k->ij", img, coeff, dtype=np.float64))
            for name, m in masks.items():
                if name != "all":
                    rgbmeans[name].append(
                        img[m].mean(axis=0, dtype=np.float64).tolist()
                    )
        ys = np.stack(ys)
        entry = {"spp": 4096, "seconds": sum(prof["render_s"]), "regions": {}}
        for name, m in masks.items():
            z = ys[:, m]
            gram = z @ z.T / z.shape[1]
            err = np.std(z, axis=0, ddof=1) / np.sqrt(8)
            e = {
                "mean": float(z.mean()),
                "pass_means": z.mean(axis=1).tolist(),
                "gram": gram.tolist(),
                "stderr_p95": float(np.quantile(err, 0.95)),
            }
            if name != "all":
                e["rgb_pass_means"] = rgbmeans[name]
            entry["regions"][name] = e
        result["cases"][scenario + "_" + method] = entry
DEST.write_bytes((json.dumps(result, indent=2) + "\n").encode())
print("wrote", DEST)
