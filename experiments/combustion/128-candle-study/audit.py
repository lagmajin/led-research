"""Check the FHD summary statistics without the GPU or the full raw frames."""

import json
from pathlib import Path


def read(k):
    return json.loads(Path(__file__).with_name(k + ".json").read_bytes())


def validate():
    d = read("budget")
    assert d["reference_spp"] == 8192
    for name, c in d["cases"].items():
        for k in ("time", "spp"):
            r = c[k]
            assert r["seconds"] <= d["budget"] if k == "time" else r["spp"] == 1536
            print(
                name,
                k,
                r["spp"],
                *(
                    f"{x:.5f}"
                    for x in (r["seconds"], r["raw"]["image"]["mae"], r["denoised"]["image"]["mae"])
                ),
            )
    for k in ("time", "spp"):
        a, b = [d["cases"][m][k] for m in ("independent", "ldsampler")]
        assert a["raw"]["image"]["mae"] > b["raw"]["image"]["mae"]
        assert a["denoised"]["image"]["mae"] < b["denoised"]["image"]["mae"]
    p = read("proof")
    assert abs(p.pop("energy") - 1) < 0.005
    for k, v in p.items():
        print(k, v["foot"]["magenta_count"], 100 * v["taper"]["white_fraction"])
    a, b = read("ch").values()
    print("CH purple white", a["purple"], b["purple"], a["white"], b["white"])
    for key in ("frame", "pot", "foot"):
        print(key, "linear Y change %", 100 * (b[key] / a[key] - 1))
    assert a["purple"] > b["purple"]


if __name__ == "__main__":
    validate()
