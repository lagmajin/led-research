from day144_fetch import day140_fetch, fetch_range, root, json, extract, concurrent
from pathlib import Path

path = Path(__file__).parent / "output147"
path.mkdir(exist_ok=True)


def photo(i, day, minute):
    return path / f"{i}_{day}_{minute}.jpg"


if __name__ == "__main__":
    day140_fetch.get = fetch_range
    a = json.loads((root / "index.json").read_text())

    def task(row):
        i, day, minute = row

        def delta(k):
            h, m, s = map(int, k.split("/")[-1].split("_")[4].split(".")[0].split("-"))
            return abs(h * 3600 + m * 60 + s - minute * 60)

        k = min((k for k in a if f"ImagesFOV/Processed_jpg/DL_NL_Desk{i}_2003{day:02}_" in k), key=delta)
        if delta(k) > 6:
            print("missing", row)
            return
        extract((k, a[k]))
        photo(*row).write_bytes((root / k).read_bytes())

    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(
            pool.map(
                task,
                [
                    (i, d, m)
                    for d, m in [
                        (7, 720),
                        (17, 948),
                        (17, 960),
                        (9, 960),
                        (11, 960),
                        (17, 972),
                        (13, 954),
                        (17, 954),
                        (17, 966),
                    ]
                    for i in [1, 2]
                ],
            )
        )
