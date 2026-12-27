from day144_fetch import day140_fetch, fetch_range, root, json, extract, concurrent

days = [4, 5, 6, 7, 8, 12, 15]


def items():
    a = json.loads((root / "index.json").read_text())
    for k, v in a.items():
        if "DL_NL_" not in k:
            continue
        if (
            "Processed_csv" in k
            and "Horizontal" not in k
            and k.endswith(tuple(f"2003{i:02}.csv" for i in days))
        ):
            yield k, v
        if k.endswith(".hdr") and any(
            f"Sky_2003{i:02}_" in k for i in days + [9, 11, 13, 17]
        ):
            h, m, s = map(int, k.split("/")[-1].split("_")[4].split(".")[0].split("-"))
            if any(
                abs(3600 * h + 60 * m + s - 360 * t) <= 5
                for t in (
                    range(160, 166)
                    if int(k.split("/")[-1].split("_")[3][-2:]) in days
                    else range(166, 170)
                )
            ):
                yield k, v


if __name__ == "__main__":
    day140_fetch.get = fetch_range
    tasks = list(items())
    print(len(tasks), sum(not (root / k).exists() for k, v in tasks), flush=True)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(extract, tasks))
