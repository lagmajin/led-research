from day144_fetch import day140_fetch, fetch_range, root, json, extract, concurrent

if __name__ == "__main__":
    day140_fetch.get = fetch_range
    a = json.loads((root / "index.json").read_text())

    def wanted(k):
        if "DL_NL_" not in k:
            return False
        if k.endswith("All_200301-200318.csv"):
            return True
        if "Horizontal" in k:
            return False
        if "Processed_csv" in k and k.endswith(tuple(f"2003{i:02}.csv" for i in [2, 3, 13, 14, 17])):
            return True
        if k.endswith(".hdr") and any(f"Sky_2003{i:02}_" in k for i in [2, 3, 13, 14, 17, 9, 11]):
            h, m, s = map(int, k.split("/")[-1].split("_")[4].split(".")[0].split("-"))
            return any(
                abs(3600 * h + 60 * m + s - 360 * t) <= 5
                for t in (140, 150, 158, 159, 160, 161, 162, 163, 164, 165)
            )
        return False

    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(extract, [(k, v) for k, v in a.items() if wanted(k)]))
