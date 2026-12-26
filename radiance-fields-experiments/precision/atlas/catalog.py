"""Pin eligible TRELLIS rows, excluding evaluation hashes and repeated source files."""

import csv
import json
import sys
from . import ROOT, WORK

sys.path.insert(0, str(ROOT / "scripts"))
import fetch_radiance_trellis as source


def manifest():
    if not (WORK / "trellis.csv").is_file():
        with source.open_url(
            f"https://huggingface.co/datasets/{source.TRELLIS_DATASET}/resolve/{source.TRELLIS_REVISION}/ObjaverseXL_sketchfab.csv"
        ) as response:
            import shutil

            with (WORK / "trellis.csv.part").open("wb") as out:
                shutil.copyfileobj(response, out)
        (WORK / "trellis.csv.part").replace(WORK / "trellis.csv")
    ignore = source.evaluation_hashes()
    ignore.update(
        source.digest(p)
        for p in (ROOT / "pages/3d_games_and_rendering_research/neural-lod/jobines").glob("*.glb")
    )
    candidates = {}
    with (WORK / "trellis.csv").open() as f:
        for index, row in enumerate(csv.DictReader(f)):
            match = source.UID_URL.fullmatch(row["file_identifier"])
            if not match or row["sha256"] in ignore or not row["captions"]:
                continue
            candidates[match[1]] = index
    locations = source.read_json(source.OBJAVERSE + "/object-paths.json.gz", compressed=True)
    shards = {locations[uid].split("/")[1] for uid in candidates if uid in locations}
    eligible = {}
    for shard in sorted(shards):
        for uid, item in source.annotations(shard).items():
            if uid in candidates:
                eligible[uid] = (shard, item)
    del locations
    used = set()
    records = []
    with (WORK / "trellis.csv").open() as f:
        for index, row in enumerate(csv.DictReader(f)):
            uid = row["file_identifier"].split("/")[-1]
            if uid not in eligible or row["sha256"] in used:
                continue
            shard, item = eligible[uid]
            path = f"glbs/{shard}/{uid}.glb"
            spec = source.make_asset(dict(row_idx=index, row=row), path, item, 2 * source.MIB, None)
            if not spec:
                continue
            used.add(spec["source_sha256"])
            size = item["archives"]["glb"]["size"]
            spec["bytes"] = size
            records.append(spec)
            if len(records) >= 38000:
                break
    records.sort(
        key=lambda r: (
            not (ROOT / r["path"]).is_file(),
            (r["bytes"] or 2 * source.MIB) // 500000,
            r["source_sha256"],
        )
    )
    with (WORK / "pool.jsonl").open("w") as f:
        for row in records:
            f.write(json.dumps(row) + "\n")
    print("candidates", len(records), sum((ROOT / r["path"]).is_file() for r in records), flush=True)


if __name__ == "__main__":
    manifest()
