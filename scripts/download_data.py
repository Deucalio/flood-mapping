"""Download the Sen1Floods11 v1.1 hand-labelled subset over public HTTPS.

Fetches only what the project needs:
    S1Hand/     Sentinel-1 tiles (VV, VH in dB, 512x512 GeoTIFF)
    LabelHand/  hand labels (-1 nodata, 0 not water, 1 water)
    splits/     official split CSVs (train / valid / test / bolivia)

Output layout under --out:
    <out>/S1Hand/<Event>_<id>_S1Hand.tif
    <out>/LabelHand/<Event>_<id>_LabelHand.tif
    <out>/splits/flood_{train,valid,test,bolivia}_data.csv

The download is resumable: a file whose local size already matches the bucket is
skipped, and each file is written to a ".part" file first and renamed only when
complete, so an interrupted run (e.g. a Colab disconnect) never leaves a corrupt tile.

Uses only the Python standard library so it runs anywhere (Windows, Colab) before
any requirements are installed. No Google account or gsutil is needed.

Examples:
    python scripts/download_data.py --out data/sen1floods11 --sample 10
    python scripts/download_data.py --out /content/drive/MyDrive/fyp/data/sen1floods11
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

BUCKET = "sen1floods11"
LIST_API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
DOWNLOAD_ROOT = f"https://storage.googleapis.com/{BUCKET}/"

HANDLABELED = "v1.1/data/flood_events/HandLabeled"
SPLITS_PREFIX = "v1.1/splits/flood_handlabeled/"
# Bucket sub-folder -> local sub-folder. Image and label share the tile id.
TILE_FOLDERS = {"S1Hand": "S1Hand", "LabelHand": "LabelHand"}

MAX_RETRIES = 4


@dataclass(frozen=True)
class RemoteFile:
    """One object in the bucket and where it should land locally."""

    name: str  # full object name in the bucket
    size: int  # bytes, used to decide whether a local copy is complete
    local_path: Path


# ----------------------------------------------------------------------------
# Listing
# ----------------------------------------------------------------------------
def list_objects(prefix: str) -> list[dict]:
    """Return every object under `prefix` (handles the API's pagination)."""
    items, page_token = [], None
    while True:
        query = {"prefix": prefix, "fields": "nextPageToken,items(name,size)", "maxResults": 1000}
        if page_token:
            query["pageToken"] = page_token
        with urllib.request.urlopen(f"{LIST_API}?{urllib.parse.urlencode(query)}", timeout=60) as resp:
            page = json.load(resp)
        items.extend(page.get("items", []))
        page_token = page.get("nextPageToken")
        if not page_token:
            return items


def tile_id(filename: str) -> str:
    """'Bolivia_103757_S1Hand.tif' -> 'Bolivia_103757' (event + numeric id)."""
    event, number = filename.split("_")[:2]
    return f"{event}_{number}"


def event_of(tid: str) -> str:
    """'Sri-Lanka_12345' -> 'Sri-Lanka' (prefix before the first underscore)."""
    return tid.split("_", 1)[0]


def select_sample(tile_ids: list[str], n: int) -> list[str]:
    """Pick `n` tiles spread across events (round-robin, deterministic).

    Taking tiles from as many events as possible lets the event-wise split code be
    smoke-tested locally with only a handful of files.
    """
    by_event: dict[str, list[str]] = defaultdict(list)
    for tid in sorted(tile_ids):
        by_event[event_of(tid)].append(tid)
    queues = [by_event[e] for e in sorted(by_event)]
    picked: list[str] = []
    depth = 0
    while len(picked) < n and any(depth < len(q) for q in queues):
        for q in queues:
            if depth < len(q) and len(picked) < n:
                picked.append(q[depth])
        depth += 1
    return picked


def build_plan(out_dir: Path, sample: int | None) -> list[RemoteFile]:
    """List the bucket and decide which files to fetch."""
    plan: list[RemoteFile] = []

    # Tiles: keep only ids present in BOTH S1Hand and LabelHand.
    listings = {sub: list_objects(f"{HANDLABELED}/{sub}/") for sub in TILE_FOLDERS}
    by_id = {sub: {tile_id(Path(o["name"]).name): o for o in objs} for sub, objs in listings.items()}
    common_ids = sorted(set.intersection(*(set(d) for d in by_id.values())))
    for sub, ids in by_id.items():
        missing = set(ids) - set(common_ids)
        if missing:
            print(f"warning: {len(missing)} {sub} files have no partner and are skipped", file=sys.stderr)

    chosen = select_sample(common_ids, sample) if sample else common_ids
    for tid in chosen:
        for sub, local_sub in TILE_FOLDERS.items():
            obj = by_id[sub][tid]
            plan.append(RemoteFile(obj["name"], int(obj["size"]), out_dir / local_sub / Path(obj["name"]).name))

    # Official split CSVs are tiny; always fetch all of them.
    for obj in list_objects(SPLITS_PREFIX):
        plan.append(RemoteFile(obj["name"], int(obj["size"]), out_dir / "splits" / Path(obj["name"]).name))
    return plan


# ----------------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------------
def is_complete(f: RemoteFile) -> bool:
    return f.local_path.exists() and f.local_path.stat().st_size == f.size


def download_one(f: RemoteFile) -> str:
    """Download one file atomically with retries. Returns 'skipped' or 'downloaded'."""
    if is_complete(f):
        return "skipped"
    f.local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.local_path.with_name(f.local_path.name + ".part")
    url = DOWNLOAD_ROOT + urllib.parse.quote(f.name)
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            if tmp.stat().st_size != f.size:
                raise IOError(f"size mismatch: got {tmp.stat().st_size}, expected {f.size}")
            os.replace(tmp, f.local_path)
            return "downloaded"
        except Exception as exc:  # network errors, truncated reads
            if attempt == MAX_RETRIES:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"{f.name}: {exc}") from exc
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="target folder (on Colab: a Google Drive path)")
    parser.add_argument("--sample", type=int, default=None, help="fetch only N tiles, spread across events")
    parser.add_argument("--workers", type=int, default=8, help="parallel downloads (default 8)")
    parser.add_argument("--dry-run", action="store_true", help="list what would be fetched, download nothing")
    args = parser.parse_args(argv)

    plan = build_plan(args.out, args.sample)
    n_tiles = sum(1 for f in plan if f.local_path.parent.name == "S1Hand")
    total_mb = sum(f.size for f in plan) / 1e6
    todo = [f for f in plan if not is_complete(f)]
    print(f"{n_tiles} tiles, {len(plan)} files, {total_mb:.1f} MB in total; "
          f"{len(plan) - len(todo)} already present, {len(todo)} to fetch -> {args.out}")
    if args.dry_run:
        for f in todo:
            print("  would fetch", f.name)
        return 0

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, f): f for f in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except Exception as exc:
                failures.append(str(exc))
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done")

    if failures:
        print(f"{len(failures)} files failed (re-run to resume):", *failures, sep="\n  ", file=sys.stderr)
        return 1
    print("All files present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
