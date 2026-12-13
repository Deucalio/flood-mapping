"""Build every split manifest and print the tables reported in docs/PROGRESS.md.

The official split CSVs list all 446 hand-labelled tiles, so the manifests can be
built from them alone (no imagery needed). Output, in results/splits/:

    conventional.csv          official train / valid / test / bolivia   (protocol a)
    eventwise.csv             fixed 8/1/2-event split                   (protocol b-i)
    loeo_<Event>.csv          one per event, 11 folds                   (protocol b-ii)
    summary_<name>.csv        event x partition tile counts for each of the above

Run:  python scripts/make_splits.py [--config configs/base.yaml] [--splits-csv-dir DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python scripts/...`

from src.data import (  # noqa: E402
    eventwise_manifest,
    events_shared_between_partitions,
    loeo_manifest,
    loeo_validation_event,
    partition_table,
    read_official_splits,
)
from src.utils import REPO_ROOT, load_config  # noqa: E402


def write(manifest, out_dir: Path, name: str) -> None:
    manifest.to_csv(out_dir / f"{name}.csv", index=False)
    partition_table(manifest).to_csv(out_dir / f"summary_{name}.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=REPO_ROOT / "configs" / "base.yaml", type=Path)
    parser.add_argument("--splits-csv-dir", default=REPO_ROOT / "data" / "sen1floods11" / "splits", type=Path,
                        help="folder with the official flood_*_data.csv files")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = REPO_ROOT / cfg["data"]["splits_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # (a) CONVENTIONAL: official split, events deliberately shared.
    conventional = read_official_splits(args.splits_csv_dir)
    all_tiles = sorted(conventional["tile_id"])
    write(conventional, out_dir, "conventional")
    print("=== CONVENTIONAL (official Sen1Floods11 split) ===")
    print(partition_table(conventional).to_string())
    shared = events_shared_between_partitions(conventional)
    print(f"\nEvents shared across partitions: {len(shared)} of {conventional['event'].nunique()}")
    for event, parts in shared.items():
        print(f"  {event}: {', '.join(parts)}")

    # (b-i) fixed EVENT-WISE split.
    ew_cfg = cfg["splits"]["eventwise"]
    eventwise = eventwise_manifest(all_tiles, ew_cfg["valid_events"], ew_cfg["test_events"])
    assert not events_shared_between_partitions(eventwise)
    write(eventwise, out_dir, "eventwise")
    counts = eventwise["partition"].value_counts()
    n_events = eventwise.groupby("partition")["event"].nunique()
    print("\n=== EVENT-WISE (fixed) ===")
    print(partition_table(eventwise).to_string())
    print("tiles train/valid/test = {}/{}/{}, events = {}/{}/{}".format(
        counts.get("train", 0), counts.get("valid", 0), counts.get("test", 0),
        n_events.get("train", 0), n_events.get("valid", 0), n_events.get("test", 0)))

    # (b-ii) LOEO folds.
    events = sorted(conventional["event"].unique())
    print("\n=== LOEO folds ===")
    print(f"{'test event':12s} {'valid event':12s} {'train':>5s} {'valid':>5s} {'test':>5s}")
    for event in cfg["splits"]["loeo_order"]:
        fold = loeo_manifest(all_tiles, event)
        assert not events_shared_between_partitions(fold)
        write(fold, out_dir, f"loeo_{event}")
        c = fold["partition"].value_counts()
        print(f"{event:12s} {loeo_validation_event(events, event):12s} {c['train']:5d} {c['valid']:5d} {c['test']:5d}")
    print(f"\nManifests written to {out_dir}")


if __name__ == "__main__":
    main()
