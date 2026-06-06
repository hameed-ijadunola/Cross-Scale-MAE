#!/usr/bin/env python3
"""Generate train.csv and val.csv for the fMoW-RGB dataset.

The dataset loader (util/datasets.py Dataset_fmow_rgb) expects a CSV with:
  - column 0: integer class label
  - column 1: image path (absolute, or relative to the CSV file's directory)

Directory layout under <data_dir>:
  <data_dir>/
    train/<category>/<instance>/<instance>_N_rgb.jpg
    val/<category>/<instance>/<instance>_N_rgb.jpg

NOTE: if <data_dir> is on a quota-limited filesystem (e.g. Lustre scratch),
write CSVs elsewhere with --out_dir and --absolute so image paths resolve
regardless of where the CSV lives.

Usage:
  # CSVs alongside the data (default):
  python tools/make_fmow_csv.py --data_dir datasets/fmow-rgb

  # CSVs in repo datasets/ dir, absolute image paths (use when Lustre is full):
  python tools/make_fmow_csv.py \\
      --data_dir /lustre/isaac24/scratch/hijaduno/datasets/fmow/fmow-rgb \\
      --out_dir  datasets/ \\
      --absolute
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

CATEGORIES = [
    "airport", "airport_hangar", "airport_terminal", "amusement_park",
    "aquaculture", "archaeological_site", "barn", "border_checkpoint",
    "burial_site", "car_dealership", "construction_site", "crop_field",
    "dam", "debris_or_rubble", "educational_institution", "electric_substation",
    "factory_or_powerplant", "fire_station", "flooded_road", "fountain",
    "gas_station", "golf_course", "ground_transportation_station", "helipad",
    "hospital", "impoverished_settlement", "interchange", "lake_or_pond",
    "lighthouse", "military_facility", "multi-unit_residential",
    "nuclear_powerplant", "office_building", "oil_or_gas_facility", "park",
    "parking_lot_or_garage", "place_of_worship", "police_station", "port",
    "prison", "race_track", "railway_bridge", "recreational_facility",
    "road_bridge", "runway", "shipyard", "shopping_mall",
    "single-unit_residential", "smokestack", "solar_farm", "space_facility",
    "stadium", "storage_tank", "surface_mine", "swimming_pool", "toll_booth",
    "tower", "tunnel_opening", "waste_disposal", "water_treatment_facility",
    "wind_farm", "zoo",
]
CAT2IDX = {c: i for i, c in enumerate(CATEGORIES)}


def make_csv(data_dir: Path, split: str, out_csv: Path, absolute: bool) -> int:
    split_dir = data_dir / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    print(f"[{split}] Scanning {split_dir} …", flush=True)

    # Use `find` for fast directory traversal on large Lustre filesystems.
    # Matches *_rgb.jpg but NOT *_msrgb.jpg by exploiting the "not ending in msrgb.jpg" pattern.
    proc = subprocess.Popen(
        [
            "find", str(split_dir),
            "-type", "f",
            "-name", "*_rgb.jpg",
            "!", "-name", "*_msrgb.jpg",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    rows = []
    unknown_cats = set()
    n = 0

    for line in proc.stdout:
        img_path = Path(line.rstrip("\n"))
        # category is the immediate subdirectory of split_dir
        # path: <split_dir>/<category>/<instance>/file.jpg
        try:
            rel = img_path.relative_to(split_dir)
        except ValueError:
            continue
        category = rel.parts[0]
        if category not in CAT2IDX:
            unknown_cats.add(category)
            continue
        label = CAT2IDX[category]
        path_col = str(img_path) if absolute else str(img_path.relative_to(data_dir))
        rows.append((label, path_col))
        n += 1
        if n % 50_000 == 0:
            print(f"  {n:,} images found …", flush=True)

    proc.wait()
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr.read())
        raise RuntimeError(f"find exited with code {proc.returncode}")

    if unknown_cats:
        print(f"  [warn] skipped unknown categories: {sorted(unknown_cats)}", flush=True)

    # Sort by label then path for reproducible CSVs
    rows.sort()

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "image_path"])
        writer.writerows(rows)

    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", required=True,
                        help="Root of fmow-rgb (contains train/ and val/ subdirs)")
    parser.add_argument("--out_dir", default=None,
                        help="Directory to write CSVs into (default: same as data_dir). "
                             "Use a local path when data_dir is on a quota-limited filesystem.")
    parser.add_argument("--splits", nargs="+", default=["train", "val"],
                        metavar="SPLIT", help="Splits to generate (default: train val)")
    parser.add_argument("--absolute", action="store_true",
                        help="Write absolute image paths. Required when --out_dir differs from --data_dir.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data_dir not found: {data_dir}")

    out_dir = Path(args.out_dir).resolve() if args.out_dir else data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.out_dir and not args.absolute:
        print("WARNING: --out_dir set without --absolute; image paths will be relative to "
              "data_dir which may not match the CSV location. Consider adding --absolute.",
              file=sys.stderr)

    for split in args.splits:
        out_csv = out_dir / f"fmow_rgb_{split}.csv"
        n = make_csv(data_dir, split, out_csv, args.absolute)
        print(f"[{split}] Done — {n:,} images → {out_csv}")


if __name__ == "__main__":
    main()
