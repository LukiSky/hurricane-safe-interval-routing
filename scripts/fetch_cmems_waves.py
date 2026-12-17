#!/usr/bin/env python3
"""
Fetch Copernicus Marine wave fields for the study domain and hurricane seasons.

Source: Copernicus Marine Service (CMEMS), https://data.marine.copernicus.eu
Needs:  a free CMEMS account, and `copernicusmarine login` run once beforehand.

Why this dataset
----------------
The ERA5 wave field already in `Datasets/ECWMFS/` is 0.5 deg — cells roughly
30 nm across. Part 9 of the notebooks measured what that costs the A* routing
replication: adjacent cells differ by a median of 0.04 m of significant wave
height, worth about 0.01 kn in head seas, while stepping sideways to reach the
neighbouring cell costs 1.7 hours. The arithmetic never favours the detour, at
any search resolution, because the *field* has no structure below 0.5 deg.
Grifoll's 7% saving came from a 1.5 arc-minute operational grid.

So this is not a better version of ERA5. It is the one input the routing
chapter needs and does not have: a wave field with structure at the scale of a
plausible detour. ERA5 stays the exposure field for all five seasons — it is
hourly, it covers 2017 and 2018, and the methods section is already written
around it.

Two products, and the choice matters
------------------------------------
`--product anfc`  (default)
    GLOBAL_ANALYSISFORECAST_WAV_001_027, cmems_mod_glo_wav_anfc_0.083deg_PT3H-i
    1/12 deg (~5 nm), 3-hourly. Six times finer than ERA5 and the only option
    with a real chance of changing the A* result.
    **Its time axis starts 2022-11-01.** That is 2023 and 2024 in full, November
    only for 2022, and nothing at all for 2017 or 2018.
    It is an analysis/forecast system rather than a reanalysis, which is a point
    in its favour here: the methods section already concedes that ERA5 is
    evidence about conditions met, not about information available on the
    bridge. A forecast field is the latter, so a routing claim built on it is
    the honest one.

`--product waverys`
    GLOBAL_MULTIYEAR_WAV_001_032, cmems_mod_glo_wav_my_0.2deg_PT3H-i
    0.2 deg (~12 nm), 3-hourly, 1980 to 2026-05-31 — so all five seasons.
    Only 2.5x finer than ERA5, which is very unlikely to be enough to move the
    detour arithmetic. Worth pulling as the consistent-across-all-years control
    if the anfc run shows an effect and you need to say where it appears.

Both are 3-hourly, against ERA5's hourly. For routing that is immaterial. For
a nearest-neighbour exposure lookup it is +/- 90 minutes, during which a
hurricane moves 20-30 nm, so do not quietly swap these in for `max_era5_swh_m`.

Variables
---------
Default is VHM0 + VMDR, the direct counterparts of ERA5's `swh` and `mwd`, so
the field is a drop-in for the routing cost function. `--variables` takes any
of the product's names; VTPK (peak period) and VTM02 (mean period) are the
usual additions if the cost function grows a period term.

What is written
---------------
Datasets/CMEMS/
└── <product>_<YYYYMM>.nc   one file per month, subset to the study bbox

One file per month rather than per season so an interrupted fetch resumes
instead of restarting. Existing files are skipped unless --overwrite.

Examples
--------
# The routing chapter's actual need: 1/12 deg over the seasons that exist.
python3 scripts/fetch_cmems_waves.py

# All five seasons at 0.2 deg, as the across-years control.
python3 scripts/fetch_cmems_waves.py --product waverys

# Check what it would pull, and how much, without downloading.
python3 scripts/fetch_cmems_waves.py --dry-run
"""

from __future__ import annotations

import argparse
import calendar
import sys
from pathlib import Path

# Fallback if simulation/config.py cannot be imported. Kept in sync by hand and
# checked against it at runtime.
FALLBACK_BBOX = (-100.0, 15.0, -60.0, 40.0)
FALLBACK_YEARS = (2017, 2018, 2022, 2023, 2024)
FALLBACK_MONTHS = (8, 9, 10, 11)

ROOT = Path(__file__).resolve().parent.parent

# Coverage as declared by the CMEMS STAC (cube:dimensions/time/extent), read
# 2026-09-15. The product-level extent advertises 2021-01 for anfc; the dataset
# axis is the one that governs and it starts 2022-11-01. Trust this, or re-read
# https://stac.marine.copernicus.eu/metadata/<PRODUCT>/<dataset>/dataset.stac.json
PRODUCTS = {
    "anfc": {
        "dataset_id": "cmems_mod_glo_wav_anfc_0.083deg_PT3H-i",
        "product_id": "GLOBAL_ANALYSISFORECAST_WAV_001_027",
        "degrees": 1 / 12,
        "start": "2022-11-01",
        "end": "2026-09-24",
    },
    "waverys": {
        "dataset_id": "cmems_mod_glo_wav_my_0.2deg_PT3H-i",
        "product_id": "GLOBAL_MULTIYEAR_WAV_001_032",
        "degrees": 0.2,
        "start": "1980-01-01",
        "end": "2026-05-31",
    },
}

DEFAULT_VARIABLES = ("VHM0", "VMDR")


def study_scope() -> tuple[tuple[float, float, float, float], tuple[int, ...], tuple[int, ...]]:
    """The study domain, years and months from simulation/config.py, or the fallback."""
    sim = ROOT / "simulation"
    if sim.is_dir():
        sys.path.insert(0, str(sim))
        try:
            import config  # type: ignore

            return tuple(config.BBOX), tuple(config.YEARS), tuple(config.MONTHS)  # type: ignore[return-value]
        except Exception as e:
            print(f"  note: could not read simulation/config.py ({e}); using fallback scope")
        finally:
            sys.path.pop(0)
    return FALLBACK_BBOX, FALLBACK_YEARS, FALLBACK_MONTHS


def months_in_coverage(years, months, spec) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Split (year, month) pairs into those the product covers and those it does not."""
    lo_y, lo_m = int(spec["start"][:4]), int(spec["start"][5:7])
    hi_y, hi_m = int(spec["end"][:4]), int(spec["end"][5:7])
    inside, outside = [], []
    for y in years:
        for m in months:
            (inside if (lo_y, lo_m) <= (y, m) <= (hi_y, hi_m) else outside).append((y, m))
    return inside, outside


def estimate_mb(bbox, degrees: float, n_vars: int, days: int) -> float:
    """Rough uncompressed size of one monthly subset, in MB. NetCDF lands well under this."""
    nlon = (bbox[2] - bbox[0]) / degrees
    nlat = (bbox[3] - bbox[1]) / degrees
    steps = days * 8  # 3-hourly
    return nlon * nlat * steps * n_vars * 4 / 1e6


def main() -> int:
    bbox, years, months = study_scope()

    ap = argparse.ArgumentParser(
        description="Subset CMEMS wave fields to the study domain and hurricane seasons.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--product", choices=sorted(PRODUCTS), default="anfc",
                    help="anfc = 1/12 deg from 2022-11; waverys = 0.2 deg from 1980 (default: anfc)")
    ap.add_argument("--years", type=int, nargs="+", default=list(years),
                    help="override the study years from simulation/config.py")
    ap.add_argument("--months", type=int, nargs="+", default=list(months),
                    help="override the season months from simulation/config.py")
    ap.add_argument("--bbox", type=float, nargs=4, default=list(bbox),
                    metavar=("MINLON", "MINLAT", "MAXLON", "MAXLAT"),
                    help="override the study domain from simulation/config.py")
    ap.add_argument("--variables", nargs="+", default=list(DEFAULT_VARIABLES),
                    help=f"CMEMS variable names (default: {' '.join(DEFAULT_VARIABLES)})")
    ap.add_argument("--out", default=str(ROOT / "Datasets" / "CMEMS"),
                    help="output directory (default: Datasets/CMEMS)")
    ap.add_argument("--overwrite", action="store_true", help="re-download months already on disk")
    ap.add_argument("--dry-run", action="store_true", help="list what would be fetched, and stop")
    args = ap.parse_args()

    spec = PRODUCTS[args.product]
    bbox = tuple(args.bbox)
    out = Path(args.out)

    wanted, skipped = months_in_coverage(sorted(args.years), sorted(args.months), spec)

    print(f"product : {spec['product_id']}")
    print(f"dataset : {spec['dataset_id']}  ({spec['degrees']:.4f} deg, 3-hourly)")
    print(f"covers  : {spec['start']} to {spec['end']}")
    print(f"bbox    : lon {bbox[0]} to {bbox[2]}, lat {bbox[1]} to {bbox[3]}")
    print(f"vars    : {', '.join(args.variables)}")
    print(f"out     : {out}")
    print()

    if skipped:
        ys = sorted({y for y, _ in skipped})
        print(f"  !! {len(skipped)} month(s) fall outside this product and will be skipped: "
              f"{', '.join(str(y) for y in ys)}")
        if args.product == "anfc":
            print("     ERA5 remains the only wave field you have for those seasons.")
        print()

    if not wanted:
        print("nothing to fetch — every requested month is outside the product's coverage.")
        return 1

    total = sum(estimate_mb(bbox, spec["degrees"], len(args.variables),
                            calendar.monthrange(y, m)[1]) for y, m in wanted)
    print(f"  {len(wanted)} month(s) to fetch, roughly {total/1000:.1f} GB uncompressed "
          f"(NetCDF on disk is typically half that)")
    print()

    if args.dry_run:
        for y, m in wanted:
            print(f"  would fetch {args.product}_{y}{m:02d}.nc")
        return 0

    try:
        import copernicusmarine
    except ImportError:
        print("copernicusmarine is not installed. In the project venv:")
        print("  .venv/bin/pip install copernicusmarine")
        return 1

    out.mkdir(parents=True, exist_ok=True)
    done = failed = 0

    for y, m in wanted:
        name = f"{args.product}_{y}{m:02d}.nc"
        dest = out / name
        if dest.exists() and not args.overwrite:
            print(f"  skip  {name}  (exists, {dest.stat().st_size/1e6:.0f} MB)")
            done += 1
            continue

        last = calendar.monthrange(y, m)[1]
        print(f"  fetch {name}  {y}-{m:02d}-01 to {y}-{m:02d}-{last}")
        try:
            copernicusmarine.subset(
                dataset_id=spec["dataset_id"],
                variables=list(args.variables),
                minimum_longitude=bbox[0],
                maximum_longitude=bbox[2],
                minimum_latitude=bbox[1],
                maximum_latitude=bbox[3],
                start_datetime=f"{y}-{m:02d}-01T00:00:00",
                end_datetime=f"{y}-{m:02d}-{last}T23:59:59",
                output_directory=str(out),
                output_filename=name,
                overwrite=True,
                disable_progress_bar=False,
            )
            print(f"        ok, {dest.stat().st_size/1e6:.0f} MB")
            done += 1
        except Exception as e:
            # Most common cause by far is a missing or expired login.
            print(f"        FAILED: {e}")
            if "credential" in str(e).lower() or "auth" in str(e).lower():
                print("        run `copernicusmarine login` once, then re-run this script")
                return 1
            failed += 1

    print()
    print(f"done: {done} month(s) on disk, {failed} failed"
          + (f", {len(skipped)} outside coverage" if skipped else ""))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
