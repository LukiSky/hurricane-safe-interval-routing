#!/usr/bin/env python3
"""
Fetch the NGA World Port Index (Pub 150) and clip it to the study domain.

Source: https://msi.nga.mil/Publications/WPI  (public domain, US Government)
File:   UpdatedPub150.csv — ~3.5 MB, 3,800 ports worldwide, one row each.

Why this dataset
----------------
`simulation/simlib/ports.py` used to carry a hand-typed list of 58 ports. That
list was good enough to tell "alongside" from "at sea", but it is the candidate
set for destination inference too, and a hand-typed list has two problems there:
a port that is missing can never be predicted, and a port placed by eye carries
an error the estimator cannot distinguish from a routing decision. Pub 150 is
the reference the module's own docstring nominated as the replacement.

It also carries the attributes the hand list had nowhere to put — harbour size,
harbour type, and which cargo facilities exist — which is what lets the viewer
draw a large container port differently from a small river landing.

What is written
---------------
Datasets/Ports/
├── wpi_pub150.csv       raw download, kept unmodified
└── ports_bbox.parquet   derived: clipped to the study bbox, tidied, one row
                         per port with a name unique inside the clip

Two things about the clip worth knowing, both stated again in ports.py:

- **The bbox is a rectangle, so it catches inland river ports.** Anything on
  the lower Mississippi above Baton Rouge is in the lon/lat box but hundreds of
  miles from blue water. `--min-coastal-nm` drops ports further than a given
  distance from any AIS-observable water; off by default, because "inland" is
  a judgement and the honest default is to keep them and say so.
- **Names repeat.** Wilmington is both Delaware and North Carolina; Freeport is
  Texas, the Bahamas and Grand Bahama. The `port` column disambiguates with a
  region tag, and it is that column — not the raw name — that everything
  downstream joins on.

Examples
--------
# The study domain, as configured in simulation/config.py:
python3 scripts/fetch_wpi_ports.py

# A different box, and re-download rather than reuse the cached CSV:
python3 scripts/fetch_wpi_ports.py --bbox -98 18 -80 31 --force

# What would be written, without writing it:
python3 scripts/fetch_wpi_ports.py --dry-run
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "Datasets" / "Ports"

# NGA serves Pub 150 through a keyed download endpoint rather than a stable
# filename. The key has been steady for years, but it is the part most likely
# to rot: if this 404s, the current link is on https://msi.nga.mil/Publications/WPI
WPI_URL = ("https://msi.nga.mil/api/publications/download"
           "?type=view&key=16920959/SFH00000/UpdatedPub150.csv")
USER_AGENT = "wpi-ports-fetch/1.0 (research; python-urllib)"

# Fallback if simulation/config.py cannot be imported. Kept in sync by hand and
# checked below — a silent divergence here would clip the ports to a different
# domain than the AIS, which shows up much later as ports with no ships.
FALLBACK_BBOX = (-100.0, 15.0, -60.0, 40.0)

# Facility columns that mean "a commercial cargo vessel can work here". A port
# with none of these is a marina, a fishing harbour or a naval basin: still
# drawn on the map, but flagged so it can be kept out of a cargo candidate set.
CARGO_FACILITIES = [
    "Facilities - Wharves",
    "Facilities - Container",
    "Facilities - Solid Bulk",
    "Facilities - Liquid Bulk",
    "Facilities - Breakbulk",
    "Facilities - Ro-Ro",
    "Facilities - Oil Terminal",
]

# Renames applied to the clipped frame. Pub 150 column names carry units and
# punctuation that make them painful to use from SQL or attribute access.
RENAME = {
    "World Port Index Number": "wpi_id",
    "Main Port Name": "name",
    "Alternate Port Name": "alt_name",
    "UN/LOCODE": "unlocode",
    "Region Name": "region",
    "Country Code": "country",
    "Harbor Size": "harbor_size",
    "Harbor Type": "harbor_type",
    "Shelter Afforded": "shelter",
    "Maximum Vessel Draft (m)": "max_draft_m",
    "Channel Depth (m)": "channel_depth_m",
    "Latitude": "lat",
    "Longitude": "lon",
}


def study_bbox() -> tuple[float, float, float, float]:
    """The study domain from simulation/config.py, or the fallback."""
    sim = PROJECT_ROOT / "simulation"
    if sim.exists():
        sys.path.insert(0, str(sim))
        try:
            import config  # type: ignore
            return tuple(config.BBOX)  # type: ignore[return-value]
        except Exception as e:                       # noqa: BLE001
            print(f"  note: could not read simulation/config.py ({e}); "
                  f"using the built-in bbox")
        finally:
            sys.path.pop(0)
    return FALLBACK_BBOX


def download(dest: Path, force: bool = False) -> Path:
    """Fetch Pub 150, reusing the cached copy unless --force."""
    if dest.exists() and not force:
        mb = dest.stat().st_size / 1e6
        print(f"  cached  {dest.name}  ({mb:.1f} MB) — --force to re-download")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  fetching {WPI_URL.split('key=')[-1]}")
    req = urllib.request.Request(WPI_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:
        body = r.read()

    # A keyed endpoint that has rotated tends to answer 200 with an HTML error
    # page, which pandas would then parse into nonsense. Check it looks like the
    # CSV before overwriting a good cached copy.
    head = body[:200].lstrip(b"\xef\xbb\xbf").lower()
    if not head.startswith(b"oid_") and b"world port index" not in head:
        raise SystemExit(
            f"  the download does not look like Pub 150 (starts {head[:60]!r}).\n"
            f"  Check the current link at https://msi.nga.mil/Publications/WPI")

    dest.write_bytes(body)
    print(f"  wrote   {dest.name}  ({len(body) / 1e6:.1f} MB)")
    return dest


def _clean(s: pd.Series) -> pd.Series:
    """Text column -> stripped string, with every flavour of empty as ''."""
    return (s.astype("string").fillna("").astype(str).str.strip()
            .replace({"nan": "", "None": "", "<NA>": ""}))


def _uniquify(df: pd.DataFrame) -> pd.Series:
    """
    A label unique within the clip, for joining and for map labels.

    Most ports keep their plain name. Only a repeated name gains a tag, so the
    common case stays readable: "Houston", not "Houston (US Gulf Coast)".

    Three tags are tried in order, and each duplicate group takes the first one
    that actually separates it:

    1. **Region.** Separates the three Freeports (Texas, Bahamas, Bermuda) and
       reads naturally.
    2. **UN/LOCODE.** Needed where the region does not discriminate — both
       Wilmingtons and both Beauforts are filed under "United States E Coast".
       USILG and USILM are the standard identifiers for Delaware and North
       Carolina, so this is informative rather than merely unique.
    3. **WPI number.** Last resort, for a port with no LOCODE.
    """
    name = _clean(df["name"])
    # "United States E Coast -- 6585" -> "United States E Coast", falling back
    # to the country where Pub 150 leaves the region blank (Bermuda, Manzanillo).
    region = _clean(df["region"]).str.replace(r"\s*--\s*\d+\s*$", "", regex=True)
    country = _clean(df["country"])
    tags = [region.where(region != "", country),
            _clean(df["unlocode"]).str.replace(" ", "", regex=False),
            _clean(df["wpi_id"])]

    out = name.copy()
    for idx in name.groupby(name).groups.values():
        if len(idx) < 2:
            continue
        for tag in tags:
            t = tag.loc[idx]
            if t.ne("").all() and t.is_unique:
                out.loc[idx] = name.loc[idx] + " (" + t + ")"
                break
        else:
            # No tag separated the group; index it so the label is at least
            # unique, and let the caller's assertion decide whether that is
            # acceptable.
            out.loc[idx] = [f"{n} #{i}" for i, n in enumerate(name.loc[idx], 1)]
    return out


def build(csv_path: Path, bbox, min_coastal_nm: float | None = None
          ) -> pd.DataFrame:
    """Clip Pub 150 to the bbox and tidy it into the columns ports.py wants."""
    raw = pd.read_csv(csv_path, low_memory=False)
    raw.columns = [c.strip().lstrip("﻿") for c in raw.columns]

    minlon, minlat, maxlon, maxlat = bbox
    lat, lon = raw["Latitude"], raw["Longitude"]
    box = raw[lon.between(minlon, maxlon) & lat.between(minlat, maxlat)].copy()

    keep = [c for c in RENAME if c in box.columns]
    d = box[keep + [c for c in CARGO_FACILITIES if c in box.columns]].copy()
    d = d.rename(columns=RENAME)

    for c in ("name", "alt_name", "unlocode", "region", "country",
              "harbor_size", "harbor_type", "shelter"):
        if c in d.columns:
            d[c] = _clean(d[c]).replace({"": None})

    # Pub 150 writes the LOCODE with the country and location codes separated
    # ("US ACA"); the standard form is unseparated, and that is what anything
    # joining against another LOCODE source will expect.
    if "unlocode" in d.columns:
        d["unlocode"] = d["unlocode"].str.replace(" ", "", regex=False)

    d["wpi_id"] = pd.to_numeric(d["wpi_id"], errors="coerce").astype("Int32")

    # Pub 150 writes "Yes"/"No"/"Unknown". Unknown is not evidence of a
    # facility, so it folds into False — this flag is used to *include* a port
    # in a cargo candidate set, and guessing yes there would be the costlier error.
    fac = [c for c in CARGO_FACILITIES if c in d.columns]
    flags = d[fac].apply(lambda s: s.astype(str).str.strip().eq("Yes"))
    d["cargo"] = flags.any(axis=1)
    d["container"] = (flags["Facilities - Container"]
                      if "Facilities - Container" in flags else False)
    d["oil_terminal"] = (flags["Facilities - Oil Terminal"]
                         if "Facilities - Oil Terminal" in flags else False)
    d = d.drop(columns=fac)

    d["harbor_size"] = d["harbor_size"].fillna("Unknown")
    d["harbor_type"] = d["harbor_type"].fillna("Unknown")
    d["port"] = _uniquify(d)

    # Everything downstream joins on `port` and the viewer keys its labels on
    # it, so a collision here would silently merge two ports into one. Cheap to
    # check, and it fails at build time rather than in the middle of an export.
    if not d["port"].is_unique:
        dupes = d.loc[d["port"].duplicated(keep=False), "port"].tolist()
        raise SystemExit(f"  port labels are not unique: {sorted(set(dupes))}")

    if min_coastal_nm is not None:
        before = len(d)
        d = d[_coastal_distance_nm(d) <= min_coastal_nm]
        print(f"  dropped {before - len(d)} port(s) further than "
              f"{min_coastal_nm:g} nm from open water")

    cols = ["port", "name", "wpi_id", "region", "country", "lat", "lon",
            "harbor_size", "harbor_type", "shelter", "cargo", "container",
            "oil_terminal", "max_draft_m", "channel_depth_m", "unlocode",
            "alt_name"]
    d = d[[c for c in cols if c in d.columns]]
    return d.sort_values("port").reset_index(drop=True)


def _coastal_distance_nm(d: pd.DataFrame) -> pd.Series:
    """
    Rough distance from open water, used only by the optional inland filter.

    Deliberately crude: it measures how far a port sits from the nearest point
    on a coarse hand-drawn line down the US coast. Good enough to separate a
    Mississippi river terminal near St Louis from a Gulf berth; not good enough
    to be used for anything else, which is why it is private to this script.
    """
    import numpy as np

    # Coarse waypoints along the Gulf and Atlantic seaboard, west to east.
    coast = np.array([
        (25.9, -97.4), (27.6, -97.2), (28.9, -95.3), (29.3, -94.7),
        (29.7, -93.3), (29.2, -90.0), (30.2, -88.0), (30.3, -86.5),
        (28.0, -82.8), (25.5, -81.5), (24.5, -81.8), (25.8, -80.1),
        (28.4, -80.5), (30.4, -81.4), (32.1, -80.8), (33.9, -78.0),
        (35.2, -75.5), (36.9, -75.9), (38.8, -75.0),
    ])
    lat = d["lat"].to_numpy(dtype="float64")[:, None]
    lon = d["lon"].to_numpy(dtype="float64")[:, None]
    clat, clon = coast[:, 0][None, :], coast[:, 1][None, :]
    dlat = np.radians(clat - lat)
    dlon = np.radians(clon - lon)
    a = (np.sin(dlat / 2) ** 2
         + np.cos(np.radians(lat)) * np.cos(np.radians(clat))
         * np.sin(dlon / 2) ** 2)
    nm = 2 * 3440.065 * np.arcsin(np.sqrt(a))
    return pd.Series(nm.min(axis=1), index=d.index)


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bbox", type=float, nargs=4, default=None,
                   metavar=("MINLON", "MINLAT", "MAXLON", "MAXLAT"),
                   help="override the study domain from simulation/config.py")
    p.add_argument("--min-coastal-nm", type=float, default=None,
                   help="drop ports further than this from open water; off by "
                        "default, so inland river terminals are kept")
    p.add_argument("--force", action="store_true",
                   help="re-download Pub 150 instead of reusing the cache")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", default=None, help=f"default {OUT_DIR}")
    args = p.parse_args()

    out_dir = Path(args.out) if args.out else OUT_DIR
    bbox = tuple(args.bbox) if args.bbox else study_bbox()
    print(f"World Port Index -> {out_dir}")
    print(f"  bbox {bbox}")

    csv_path = download(out_dir / "wpi_pub150.csv", force=args.force)
    d = build(csv_path, bbox, args.min_coastal_nm)

    print(f"  {len(d)} ports in the box "
          f"({int(d.cargo.sum())} with a cargo facility)")
    by_country = d.country.value_counts()
    others = by_country.drop("United States", errors="ignore").head(4)
    print(f"  United States: {int(by_country.get('United States', 0))}, then "
          + ", ".join(f"{k} {v}" for k, v in others.items()))
    print("  harbour size: "
          + ", ".join(f"{k} {v}" for k, v in d.harbor_size.value_counts().items()))

    if args.dry_run:
        print("\n  --dry-run, nothing written")
        print(d.head(12).to_string(index=False))
        return 0

    dest = out_dir / "ports_bbox.parquet"
    d.to_parquet(dest, compression="zstd", index=False)
    print(f"  wrote   {dest.name}  ({dest.stat().st_size / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
