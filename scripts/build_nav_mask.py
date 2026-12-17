#!/usr/bin/env python3
"""
Navigable-water mask, learned from where cargo ships actually sail.

Why this exists
---------------
The router's only idea of "can a ship be here" was the Natural Earth land
polygon. That is a test for *dry land*, not for *navigable water*, and the two
are very different things for a vessel drawing 10-14 m. With land as the only
constraint, a 14 kn cargo ship planned by this project sailed:

  * 11 h across the **Great Bahama Bank** (3-8 m of water), and
  * 4 h inside the **Florida Keys**, through Florida Bay (1-3 m),

on the Antilla->Houston lane during Ian. Neither is navigable. Pooling every
storm bundle in the project -- 2.86 million under-way cargo and tanker fixes --
there is **not one** AIS report from any of the 51 water cells the route crossed
on the Bank.

The trap is worse than an oversight, because it is self-reinforcing. A wave
model gives shallow, sheltered, fetch-limited water a *low* significant wave
height: inside 120 nm of Ian's eye, water within 10 nm of land averages 2.27 m
against 5.20 m more than 80 nm offshore, and only 5.7% of it reaches 4 m against
77.6% offshore. So a planner told to minimise time subject to "never enter 4 m"
is actively *rewarded* for steering into water too shallow to float in. The
safest-looking route by the project's own metric was the one that runs aground.

What this mask does and does NOT claim
--------------------------------------
It is built from **observed traffic**, and that is all it measures: within
COAST_NM of land, water that the cargo and tanker fleet does not use. Depth is
the obvious explanation and almost certainly the right one, but **this project
holds no bathymetry**, so the mask must be labelled by the measurement, not by
the inference. Every user-facing label says "no cargo traffic", not "too
shallow". The specific depths quoted above (Great Bahama Bank 3-8 m, Florida Bay
1-3 m) are background knowledge offered as explanation, not data in this repo,
and should be cited to a chart if they go in the paper.

Validated on held-out storms
----------------------------
Build the mask from 35 bundles, then walk the 36th storm's real vessel tracks
segment by segment and measure how much of the path falls in refused cells.
Across five held-out storms, 4.04 million nm of real under-way cargo and tanker
track:

    held-out    track nm   refused       %   land-chord        %   water-only
    IAN 2022     670,966    53,049   7.91%       52,996    7.90%    0.008%
    MILTON 2024  909,323    57,851   6.36%       56,793    6.25%    0.116%
    HELENE 2024  871,388    60,222   6.91%       59,939    6.88%    0.032%
    FLORENCE 18  734,240    53,615   7.30%       53,442    7.28%    0.024%
    HARVEY 2017  852,460    65,704   7.71%       64,818    7.60%    0.104%
    TOTAL      4,038,377   290,441   7.19%      287,989    7.13%    0.061%

The fleet parquets carry **hourly interpolated positions**, so the straight line
between two fixes is a chord, not a track: a ship rounding a headland leaves a
chord that cuts the corner across land. Those chords are not evidence about
anything, and once they are set aside the mask refuses **0.061%** of the
distance real ships actually sail -- 2,452 nm out of 4.04 million.

The residue is not random. Every water-only violation lies **within 50 nm of a
port** (median 30 nm), concentrated off Nassau and Pensacola, in cells holding
0-5 distinct vessels -- sparse port approaches that the ten-vessel threshold
under-counts. That is the known failure mode, and it is why the mask is used
only to refuse *coastal* water, never to certify anything.

The honest limitation: this test cannot judge close-quarters coastal
manoeuvring, because exactly there the hourly chord stops being the ship's path.

The rule
--------
Coastal water has to be earned:

    a cell is refused only when ALL THREE hold:
      1. it lies within COAST_NM of land, and
      2. fewer than MIN_VESSELS distinct cargo/tanker vessels were seen in it
         or an adjacent cell, and
      3. some cell within REGION_NM carries at least REGION_MIN distinct
         vessels -- i.e. the fleet demonstrably operates in this area, so its
         absence from THIS cell is a fact about the water and not about the
         receivers.
    Everything else is navigable.

Why *distinct vessels* and not fixes, and why a threshold at all: a cell that
forms part of a route sees the whole fleet pass through it, while a cell entered
by one or two ships is a berth call, an anchorage, or a track-interpolation
artefact. Requiring ten separate vessels over 36 storms asks the water to look
like a **route**, not a visit. The cut sits on the shoulder of the distribution
-- across coastal water 56.7% of cells have no vessel at all, 10.0% have one or
two, and 33.3% have three or more; the 75th percentile is 9.

It is not cosmetic. The Florida Keys **do not exist** on a 0.125 deg grid -- the
entire 200 km chain rounds to water -- so Florida Bay and the Straits of Florida
are one continuous water body and no amount of connectivity reasoning separates
them. What separates them is traffic: the Straits carry 111-328 distinct
vessels per cell, Florida Bay carries 0-6. A presence test lets a route through
the bay; a ten-vessel test does not. **This is the mask's sharpest limitation
and its answer: the grid cannot resolve the barrier, so the fleet has to.**

Condition 3 is not a refinement, it is the thing that makes the mask valid, and
it was MISSING from the first version. Without it the mask refused the
**Windward Passage** and the **Cayman Trench** -- 1,000 m and 6,000 m of water,
two of the busiest deep lanes in the Caribbean -- because NOAA AIS is a **US**
shore-receiver network and foreign coasts simply read as empty:

    same 10-40 nm from land band    water cells   >= 10 vessels   median
    Florida / US Gulf coast               1038          51.6%         11
    Cuba, all round                        961          11.2%          0
    Hispaniola                             511          31.3%          0
    Bahamas                                907          16.2%          0
    Mexico / Yucatan                       371           0.0%          0

If that were depth the five rows would look alike. They do not: it is a map of
where the receivers are. Conditions 1+2 alone therefore refuse foreign coastal
water indiscriminately, which is how a 6,000 m trench came to be marked
unnavigable. Condition 3 confines the refusal to places the fleet is *known* to
work, and drops the refused total from 11.7% of water to 3.1%.

Checked against nine named places, all nine now come out right: Windward
Passage, Cayman Trench, both ends of the Old Bahama Channel, Yucatan Channel
and the Straits of Florida open; Great Bahama Bank, Florida Bay and the Gulf of
Batabano refused.

The asymmetry is deliberate and is forced by the coverage measurement below.
AIS here is a shore-receiver network, so its density falls away offshore:

    distance from land   water cells   ever visited   median vessels where seen
          0 -  10 nm          1446         31.1%               5
         10 -  20 nm          2036         40.7%              10
         20 -  40 nm          4400         48.5%              25
         40 -  80 nm          6518         53.6%              40
         80 - 200 nm         12730         64.0%              19
            > 200 nm         15846         44.3%               3

Coverage is dense exactly where depth binds and thin exactly where it does not.
So the fleet's silence is evidence **only near the coast**; offshore it is a
receiver artefact and must not be read as a refusal. This mask therefore only
ever *refuses* water, never certifies it, and only within COAST_NM.

That one-sidedness is the whole defence of the method. It is the same reasoning
the observability work in this project already uses: absence of AIS is only
informative where AIS would have been present.

What it costs: 5,040 water cells refused (11.7%), all of it coastal, and **no
port lost** -- 44 of 46 Medium/Large ports still reach the sea, the same 44 as
before, with Acapulco (wrong side of the domain) and Tri-City Port (no water in
reach) failing for their existing, honest reasons. The count is flat in the
threshold: 1, 3, 5, 10, 15 and 20 vessels all keep the same 44 ports, so the
cut was chosen on where it separates bays from lanes, not on what it costs.

Output
------
`simulation/viewer/data/routing/navmask.json`, holding the packed bitmask plus
the provenance needed to defend it: how many fixes, from how many vessels and
which storms, and the coverage table above recomputed at build time.

    python3 scripts/build_nav_mask.py
    python3 scripts/build_nav_mask.py --coast-nm 60 --min-vessels 3 --dry-run
"""
from __future__ import annotations

import argparse
import base64
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "simulation" / "cache"
ROUTING = ROOT / "simulation" / "viewer" / "data" / "routing"

COAST_NM = 40.0          # inside this, the fleet's silence MAY count as a refusal
MIN_VESSELS = 10         # distinct vessels before water counts as a route
REGION_NM = 75.0         # how far to look for proof the receivers reach here
REGION_MIN = 50          # a lane that busy within REGION_NM = demonstrated coverage
BANDS = [(0, 10), (10, 20), (20, 40), (40, 80), (80, 200), (200, 1e9)]


def grid_from_bundles():
    """The one grid every storm bundle shares. Assert it, do not assume it."""
    grids, ids = set(), []
    for f in sorted(ROUTING.glob("*.json")):
        if f.name in ("index.json", "navmask.json"):
            continue
        meta = json.loads(f.read_text())
        g = meta["grid"]
        grids.add((g["lat0"], g["lon0"], g["res"], g["rows"], g["cols"]))
        ids.append(meta["storm_id"])
    if len(grids) != 1:
        raise SystemExit(f"bundles disagree on the grid ({len(grids)} variants); "
                         "this mask is only valid for a shared grid")
    lat0, lon0, res, rows, cols = grids.pop()
    return dict(lat0=lat0, lon0=lon0, res=res, rows=rows, cols=cols), sorted(ids)


def land_mask(rows, cols):
    """The land bits off any bundle -- they are identical by construction."""
    for f in sorted(ROUTING.glob("*.json")):
        if f.name in ("index.json", "navmask.json"):
            continue
        meta = json.loads(f.read_text())
        bits = np.unpackbits(np.frombuffer(base64.b64decode(meta["land"]), np.uint8))
        return bits[: rows * cols].reshape(rows, cols).astype(bool)
    raise SystemExit("no storm bundles found")


def traffic(g):
    """Distinct under-way cargo/tanker vessels per cell, and the raw fix count.

    Counting vessels rather than fixes is what makes the threshold mean
    something: a ship lying at anchor emits hundreds of fixes from one cell and
    is evidence of an anchorage, not of a route.
    """
    import pandas as pd

    files = sorted(glob.glob(str(CACHE / "*_cargo-tanker.fleet.parquet")))
    if not files:
        raise SystemExit(f"no fleet parquets under {CACHE}")
    fixes = np.zeros((g["rows"], g["cols"]), np.int32)
    pairs, vessels, total = set(), set(), 0
    for f in files:
        df = pd.read_parquet(f, columns=["lat", "lon", "mmsi", "underway"])
        df = df[df.underway]
        r = np.rint((g["lat0"] - df.lat.values) / g["res"]).astype(int)
        c = np.rint((df.lon.values - g["lon0"]) / g["res"]).astype(int)
        ok = (r >= 0) & (r < g["rows"]) & (c >= 0) & (c < g["cols"])
        np.add.at(fixes, (r[ok], c[ok]), 1)
        mm = df.mmsi.values[ok]
        pairs.update(zip((r[ok] * g["cols"] + c[ok]).tolist(), mm.tolist()))
        vessels.update(mm.tolist())
        total += int(ok.sum())
    nvess = np.zeros(g["rows"] * g["cols"], np.int32)
    for cell, _ in pairs:
        nvess[cell] += 1
    return nvess.reshape(g["rows"], g["cols"]), fixes, total, len(vessels), len(files)


def coverage_table(sea, nvess, d_nm):
    out = []
    for lo, hi in BANDS:
        m = sea & (d_nm >= lo) & (d_nm < hi)
        if not m.sum():
            continue
        v = nvess[m]
        out.append(dict(from_nm=lo, to_nm=(None if hi > 1e8 else hi),
                        water_cells=int(m.sum()),
                        visited_pct=round(float((v > 0).mean() * 100), 1),
                        median_vessels_where_seen=int(np.median(v[v > 0])) if (v > 0).any() else 0))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coast-nm", type=float, default=COAST_NM,
                    help="inside this distance from land, unvisited water is refused")
    ap.add_argument("--min-vessels", type=int, default=MIN_VESSELS,
                    help="distinct vessels before coastal water counts as a route")
    ap.add_argument("--region-nm", type=float, default=REGION_NM,
                    help="radius to look for proof the receivers cover this area")
    ap.add_argument("--region-min", type=int, default=REGION_MIN,
                    help="vessels in that radius that demonstrate coverage")
    ap.add_argument("--dry-run", action="store_true", help="report, write nothing")
    a = ap.parse_args()

    from scipy import ndimage

    g, storm_ids = grid_from_bundles()
    land = land_mask(g["rows"], g["cols"])
    sea = ~land
    d_nm = ndimage.distance_transform_edt(sea) * g["res"] * 60.0

    nvess, fixmap, fixes, n_vessels, n_bundles = traffic(g)
    print(f"{n_bundles} storm bundles · {fixes:,} under-way cargo/tanker fixes "
          f"· {n_vessels:,} vessels")
    print(f"water cells ever visited: {(nvess > 0).sum():,} of {sea.sum():,} "
          f"({(nvess > 0).sum() / sea.sum() * 100:.1f}%)")
    print(f"water cells used by >= {a.min_vessels} distinct vessels: "
          f"{(nvess >= a.min_vessels).sum():,}")

    # One cell of slack: a track snapped to a 0.125 deg grid can land beside the
    # cell it really occupied, and refusing a channel because the fix rounded
    # the wrong way would be a worse error than admitting one cell of shoal.
    used = ndimage.binary_dilation(nvess >= a.min_vessels, np.ones((3, 3), bool))

    # Proof the receivers reach here: the busiest cell within REGION_NM. Absence
    # of traffic is evidence about the WATER only where the fleet is known to
    # work; elsewhere it is evidence about the shore stations. See the header.
    rad = max(1, int(round(a.region_nm / 60.0 / g["res"])))
    regional = ndimage.maximum_filter(nvess, size=2 * rad + 1)
    covered = regional >= a.region_min

    nav = sea & ~((d_nm < a.coast_nm) & ~used & covered)
    print(f"coverage: {covered[sea].mean() * 100:.1f}% of water is close enough "
          f"to a lane of >= {a.region_min} vessels for silence to mean anything")

    refused = sea & ~nav
    print(f"\nrefused as unnavigable: {refused.sum():,} cells "
          f"({refused.sum() / sea.sum() * 100:.1f}% of water), "
          f"all within {a.coast_nm:.0f} nm of land")

    print("\ncoverage, which is why the rule is one-sided:")
    print(f"  {'band':>14}{'water':>8}{'visited':>9}{'med vessels':>14}")
    for row in coverage_table(sea, nvess, d_nm):
        lab = (f"{row['from_nm']:3.0f}-{row['to_nm']:4.0f} nm" if row["to_nm"]
               else f">{row['from_nm']:3.0f} nm")
        print(f"  {lab:>14}{row['water_cells']:8d}{row['visited_pct']:8.1f}%"
              f"{row['median_vessels_where_seen']:14d}")

    lab, _ = ndimage.label(nav, np.ones((3, 3), int))
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    print(f"\nlargest navigable body: {sizes.max():,} cells "
          f"({sizes.max() / nav.sum() * 100:.1f}% of navigable water)")

    if a.dry_run:
        print("\n--dry-run: nothing written")
        return 0

    out = ROUTING / "navmask.json"
    out.write_text(json.dumps({
        "built_from": "NOAA AIS broadcast points, cargo and tanker, under way",
        "rule": (f"within {a.coast_nm:.0f} nm of land a water cell is refused if "
                 f"fewer than {a.min_vessels} distinct cargo/tanker vessels were "
                 "seen in it or an adjacent cell, but only where some cell within "
                 f"{a.region_nm:.0f} nm saw >= {a.region_min} (proof that the "
                 "receivers reach the area); all other water is navigable"),
        "min_vessels": a.min_vessels,
        "why_one_sided": ("AIS here is a shore-receiver network, so coverage "
                          "thins offshore. The fleet's silence is evidence only "
                          "where the fleet would have been heard."),
        "coast_nm": a.coast_nm,
        "grid": g,
        "storms": storm_ids,
        "fixes": fixes,
        "vessels": n_vessels,
        "water_cells": int(sea.sum()),
        "refused_cells": int(refused.sum()),
        "coverage": coverage_table(sea, nvess, d_nm),
        "nav": base64.b64encode(np.packbits(nav.ravel()).tobytes()).decode("ascii"),
    }, indent=1))
    print(f"\nwrote {out.relative_to(ROOT)}  ({out.stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
